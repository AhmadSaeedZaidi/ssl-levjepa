package ssl.levjepa;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Locale;

/** Replays recorded tactical inputs against Java ORT without starting Sumatra. */
public final class SupportOnnxReplay {
    private record Example(float[] history, byte[] valid, byte[] opponent, float[] actions, long[] controlled,
                           float[] expected) {
        float[][] score(NativeOnnxScorer scorer) { return scorer.scoreSupport(history, valid, opponent, actions, controlled); }
    }

    private static float[] floats(DataInputStream input, int size) throws IOException {
        var values = new float[size];
        for (int i = 0; i < size; i++) values[i] = input.readFloat();
        return values;
    }

    private static Example[] readExamples(Path file) throws IOException {
        try (var input = new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))) {
            int entities = input.readInt(), count = input.readInt();
            if (entities < 3 || entities > 23 || count < 1 || count > 1_000) throw new IOException("Invalid fixture header");
            var examples = new Example[count];
            for (int i = 0; i < count; i++) {
                var history = floats(input, 16 * entities * 24);
                var valid = input.readNBytes(entities);
                var opponent = input.readNBytes(entities);
                var actions = floats(input, 40);
                var controlled = new long[5];
                for (int j = 0; j < controlled.length; j++) controlled[j] = input.readLong();
                examples[i] = new Example(history, valid, opponent, actions, controlled, floats(input, 40));
            }
            if (input.read() != -1) throw new IOException("Unexpected bytes after recorded ONNX fixtures");
            return examples;
        }
    }

    private static double quantile(long[] ordered, double probability) {
        double index = probability * (ordered.length - 1);
        int left = (int) index, right = (int) Math.ceil(index);
        return (ordered[left] + (index - left) * (ordered[right] - ordered[left])) / 1e6;
    }

    private static void deadlineReplay(NativeOnnxScorer scorer, Example[] examples, int calls, boolean workerWarmup)
            throws InterruptedException {
        try (var policy = new DeadlineSupportPolicy()) {
            if (workerWarmup) {
                policy.warm(() -> examples[0].score(scorer), 150);
            } else {
                for (int i = 0; i < 150; i++) examples[0].score(scorer);
            }
            var gates = new DeadlineSupportPolicy.Thresholds(false, .02, .025);
            boolean[] legal = {true, true, true, true, true};
            long[] times = new long[calls];
            int deadlines = 0, busy = 0;
            String firstStatus = null;
            for (int i = 0; i < calls; i++) {
                var example = examples[i % examples.length];
                var decision = policy.decide(System.nanoTime(), legal, gates, () -> example.score(scorer));
                times[i] = decision.elapsedNs();
                if (i == 0) firstStatus = decision.status().name();
                if (decision.status() == DeadlineSupportPolicy.Status.DEADLINE) deadlines++;
                else if (decision.status() == DeadlineSupportPolicy.Status.WORKER_BUSY) busy++;
                else if (decision.predictions() == null || decision.elapsedNs() >= DeadlineSupportPolicy.BUDGET_NS)
                    throw new IllegalStateException("Invalid deadline replay decision: " + decision.status());
                // Reserve the same worker at the next simulated 20 Hz observation boundary.
                Thread.sleep(50);
            }
            double firstMs = times[0] / 1e6;
            Arrays.sort(times);
            System.out.printf(Locale.ROOT, "{\"worker_warmup\":%b,\"calls\":%d,\"first_ms\":%.6f,\"first_status\":\"%s\","
                            + "\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"p99_ms\":%.6f,\"deadline_misses\":%d,\"worker_busy\":%d}%n",
                    workerWarmup, calls, firstMs, firstStatus, quantile(times, .5), quantile(times, .95), quantile(times, .99),
                    deadlines, busy);
        }
    }

    public static void main(String[] args) throws IOException, InterruptedException {
        if (args.length != 5 && args.length != 6)
            throw new IllegalArgumentException("Expected model, runtime, fixture, ORT threads, calls and optional warm-up mode");
        var examples = readExamples(Path.of(args[2]));
        int threads = Integer.parseInt(args[3]), calls = Integer.parseInt(args[4]);
        if (calls < 1) throw new IllegalArgumentException("At least one timed ORT call is required");
        try (var scorer = new NativeOnnxScorer(Path.of(args[0]), Path.of(args[1]), threads)) {
            if (args.length == 6) {
                boolean warmWorker = switch (args[5]) {
                    case "warm_worker" -> true;
                    case "warm_main" -> false;
                    default -> throw new IllegalArgumentException("Unknown deadline replay mode");
                };
                deadlineReplay(scorer, examples, calls, warmWorker);
                return;
            }
            double maximumError = 0.;
            for (var example : examples) {
                var observed = example.score(scorer);
                for (int row = 0; row < 5; row++) for (int column = 0; column < 8; column++) {
                    float reference = example.expected()[8 * row + column];
                    double error = Math.abs(observed[row][column] - reference);
                    if (!Float.isFinite(reference) || error > 1e-5 + 2e-4 * Math.abs(reference))
                        throw new IllegalStateException("Java ONNX scorer disagrees with the PyTorch reference");
                    maximumError = Math.max(maximumError, error);
                }
            }
            for (int i = 0; i < 150; i++) examples[i % examples.length].score(scorer);
            long[] times = new long[calls];
            int misses = 0;
            for (int i = 0; i < calls; i++) {
                long start = System.nanoTime();
                examples[i % examples.length].score(scorer);
                times[i] = System.nanoTime() - start;
                if (times[i] >= 5_000_000) misses++;
            }
            Arrays.sort(times);
            System.out.printf(Locale.ROOT, "{\"examples\":%d,\"calls\":%d,\"ort_threads\":%d,\"max_error\":%.9g,"
                            + "\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"p99_ms\":%.6f,\"max_ms\":%.6f,\"deadline_misses\":%d}%n",
                    examples.length, calls, threads, maximumError, quantile(times, .5), quantile(times, .95),
                    quantile(times, .99), quantile(times, 1.), misses);
        }
    }
}
