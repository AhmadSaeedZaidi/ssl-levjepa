package ssl.levjepa;

import java.nio.file.Path;
import java.util.SplittableRandom;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.SynchronousQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/** Deadline-bounded 2 Hz inference. A busy worker cannot build a backlog of stale choices. */
public final class PlayInference implements AutoCloseable {
    public static final long DEADLINE_NS = 5_000_000L;
    private final NativeOnnxScorer scorer;
    private final ThreadPoolExecutor worker = new ThreadPoolExecutor(1, 1, 0, TimeUnit.MILLISECONDS,
            new SynchronousQueue<>(), task -> new Thread(task, "play-selector-onnx"));

    public record Result(int play, double latencyMs, String fallback, double propensity) {
        public Result(int play, double latencyMs, String fallback) { this(play, latencyMs, fallback, 1); }
    }

    public PlayInference(Path graph, Path library) {
        scorer = new NativeOnnxScorer(graph, library, 1);
    }

    public void warm() throws ExecutionException, InterruptedException {
        worker.submit(() -> {
            var history = new float[16 * 23 * 26];
            var valid = new byte[23];
            var legal = new byte[6];
            java.util.Arrays.fill(valid, (byte) 1);
            java.util.Arrays.fill(legal, (byte) 1);
            for (int repeat = 0; repeat < 160; repeat++) scorer.scorePlays(history, valid, legal);
        }).get();
    }

    public Result choose(SupportFeatures.PlayHistory input, byte[] legal, long started) {
        return choose(input, legal, started, 0, 0, 0, null);
    }

    public Result choose(SupportFeatures.PlayHistory input, byte[] legal, long started, int current,
                         double margin, double temperature, SplittableRandom random) {
        try {
            long left = DEADLINE_NS - (System.nanoTime() - started);
            if (left <= 0) return result(0, started, "feature_deadline");
            var task = worker.submit(() -> scorer.scorePlays(input.history(), input.valid(), legal));
            try {
                var scores = task.get(Math.max(1, DEADLINE_NS - (System.nanoTime() - started)), TimeUnit.NANOSECONDS);
                if (System.nanoTime() - started >= DEADLINE_NS) return result(0, started, "deadline");
                if (temperature > 0) {
                    var choice = StickyPlay.boltzmann(scores, legal, temperature, random);
                    return new Result(choice.play(), (System.nanoTime() - started) / 1e6, "", choice.probability());
                }
                return result(StickyPlay.gated(scores, legal, current, margin), started, "");
            } catch (TimeoutException error) {
                task.cancel(false);
                return result(0, started, "deadline");
            } catch (InterruptedException error) {
                task.cancel(false);
                Thread.currentThread().interrupt();
                return result(0, started, "interrupted");
            } catch (ExecutionException error) {
                return result(0, started, "inference_error");
            }
        } catch (RejectedExecutionException error) {
            return result(0, started, "worker_busy");
        }
    }

    private static Result result(int play, long started, String fallback) {
        return new Result(play, (System.nanoTime() - started) / 1e6, fallback);
    }

    @Override public void close() {
        worker.shutdown();
        scorer.close();
    }
}
