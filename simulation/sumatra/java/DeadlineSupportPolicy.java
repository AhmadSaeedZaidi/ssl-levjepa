package ssl.levjepa;

import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.SynchronousQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Supplier;

/** Apply a validation-selected reranking rule within one decision's wall-clock budget. */
public final class DeadlineSupportPolicy implements AutoCloseable {
    public static final long BUDGET_NS = 5_000_000L;

    public enum Status {
        OVERRIDE, NATIVE_SCORE, NATIVE_ONLY, INELIGIBLE, DEADLINE, WORKER_BUSY, INVALID_PREDICTION, INFERENCE_ERROR, INTERRUPTED
    }

    public record Thresholds(boolean nativeOnly, double minimumGain, double maximumExtraRisk) {
        public Thresholds {
            if (!Double.isFinite(minimumGain) || minimumGain < 0. || !Double.isFinite(maximumExtraRisk))
                throw new IllegalArgumentException("Invalid support gain or turnover threshold");
        }
    }

    public record Decision(int choice, Status status, long elapsedNs, float[][] predictions) { }

    private final ThreadPoolExecutor worker;

    public DeadlineSupportPolicy() {
        worker = new ThreadPoolExecutor(1, 1, 0, TimeUnit.SECONDS, new SynchronousQueue<>(), task -> {
            var thread = new Thread(task, "ssl-support-onnx");
            thread.setDaemon(true);
            return thread;
        });
        worker.prestartCoreThread();
    }

    /** Prepare ORT and outcome ranking on the same worker used after the match starts. */
    public void warm(Supplier<float[][]> inference, int calls) throws InterruptedException {
        if (calls < 1 || worker.isShutdown()) throw new IllegalArgumentException("Invalid support warm-up");
        var warmup = new FutureTask<Void>(() -> {
            var gates = new Thresholds(false, .02, .025);
            boolean[] legal = {true, true, true, true, true};
            for (int i = 0; i < calls; i++) select(inference.get(), legal, gates);
            return null;
        });
        if (!worker.getQueue().offer(warmup, 2, TimeUnit.SECONDS))
            throw new IllegalStateException("The ONNX worker did not accept the pre-match warm-up");
        try {
            warmup.get(30, TimeUnit.SECONDS);
        } catch (ExecutionException | TimeoutException error) {
            throw new IllegalStateException("ONNX worker warm-up failed", error);
        } finally {
            warmup.cancel(false);
        }
    }

    /** Pure counterpart of Python's gated_choice for an eligible five-candidate slate. */
    public static int select(float[][] predictions, boolean[] legal, Thresholds gates) {
        if (legal.length != 5) throw new IllegalArgumentException("Expected five legal flags");
        if (gates.nativeOnly() || !legal[0]) return 0;
        if (predictions.length != 5) throw new IllegalArgumentException("Expected five candidate predictions");
        var tactical = new float[5];
        int best = 0;
        for (int i = 0; i < predictions.length; i++) {
            float[] row = predictions[i];
            if (row.length != 8) throw new IllegalArgumentException("Incorrect tactical outcome count");
            for (int column = 0; column < row.length; column++) {
                float value = row[column];
                if (!Float.isFinite(value) || (column <= 5 && (value < 0 || value > 1)))
                    throw new IllegalArgumentException("Invalid predicted outcome");
            }
            tactical[i] = row[1] + .5f * row[5] - .35f * row[2] + .1f * Math.clamp(row[7], -1f, 1f);
            if (legal[i] && tactical[i] > tactical[best]) best = i;
        }
        float gain = tactical[best] - tactical[0];
        float risk = predictions[best][2] - predictions[0][2];
        return gain >= (float) gates.minimumGain() && risk <= (float) gates.maximumExtraRisk() ? best : 0;
    }

    /** The caller supplies its decision start, including candidate/feature work spent before submission. */
    public Decision decide(long started, boolean[] legal, Thresholds gates, Supplier<float[][]> inference) {
        Objects.requireNonNull(gates);
        if (legal.length != 5 || !legal[0]) return fallback(started, Status.INELIGIBLE);
        if (gates.nativeOnly()) return fallback(started, Status.NATIVE_ONLY);
        if (System.nanoTime() - started >= BUDGET_NS) return fallback(started, Status.DEADLINE);
        Future<float[][]> pending;
        try {
            // A stalled native call cannot accumulate stale work for later decisions.
            pending = worker.submit(inference::get);
        } catch (RejectedExecutionException error) {
            return fallback(started, Status.WORKER_BUSY);
        }
        try {
            long remaining = BUDGET_NS - (System.nanoTime() - started);
            if (remaining <= 0) return fallback(started, Status.DEADLINE);
            var predictions = pending.get(remaining, TimeUnit.NANOSECONDS);
            int choice;
            try {
                choice = select(predictions, legal, gates);
            } catch (IllegalArgumentException | NullPointerException error) {
                return fallback(started, Status.INVALID_PREDICTION);
            }
            long elapsed = System.nanoTime() - started;
            if (elapsed >= BUDGET_NS) return new Decision(0, Status.DEADLINE, elapsed, null);
            return new Decision(choice, choice == 0 ? Status.NATIVE_SCORE : Status.OVERRIDE, elapsed, predictions);
        } catch (TimeoutException error) {
            return fallback(started, Status.DEADLINE);
        } catch (ExecutionException error) {
            return fallback(started, Status.INFERENCE_ERROR);
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            return fallback(started, Status.INTERRUPTED);
        } finally {
            pending.cancel(false);
        }
    }

    private static Decision fallback(long started, Status status) {
        return new Decision(0, status, System.nanoTime() - started, null);
    }

    @Override public void close() { worker.shutdownNow(); }
}
