package ssl.levjepa;

import java.util.Arrays;

/** Match the Python tactical geometry fixture and time the feature calculation in isolation. */
public final class SupportGeometryCheck {
    private static volatile float sink;

    public static void main(String[] args) {
        int entities = 13;
        var history = new float[16 * entities * 24];
        int base = 15 * entities * 24;
        float[][] positions = {{0, 0}, {1, 0}, {0, 0}, {2, 2}, {1, 1}, {2, 0}};
        for (int slot = 0; slot < positions.length; slot++) {
            history[base + slot * 24 + 12] = -positions[slot][0];
            history[base + slot * 24 + 13] = -positions[slot][1];
        }
        history[base + 2 * 24 + 21] = 1;
        history[base + 15] = 4.5f;
        history[base + 16] = 1;
        var valid = new byte[entities];
        var opponent = new byte[entities];
        Arrays.fill(valid, 0, 5, (byte) 1);
        opponent[4] = 1;
        var descriptors = new float[40];
        descriptors[8] = descriptors[10] = 1;
        var inputs = new SupportFeatures.Inputs(history, valid, opponent, descriptors, new long[]{1, 1, 1, 1, 1});
        float[] enriched = SupportFeatures.enrichActions(inputs).actions();
        double[] fixture = {Math.sqrt(2), 1, 2.5, 2};
        for (int index = 0; index < fixture.length; index++) {
            if (Math.abs(enriched[20 + index] - fixture[index]) > 1e-6)
                throw new AssertionError("Incorrect tactical geometry field " + index);
        }
        // Exercise the full 13-slot roster for timing, including the allocation of the result.
        Arrays.fill(valid, (byte) 1);
        for (int slot = 7; slot < entities; slot++) opponent[slot] = 1;
        for (int i = 0; i < 10_000; i++) sink = SupportFeatures.enrichActions(inputs).actions()[20];
        var times = new long[20_000];
        for (int i = 0; i < times.length; i++) {
            long start = System.nanoTime();
            sink = SupportFeatures.enrichActions(inputs).actions()[20];
            times[i] = System.nanoTime() - start;
        }
        Arrays.sort(times);
        System.out.printf(java.util.Locale.ROOT,
                "{\"samples\":%d,\"entities\":%d,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"p99_ms\":%.6f}%n",
                times.length, entities, times[9999] / 1e6, times[18999] / 1e6, times[19799] / 1e6);
    }
}
