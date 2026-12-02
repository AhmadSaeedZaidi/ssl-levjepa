package ssl.levjepa;

import java.util.SplittableRandom;

/** Hold a sampled play on the decision grid. A referee stop clears the hold. */
public final class StickyPlay {
    private int active;
    private int remaining;

    public int active() { return active; }

    public int remaining() { return remaining; }

    public void reset() { active = 0; remaining = 0; }

    public int takeHeld() {
        if (remaining <= 0) throw new IllegalStateException("No play is held");
        remaining--;
        return active;
    }

    public void start(int play, int ticks) {
        if (play < 0 || play > 5 || ticks < 1 || ticks > 4) throw new IllegalArgumentException("Invalid sticky play");
        active = play;
        remaining = ticks - 1;
    }

    public static int gated(float[] q, byte[] legal, int current, double margin) {
        if (current < 0 || current >= legal.length || legal[current] == 0) current = 0;
        int best = 0;
        for (int action = 1; action < q.length; action++) {
            if (legal[action] == 1 && q[action] > q[best]) best = action;
        }
        return best != current && q[best] - q[current] >= margin ? best : current;
    }

    public record Choice(int play, double probability) { }

    /** Stable Boltzmann sampling across the legal slate, including native. */
    public static Choice boltzmann(float[] q, byte[] legal, double temperature, SplittableRandom random) {
        double max = q[0];
        for (int action = 1; action < q.length; action++) if (legal[action] == 1) max = Math.max(max, q[action]);
        double[] weights = new double[q.length];
        double total = 0;
        for (int action = 0; action < q.length; action++) {
            if (legal[action] == 1) weights[action] = Math.exp((q[action] - max) / temperature);
            total += weights[action];
        }
        double draw = random.nextDouble(total);
        for (int action = 0; action < q.length; action++) {
            draw -= weights[action];
            if (draw < 0) return new Choice(action, weights[action] / total);
        }
        throw new IllegalStateException("Invalid play probabilities");
    }
}
