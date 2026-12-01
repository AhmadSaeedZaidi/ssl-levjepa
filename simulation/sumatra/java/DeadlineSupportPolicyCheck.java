package ssl.levjepa;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/** Standalone regression for the native-relative gate and delayed-result isolation. */
public final class DeadlineSupportPolicyCheck {
    public static void main(String[] args) throws InterruptedException {
        boolean[] legal = {true, true, false, true, true};
        var gates = new DeadlineSupportPolicy.Thresholds(false, .02, .05);
        float[][] values = new float[5][8];
        values[0][2] = .1f;
        values[1][1] = .8f;
        values[1][2] = .12f;
        values[2][1] = 1.f;
        if (DeadlineSupportPolicy.select(values, legal, gates) != 1) throw new AssertionError("Legal safe improvement was lost");
        values[1][2] = .2f;
        if (DeadlineSupportPolicy.select(values, legal, gates) != 0) throw new AssertionError("Unsafe override was chosen");
        values[1][2] = .12f;
        values[3][7] = Float.NaN;
        try {
            DeadlineSupportPolicy.select(values, legal, gates);
            throw new AssertionError("Nonfinite input was accepted");
        } catch (IllegalArgumentException expected) { values[3][7] = 0; }
        try (var policy = new DeadlineSupportPolicy()) {
            var early = policy.decide(System.nanoTime() - DeadlineSupportPolicy.BUDGET_NS, legal, gates,
                    () -> { throw new AssertionError("Expired decision submitted inference"); });
            if (early.choice() != 0 || early.status() != DeadlineSupportPolicy.Status.DEADLINE)
                throw new AssertionError("Expired decision did not keep native");
            var entered = new CountDownLatch(1);
            var unblock = new CountDownLatch(1);
            try {
                DeadlineSupportPolicy.Decision late = null;
                for (int attempt = 0; attempt < 20 && entered.getCount() != 0; attempt++) {
                    late = policy.decide(System.nanoTime(), legal, gates, () -> {
                        entered.countDown();
                        try { unblock.await(500, TimeUnit.MILLISECONDS); }
                        catch (InterruptedException error) { Thread.currentThread().interrupt(); }
                        return values;
                    });
                    entered.await(2, TimeUnit.MILLISECONDS);
                }
                if (entered.getCount() != 0 || late == null || late.choice() != 0
                        || late.status() != DeadlineSupportPolicy.Status.DEADLINE || late.predictions() != null)
                    throw new AssertionError("Late inference changed the action");
                var busy = policy.decide(System.nanoTime(), legal, gates,
                        () -> { throw new AssertionError("Busy worker queued a second decision"); });
                if (busy.choice() != 0 || busy.status() != DeadlineSupportPolicy.Status.WORKER_BUSY)
                    throw new AssertionError("A stalled worker accepted another decision");
                System.out.println("PASS: legal/risk gates, invalid predictions, expired and late results, busy worker");
            } finally { unblock.countDown(); }
        }
    }
}
