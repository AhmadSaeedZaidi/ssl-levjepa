package ssl.levjepa;

import edu.tigers.sumatra.ids.ETeamColor;
import java.util.ArrayList;

/** Regress late post-inference execution independently of inference-worker timing. */
public final class SupportExecutionDeadlineCheck {
    public static void main(String[] args) throws Exception {
        long trigger = 1_000_000_000L;
        var history = new ArrayList<Long>();
        for (int i = 0; i < 16; i++) history.add(trigger - (16L - i) * 50_000_000L);
        var trial = new SupportTrial(ETeamColor.BLUE, trigger, 0, history, null);
        var controls = SupportTrial.class.getDeclaredField("controlsAction");
        controls.setAccessible(true); controls.set(trial, true);
        var start = SupportTrial.class.getDeclaredField("deadlineStarted");
        start.setAccessible(true); start.setLong(trial, System.nanoTime() - 20_000_000L);
        var execute = SupportTrial.class.getDeclaredMethod("recordExecution", long.class, int.class, String.class);
        execute.setAccessible(true);
        int choice = (int) execute.invoke(trial, trigger, 2, "override");
        var event = trial.events().getFirst();
        if (choice != 0 || !event.get("reason").equals("deadline") || ((Number) event.get("latency_ms")).doubleValue() < 5.)
            throw new AssertionError("Late post-inference waypoint was not rejected");
        var fixed = new SupportTrial(ETeamColor.BLUE, trigger, 2, history, null);
        if ((int) execute.invoke(fixed, trigger, 2, "override") != 2 || !fixed.events().isEmpty())
            throw new AssertionError("Learned-policy deadline altered fixed-action counterfactual execution");
        System.out.println("Late learned execution retained native; fixed-action corpus semantics preserved.");
    }
}
