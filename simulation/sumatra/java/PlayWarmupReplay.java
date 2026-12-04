import edu.tigers.sumatra.ai.AIInfoFrame;
import edu.tigers.sumatra.bot.MoveConstraints;
import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.math.vector.Vector2;
import edu.tigers.sumatra.math.vector.Vector3;
import edu.tigers.sumatra.math.vector.VectorN;
import edu.tigers.sumatra.sim.ISimulatorActionCallback;
import edu.tigers.sumatra.sim.SimState;
import edu.tigers.sumatra.sim.dynamics.bot.SimBotAction;
import edu.tigers.sumatra.sim.dynamics.bot.SimBotState;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Records and replays the physics commands leading up to the first play decision. */
final class PlayWarmupReplay implements ISimulatorActionCallback {
    private final int ticks;
    private final long periodNs;
    private final List<Map<BotID, SimBotAction>> recorded = new ArrayList<>();
    private Map<BotID, SimBotAction> expected;
    private long reset;
    private boolean replay;

    PlayWarmupReplay(int ticks, long periodNs) {
        this.ticks = ticks;
        this.periodNs = periodNs;
    }

    void start(long reset, boolean replay) {
        this.reset = reset;
        this.replay = replay;
        expected = null;
        if (!replay) recorded.clear();
        else if (recorded.size() != ticks) throw new IllegalStateException("Missing warm-up commands");
    }

    @Override
    public void updateConnectedBotList(Set<BotID> bots) { }

    @Override
    public Map<BotID, SimBotAction> nextSimBotActions(Map<BotID, SimBotState> bots, long timestamp) {
        long step = (timestamp - reset) / periodNs;
        expected = replay && timestamp >= reset && step < ticks ? recorded.get((int) step) : null;
        if (expected == null) return Map.of();
        if (!expected.keySet().equals(bots.keySet())) throw new IllegalStateException("Replay roster mismatch");
        return expected;
    }

    void afterStep(SimState state, int tick) {
        if (tick > ticks) return;
        if (replay) {
            if (expected != recorded.get(tick - 1)) throw new IllegalStateException("Replay tick mismatch");
            state.getSimulatedBots().forEach((id, bot) -> {
                if (bot.getAction() != expected.get(id)) throw new IllegalStateException("Recorded action was overridden");
            });
        } else {
            var actions = new HashMap<BotID, SimBotAction>();
            state.getSimulatedBots().forEach((id, bot) -> actions.put(id, copyAction(bot.getAction())));
            recorded.add(Map.copyOf(actions));
        }
    }

    private static SimBotAction copyAction(SimBotAction action) {
        var pos = action.getTargetPos();
        var local = action.getTargetVelLocal();
        var wheel = action.getTargetWheelVel();
        var direction = action.getPrimaryDirection();
        var limits = new MoveConstraints((MoveConstraints) action.getDriveLimits());
        return SimBotAction.Builder.create()
                .targetPos(pos == null ? null : Vector3.copy(pos))
                .targetVelLocal(local == null ? null : Vector3.copy(local))
                .targetWheelVel(wheel == null ? null : VectorN.copy(wheel))
                .primaryDirection(direction == null ? null : Vector2.copy(direction))
                .modeXY(action.getModeXY()).modeW(action.getModeW())
                .driveLimits(limits).strictVelocityLimit(action.isStrictVelocityLimit())
                .kickSpeed(action.getKickSpeed()).chip(action.isChip()).disarm(action.isDisarm())
                .dribbleRpm(action.getDribbleRpm()).build();
    }

    static Map<String, Object> decisionState(AIInfoFrame frame) {
        var roles = frame.getPlayStrategy().getActiveRoles().entrySet().stream()
                .sorted(Comparator.comparingInt(entry -> entry.getKey().getNumber()))
                .map(entry -> entry.getKey().getNumber() + ":" + entry.getValue().getClass().getSimpleName()).toList();
        var world = frame.getSimpleWorldFrame();
        var bots = world.getBots().values().stream()
                .sorted(Comparator.comparing(bot -> bot.getBotId().getTeamColor().name()
                        + ":" + bot.getBotId().getNumber()))
                .map(bot -> List.of(bot.getBotId().getTeamColor().name(), bot.getBotId().getNumber(),
                        bot.getPos().x(), bot.getPos().y(), bot.getOrientation(),
                        bot.getVel().x(), bot.getVel().y(), bot.getAngularVel())).toList();
        var ball = world.getBall();
        var offense = new ArrayList<Map<String, Object>>();
        SupportResetProbe.captureOffense(frame, offense);
        offense.forEach(move -> move.remove("timestamp_ns"));
        offense.sort(Comparator.comparingInt(move -> (Integer) move.get("shooter")));
        return Map.of("roles", roles, "tracked_bots", bots, "native_actions", offense,
                "tracked_ball", List.of(ball.getPos3().x(), ball.getPos3().y(), ball.getPos3().z(),
                        ball.getVel3().x(), ball.getVel3().y(), ball.getVel3().z()),
                "game_state", frame.getGameState().getState().name());
    }
}
