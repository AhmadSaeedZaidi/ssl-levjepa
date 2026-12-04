package ssl.levjepa;

import edu.tigers.sumatra.ai.BaseAiFrame;
import edu.tigers.sumatra.ai.metis.offense.action.RatedOffensiveAction;
import edu.tigers.sumatra.ai.metis.support.behaviors.ESupportBehavior;
import edu.tigers.sumatra.geometry.Geometry;
import edu.tigers.sumatra.ids.ETeamColor;

import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/** A per-team strategy choice shared by native offense and support assignment. */
public final class PlaySelector {
    public static final long PERIOD_NS = 500_000_000L;
    public enum Play { NATIVE_AUTO, CENTRAL_ATTACK, LEFT_OVERLOAD, RIGHT_OVERLOAD, PRESS_SHOOT, POSSESSION_RECYCLE }

    @FunctionalInterface
    public interface Policy {
        Play choose(BaseAiFrame frame);
    }

    private static final class TeamPolicy {
        private final Policy policy;
        private long nextDecision;
        private Play chosen = Play.NATIVE_AUTO;

        TeamPolicy(Policy policy, long firstDecision) {
            this.policy = policy;
            nextDecision = firstDecision;
        }

        synchronized void update(BaseAiFrame frame) {
            long now = frame.getWorldFrame().getTimestamp();
            if (!frame.getGameState().isRunning()) chosen = Play.NATIVE_AUTO;
            if (now < nextDecision) return;
            nextDecision += ((now - nextDecision) / PERIOD_NS + 1) * PERIOD_NS;
            Play proposed = policy.choose(frame);
            chosen = frame.getGameState().isRunning() ? proposed : Play.NATIVE_AUTO;
        }

        synchronized Play current() { return chosen; }
    }

    private static volatile TeamPolicy blue, yellow;

    private PlaySelector() { }

    public static void configure(ETeamColor team, Policy policy, long firstDecision) {
        var settings = policy == null ? null : new TeamPolicy(policy, firstDecision);
        switch (team) {
            case BLUE -> blue = settings;
            case YELLOW -> yellow = settings;
            default -> throw new IllegalArgumentException("Strategy must belong to a team");
        }
    }

    private static TeamPolicy policy(ETeamColor team) {
        return team == ETeamColor.BLUE ? blue : team == ETeamColor.YELLOW ? yellow : null;
    }

    public static void onFrame(BaseAiFrame frame) {
        var configured = policy(frame.getTeamColor());
        if (configured != null) configured.update(frame);
    }

    private static Play current(BaseAiFrame frame) {
        var configured = policy(frame.getTeamColor());
        return configured == null || !frame.getGameState().isRunning() ? Play.NATIVE_AUTO : configured.current();
    }

    public static RatedOffensiveAction offense(BaseAiFrame frame, RatedOffensiveAction nativeChoice,
                                                List<RatedOffensiveAction> candidates) {
        Play play = current(frame);
        if (play == Play.NATIVE_AUTO || nativeChoice == null || nativeChoice.getMove().name().equals("FORCED_PASS"))
            return nativeChoice;
        return candidates.stream()
                .filter(candidate -> candidate.getViability().getType() == nativeChoice.getViability().getType())
                .max(Comparator.comparingDouble(candidate -> offensiveScore(frame, play, candidate)))
                .orElse(nativeChoice);
    }

    private static double offensiveScore(BaseAiFrame frame, Play play, RatedOffensiveAction action) {
        String move = action.getMove().name();
        boolean pass = move.equals("STANDARD_PASS");
        boolean shot = move.contains("GOAL_KICK") || move.equals("FINISHER");
        var target = action.getTarget();
        double x = target.map(point -> point.x() / (Geometry.getFieldLength() / 2)).orElse(0.);
        double y = target.map(point -> point.y() / (Geometry.getFieldWidth() / 2)).orElse(0.);
        double ballX = frame.getWorldFrame().getBall().getPos().x() / (Geometry.getFieldLength() / 2);
        double bias = switch (play) {
            case CENTRAL_ATTACK -> pass ? 1.4 + x - Math.abs(y) : shot ? .7 : 0;
            case LEFT_OVERLOAD, RIGHT_OVERLOAD -> pass ? 1.6 + wing(play) * y : 0;
            case PRESS_SHOOT -> shot ? 2 : 0;
            case POSSESSION_RECYCLE -> move.equals("PROTECT_MOVE") ? 1.7 : pass ? 1.3 - (x - ballX) : 0;
            case NATIVE_AUTO -> 0;
        };
        return action.getViability().getScore() + bias;
    }

    public static ESupportBehavior[] supportOrder(BaseAiFrame frame) {
        var behaviors = ESupportBehavior.values();
        Play play = current(frame);
        if (play != Play.NATIVE_AUTO)
            Arrays.sort(behaviors, Comparator.comparingInt(behavior -> supportRank(play, behavior)));
        return behaviors;
    }

    private static int supportRank(Play play, ESupportBehavior behavior) {
        return switch (play) {
            case CENTRAL_ATTACK -> switch (behavior) {
                case DIRECT_REDIRECTOR, PENALTY_AREA_ATTACKER -> 0;
                case PASS_RECEIVER, REPULSIVE_ATTACKER -> 1;
                default -> 2;
            };
            case LEFT_OVERLOAD, RIGHT_OVERLOAD -> switch (behavior) {
                case REPULSIVE_PASS_RECEIVER, FAKE_PASS_RECEIVER -> 0;
                case PASS_RECEIVER, MIDFIELD -> 1;
                default -> 2;
            };
            case PRESS_SHOOT -> switch (behavior) {
                case MAN_2_MAN_MARKING, DIRECT_REDIRECTOR -> 0;
                case PENALTY_AREA_ATTACKER, BREAKTHROUGH_DEFENSIVE -> 1;
                default -> 2;
            };
            case POSSESSION_RECYCLE -> switch (behavior) {
                case MIDFIELD, PASS_RECEIVER -> 0;
                case REPULSIVE_PASS_RECEIVER -> 1;
                default -> 2;
            };
            case NATIVE_AUTO -> 0;
        };
    }

    public static double supportScore(BaseAiFrame frame, double viability, double x, double y) {
        Play play = current(frame);
        double nx = x / (Geometry.getFieldLength() / 2), ny = y / (Geometry.getFieldWidth() / 2);
        double bias = switch (play) {
            case CENTRAL_ATTACK -> .35 * (nx - Math.abs(ny));
            case LEFT_OVERLOAD, RIGHT_OVERLOAD -> .65 * wing(play) * ny;
            case PRESS_SHOOT -> .35 * nx;
            case POSSESSION_RECYCLE -> -.35 * nx;
            case NATIVE_AUTO -> 0;
        };
        return viability + bias;
    }

    private static int wing(Play play) { return play == Play.LEFT_OVERLOAD ? 1 : -1; }
}
