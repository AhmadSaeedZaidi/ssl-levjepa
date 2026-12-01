package ssl.levjepa;

import edu.tigers.sumatra.ai.BaseAiFrame;
import edu.tigers.sumatra.ai.common.PointChecker;
import edu.tigers.sumatra.geometry.Geometry;
import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.math.line.Lines;
import edu.tigers.sumatra.math.vector.IVector2;
import edu.tigers.sumatra.math.vector.Vector2;
import edu.tigers.sumatra.ai.metis.support.behaviors.SupportBehaviorPosition;

import java.util.List;

/** Five support options in team coordinates, filtered before any target override. */
public final class SupportPolicy {
    public record Candidate(String name, IVector2 target, boolean legal) {}

    private static PointChecker checker() {
        return new PointChecker().checkInsideField().checkNotInPenaltyAreas().checkBallDistances()
                .checkPointFreeOfBots().checkConfirmWithKickOffRules();
    }

    public static boolean legal(BaseAiFrame frame, BotID robot, IVector2 target) {
        return rejectionReason(frame, robot, target).isEmpty();
    }

    public static String rejectionReason(BaseAiFrame frame, BotID robot, IVector2 target) {
        var world = frame.getWorldFrame();
        if (target == null || !Double.isFinite(target.x()) || !Double.isFinite(target.y())
                || world.getBot(robot) == null || robot.getNumber() == 0) return "invalid_target_or_robot";
        var nativeRejection = checker().findFirstNonMatching(frame, target, robot);
        if (nativeRejection.isPresent()) return "native_" + nativeRejection.get();
        var ball = world.getBall().getPos();
        var route = Lines.segmentFromPoints(world.getBot(robot).getPos(), target);
        // Keep the whole proposed run away from the ball carrier's current neighborhood.
        if (route.distanceTo(ball) < 1200) return "ball_carrier_clearance";
        if (Math.abs(target.x()) > Geometry.getFieldLength() / 2 - 200
                || Math.abs(target.y()) > Geometry.getFieldWidth() / 2 - 200) return "field_margin";
        boolean collision = world.getBots().values().stream().filter(bot -> !bot.getBotId().equals(robot))
                .anyMatch(bot -> route.distanceTo(bot.getPos()) < 2 * Geometry.getBotRadius() + 80);
        return collision ? "straight_path_collision" : "";
    }

    public static List<Candidate> candidates(BaseAiFrame frame, BotID robot, SupportBehaviorPosition nativeTarget) {
        var world = frame.getWorldFrame();
        var position = world.getBot(robot).getPos();
        var ball = world.getBall().getPos();
        var marker = world.getBots().values().stream()
                .filter(bot -> bot.getBotId().getTeamColor() != robot.getTeamColor())
                .min(java.util.Comparator.comparingDouble(bot -> bot.getPos().distanceTo(position)))
                .map(bot -> bot.getPos()).orElse(position);
        double side = position.y() >= ball.y() ? 1 : -1;
        var towardBall = ball.subtractNew(position);
        double length = Math.max(1, towardBall.getLength2());
        var check = position.addNew(towardBall.multiplyNew(Math.min(1400, Math.max(0, length - 1300)) / length));
        // Native is an explicit no-override action. Its descriptor is anchored at the current robot pose.
        IVector2[] targets = {position,
                Vector2.fromXY(position.x(), position.y() + side * 1600),
                Vector2.fromXY(marker.x() + 1300, marker.y() + side * 600), check,
                Vector2.fromXY(ball.x() + 1300, ball.y() > 0 ? -1400 : 1400)};
        String[] names = {"native", "stretch_wide", "cut_behind_defender", "check_to_ball", "weak_side_pocket"};
        return java.util.stream.IntStream.range(0, names.length)
                .mapToObj(index -> index == 0 ? new Candidate(names[index], position, true)
                        : boundedCandidate(frame, robot, names[index], position, targets[index])).toList();
    }

    /** Shorten a proposed displacement without changing its direction or relaxing safety checks. */
    private static Candidate boundedCandidate(BaseAiFrame frame, BotID robot, String name,
                                               IVector2 start, IVector2 desired) {
        var displacement = desired.subtractNew(start);
        for (double scale : new double[] {1, .75, .5, .25}) {
            var target = start.addNew(displacement.multiplyNew(scale));
            if (target.distanceTo(start) >= 250 && legal(frame, robot, target))
                return new Candidate(name, target, true);
        }
        return new Candidate(name, desired, false);
    }
}
