package ssl.levjepa;

import edu.tigers.sumatra.ai.BaseAiFrame;
import edu.tigers.sumatra.ai.common.PointChecker;
import edu.tigers.sumatra.geometry.Geometry;
import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.math.line.Lines;
import edu.tigers.sumatra.math.vector.IVector2;
import edu.tigers.sumatra.math.vector.Vector2;
import edu.tigers.sumatra.ai.metis.support.behaviors.SupportBehaviorPosition;

import java.util.ArrayList;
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
        var otherPositions = new ArrayList<IVector2>(world.getBots().size());
        for (var bot : world.getBots().values()) {
            if (!bot.getBotId().equals(robot)) otherPositions.add(bot.getPos());
        }
        return rejectionReasonFast(
                frame, robot, world.getBot(robot).getPos(), world.getBall().getPos(), target,
                otherPositions, checker(),
                Geometry.getFieldLength() / 2 - 200,
                Geometry.getFieldWidth() / 2 - 200,
                2 * Geometry.getBotRadius() + 80);
    }

    private static String rejectionReasonFast(
            BaseAiFrame frame, BotID robot, IVector2 start, IVector2 ball, IVector2 target,
            List<IVector2> otherPositions, PointChecker pointChecker,
            double maxX, double maxY, double minBotClearance) {
        if (target == null || !Double.isFinite(target.x()) || !Double.isFinite(target.y())) {
            return "invalid_target_or_robot";
        }
        // Short-circuit cheap geometric bounds and path checks before invoking Sumatra's full PointChecker.
        if (Math.abs(target.x()) > maxX || Math.abs(target.y()) > maxY) return "field_margin";
        var route = Lines.segmentFromPoints(start, target);
        if (route.distanceTo(ball) < 1200) return "ball_carrier_clearance";
        for (int i = 0; i < otherPositions.size(); i++) {
            if (route.distanceTo(otherPositions.get(i)) < minBotClearance) return "straight_path_collision";
        }
        var nativeRejection = pointChecker.findFirstNonMatching(frame, target, robot);
        return nativeRejection.map(reason -> "native_" + reason).orElse("");
    }

    public static List<Candidate> candidates(BaseAiFrame frame, BotID robot, SupportBehaviorPosition nativeTarget) {
        var world = frame.getWorldFrame();
        var position = world.getBot(robot).getPos();
        var ball = world.getBall().getPos();
        var otherPositions = new ArrayList<IVector2>(world.getBots().size());
        IVector2 marker = position;
        double bestMarkerDist = Double.POSITIVE_INFINITY;
        for (var bot : world.getBots().values()) {
            if (bot.getBotId().equals(robot)) continue;
            var botPos = bot.getPos();
            otherPositions.add(botPos);
            if (bot.getBotId().getTeamColor() != robot.getTeamColor()) {
                double d = botPos.distanceTo(position);
                if (d < bestMarkerDist) {
                    bestMarkerDist = d;
                    marker = botPos;
                }
            }
        }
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
        var pointChecker = checker();
        double maxX = Geometry.getFieldLength() / 2 - 200;
        double maxY = Geometry.getFieldWidth() / 2 - 200;
        double minBotClearance = 2 * Geometry.getBotRadius() + 80;
        var result = new ArrayList<Candidate>(names.length);
        result.add(new Candidate(names[0], position, true));
        for (int index = 1; index < names.length; index++) {
            result.add(boundedCandidate(frame, robot, names[index], position, ball, targets[index],
                    otherPositions, pointChecker, maxX, maxY, minBotClearance));
        }
        return result;
    }

    /** Shorten a proposed displacement without changing its direction or relaxing safety checks. */
    private static Candidate boundedCandidate(
            BaseAiFrame frame, BotID robot, String name, IVector2 start, IVector2 ball, IVector2 desired,
            List<IVector2> otherPositions, PointChecker pointChecker,
            double maxX, double maxY, double minBotClearance) {
        var displacement = desired.subtractNew(start);
        for (double scale : new double[] {1, .75, .5, .25}) {
            var target = start.addNew(displacement.multiplyNew(scale));
            if (target.distanceTo(start) >= 250
                    && rejectionReasonFast(frame, robot, start, ball, target, otherPositions,
                            pointChecker, maxX, maxY, minBotClearance).isEmpty()) {
                return new Candidate(name, target, true);
            }
        }
        return new Candidate(name, desired, false);
    }
}
