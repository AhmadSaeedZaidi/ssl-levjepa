import edu.tigers.sumatra.geometry.Geometry;
import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.ids.ETeamColor;
import edu.tigers.sumatra.math.vector.Vector2;
import edu.tigers.sumatra.math.vector.Vector3;
import edu.tigers.sumatra.referee.proto.SslGcRefereeMessage;
import edu.tigers.sumatra.snapshot.SnapObject;
import edu.tigers.sumatra.snapshot.Snapshot;

import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;

/** Reproducible initial conditions. Sumatra computes every action and trajectory after the restart. */
final class TacticalStarts {
    static String supportFamily(int layout, int version) {
        if (layout < 0 || version < 1 || version > 5) throw new IllegalArgumentException("Invalid support schedule");
        String[] families = {"open_midfield_transition", "wing_overload", "central_press", "set_piece_direct"};
        if (version < 5) return families[layout % 4];
        // Preregistered inverse native-shot-yield mixture from the two v4 development cohorts.
        // Multiplication by 37 permutes each 100-ID block, interleaving rather than grouping families.
        int index = (int) Math.floorMod(layout * 37L, 100L);
        return families[index < 38 ? 0 : index < 58 ? 1 : index < 83 ? 2 : 3];
    }

    static Snapshot supportSnapshot(long seed, String family, ETeamColor attack, boolean halted) {
        return supportSnapshot(seed, family, attack, halted, 1);
    }

    static Snapshot supportSnapshot(long seed, String family, ETeamColor attack, boolean halted, int version) {
        String source = switch (family) {
            case "open_midfield_transition" -> version >= 4 ? "support_midfield_advanced" : "moving_support";
            case "wing_overload" -> version >= 4 ? "support_wing_advanced" : "wide_progression";
            case "central_press" -> version >= 3 ? "support_press_midrange"
                    : version == 2 ? "support_press_advanced" : "pressed_center";
            case "set_piece_direct" -> version == 2 ? "support_direct_deeper" : "attacking_third";
            default -> throw new IllegalArgumentException("Unknown support scenario " + family);
        };
        var base = snapshot(seed, source, attack, 4);
        var builder = base.toBuilder().clearBots();
        var command = family.equals("set_piece_direct")
                ? (attack == ETeamColor.BLUE ? SslGcRefereeMessage.Referee.Command.DIRECT_FREE_BLUE
                                            : SslGcRefereeMessage.Referee.Command.DIRECT_FREE_YELLOW)
                : SslGcRefereeMessage.Referee.Command.FORCE_START;
        builder.command(halted ? SslGcRefereeMessage.Referee.Command.HALT : command);
        var ball = base.getBall().getPos();
        // HALT moves the ball to the referee's designated position after 0.5 s.
        // Keep that native behavior aligned with the sampled fixed-possession scenario.
        builder.placementPos(ball.getXYVector());
        double sign = attack == ETeamColor.BLUE ? 1 : -1;
        base.getBots().forEach((bot, state) -> {
            var position = bot.equals(BotID.createBotId(1, attack))
                    ? Vector3.fromXYZ(ball.x() - sign * 105, ball.y(), attack == ETeamColor.BLUE ? 0 : Math.PI)
                    : state.getPos();
            builder.bot(bot, new SnapObject(position, Vector3.zero()));
        });
        return builder.build();
    }

    private record Point(double x, double y) {
        double distance(Point other) {
            return Math.hypot(x - other.x, y - other.y);
        }
    }

    static Snapshot snapshot(long seed, String family, ETeamColor attack, int defenders) {
        var random = new SplittableRandom(seed);
        double side = random.nextBoolean() ? 1 : -1;
        double pressure = uniform(random, 430, 1050);
        boolean moving = family.equals("moving_support") || family.equals("support_midfield_advanced");
        Point ball = switch (family) {
            case "pressed_center" -> point(random, -1100, 1350, -850, 850);
            case "support_press_advanced" -> point(random, 500, 2050, -850, 850);
            case "support_press_midrange" -> point(random, 0, 1750, -850, 850);
            case "support_direct_deeper" -> point(random, 1000, 2350, -1700, 1700);
            case "wide_progression" -> new Point(uniform(random, -1700, 1800), side * uniform(random, 1550, 2500));
            case "support_wing_advanced" -> new Point(uniform(random, -1350, 2150), side * uniform(random, 1550, 2500));
            case "defensive_exit" -> point(random, -2900, -1400, -1750, 1750);
            case "moving_support" -> point(random, -1600, 1600, -1300, 1300);
            case "support_midfield_advanced" -> point(random, -1250, 1950, -1300, 1300);
            case "attacking_third" -> point(random, 1550, 2850, -1700, 1700);
            case "crowded_flank" -> {
                pressure = uniform(random, 320, 620);
                yield new Point(uniform(random, -2400, 2450), side * uniform(random, 1650, 2500));
            }
            default -> throw new IllegalArgumentException("Unknown tactical layout: " + family);
        };
        double sign = attack == ETeamColor.BLUE ? 1 : -1;
        double halfLength = Geometry.getFieldLength() / 2;
        double halfWidth = Geometry.getFieldWidth() / 2;
        var builder = Snapshot.builder().autoContinue(false)
                .command(SslGcRefereeMessage.Referee.Command.FORCE_START)
                .ball(new SnapObject(Vector3.fromXYZ(sign * ball.x(), sign * ball.y(), 0), Vector3.zero()));
        place(builder, attack, 0, new Point(-halfLength + 325, 0), sign, 0, 0);
        place(builder, attack.opposite(), 0, new Point(halfLength - 325, 0), sign, 0, 0);
        var occupied = new ArrayList<>(List.of(ball));
        double inward = ball.y() >= 0 ? -1 : 1;
        Point[] attackers = {
                new Point(ball.x() - 670, ball.y()),
                new Point(ball.x() + 1350, ball.y() + 980 * inward),
                new Point(ball.x() + 1050, ball.y() - 920 * inward),
                new Point(ball.x() + 350, ball.y() + 1750 * inward),
                new Point(ball.x() - 1250, ball.y() + 780 * inward)
        };
        for (int i = 0; i < attackers.length; i++) {
            Point position = available(random, attackers[i], occupied, halfLength, halfWidth, 260);
            double vx = moving && i >= 1 ? uniform(random, -0.40, 0.75) : 0;
            double vy = moving && i >= 1 ? uniform(random, -0.55, 0.55) : 0;
            place(builder, attack, i + 1, position, sign, vx, vy);
        }
        for (int id = 1; id < defenders; id++) {
            Point anchor = switch (id) {
                case 1 -> new Point(ball.x() + pressure, ball.y() + uniform(random, -145, 145));
                case 2 -> new Point(ball.x() + 1300, ball.y() + side * 550);
                case 3 -> new Point(ball.x() + 1800, ball.y() - side * 900);
                case 4 -> new Point(ball.x() + 2200, ball.y() + inward * 1550);
                default -> new Point(ball.x() - 400, ball.y() + inward * 1150);
            };
            Point position = available(random, anchor, occupied, halfLength, halfWidth, id == 1 ? 90 : 350);
            place(builder, attack.opposite(), id, position, sign, 0, 0);
        }
        return builder.build();
    }

    private static Point available(SplittableRandom random, Point anchor, List<Point> occupied,
                                   double halfLength, double halfWidth, double jitter) {
        for (int attempt = 0; attempt < 80; attempt++) {
            Point offset = attempt < 40 ? point(random, -jitter, jitter, -jitter, jitter)
                    : point(random, -halfLength + 350, halfLength - 350, -halfWidth + 250, halfWidth - 250);
            Point candidate = attempt < 40
                    ? new Point(clamp(anchor.x() + offset.x(), halfLength - 390),
                                clamp(anchor.y() + offset.y(), halfWidth - 260)) : offset;
            var xy = Vector2.fromXY(candidate.x(), candidate.y());
            if (Geometry.getPenaltyAreaOur().withMargin(130).isPointInShape(xy)
                    || Geometry.getPenaltyAreaTheir().withMargin(130).isPointInShape(xy)
                    || occupied.stream().anyMatch(other -> candidate.distance(other) < 275)) {
                continue;
            }
            occupied.add(candidate);
            return candidate;
        }
        throw new IllegalStateException("Unable to sample a legal, separated tactical start");
    }

    private static double clamp(double coordinate, double extent) {
        return Math.clamp(coordinate, -extent, extent);
    }

    private static Point point(SplittableRandom random, double x0, double x1, double y0, double y1) {
        return new Point(uniform(random, x0, x1), uniform(random, y0, y1));
    }

    private static double uniform(SplittableRandom random, double lo, double hi) {
        return random.nextDouble(lo, hi);
    }

    private static void place(Snapshot.SnapshotBuilder builder, ETeamColor team, int id, Point point,
                              double sign, double vx, double vy) {
        double angle = (team == ETeamColor.BLUE) ? 0 : Math.PI;
        builder.bot(BotID.createBotId(id, team), new SnapObject(
                Vector3.fromXYZ(sign * point.x(), sign * point.y(), angle), Vector3.fromXYZ(sign * vx, sign * vy, 0)));
    }
}
