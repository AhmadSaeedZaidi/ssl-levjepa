package ssl.levjepa;

import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Canonical state-only inference tensors in the same units and slot order as the Python corpus. */
public final class SupportFeatures {
    public static final int TICKS = 16, FEATURES = 24, ACTIONS = 5, ACTION_FEATURES = 8;
    public static final int PLAY_ENTITIES = 23, PLAY_FEATURES = 26;
    public static final int TACTICAL_ACTION_FEATURES = 12;
    private static final long SAMPLE_NS = 50_000_000L, GUARD_NS = 10_000_000L;

    public record RobotId(String team, int id) { }
    public record Robot(RobotId key, double[] pose, double[] velocity, Boolean contact) { }
    public record Frame(long timestamp, double[] ballPosition, double[] ballVelocity, List<Robot> robots) { }
    public record PreparedHistory(List<RobotId> roster, String team, int sign, long trigger, double fieldLength,
                                  double fieldWidth, float[] history, byte[] valid, byte[] opponent) { }
    public record PlayHistory(float[] history, byte[] valid) { }
    public record Inputs(float[] history, byte[] valid, byte[] opponent, float[] actions, long[] controlled) {
        public float[][] score(NativeOnnxScorer scorer) { return scorer.scoreSupport(history, valid, opponent, actions, controlled); }
    }

    private SupportFeatures() { }

    @SuppressWarnings("unchecked")
    public static Frame fromPhysicsRow(Map<String, Object> row) {
        var ball = (Map<String, Object>) row.get("ball");
        var robots = ((List<Map<String, Object>>) row.get("robots")).stream().map(bot -> new Robot(
                new RobotId((String) bot.get("team"), ((Number) bot.get("id")).intValue()),
                (double[]) bot.get("pose_m_rad"), (double[]) bot.get("velocity_mps_radps"),
                (Boolean) bot.get("ball_contact"))).toList();
        return new Frame(((Number) row.get("timestamp_ns")).longValue(), (double[]) ball.get("position_m"),
                (double[]) ball.get("velocity_mps"), robots);
    }

    private static float metricNorm(float x, float y) { return (float) Math.sqrt(x * x + y * y); }

    public static Inputs pack(List<Frame> history, long trigger, RobotId runner, int sign, double fieldLength,
                              double fieldWidth, int capacity, double[] runnerGlobalPosition, double[][] targetsTeamMm) {
        return attach(prepare(history, trigger, runner.team(), sign, fieldLength, fieldWidth, capacity),
                runner, runnerGlobalPosition, targetsTeamMm);
    }

    /** Only stable team, field, and already-captured observations are needed before the decision tick. */
    public static PreparedHistory prepare(List<Frame> history, long trigger, String team, int sign, double fieldLength,
                                          double fieldWidth, int capacity) {
        if (history.size() != TICKS || history.getLast().timestamp() > trigger - GUARD_NS
                || (sign != 1 && sign != -1) || !(fieldLength > 0. && fieldWidth > 0.) || capacity < 3 || capacity > 23
                || !Double.isFinite(fieldLength) || !Double.isFinite(fieldWidth))
            throw new IllegalArgumentException("Invalid support feature schema or history guard");
        var roster = history.getLast().robots().stream().map(Robot::key)
                .sorted(Comparator.comparing(RobotId::team).thenComparingInt(RobotId::id)).toList();
        int active = 1 + roster.size();
        if (active > capacity || roster.stream().noneMatch(id -> id.team().equals(team))
                || roster.stream().allMatch(id -> id.team().equals(team)))
            throw new IllegalArgumentException("Support roster does not fit the exported graph");
        var packed = new float[TICKS * capacity * FEATURES];
        var valid = new byte[capacity];
        var opponent = new byte[capacity];
        valid[0] = 1;
        for (int slot = 1; slot < active; slot++) {
            valid[slot] = 1;
            opponent[slot] = (byte) (roster.get(slot - 1).team().equals(team) ? 0 : 1);
        }
        float halfLength = (float) fieldLength / 2, halfWidth = (float) fieldWidth / 2;
        for (int tick = 0; tick < TICKS; tick++) {
            var frame = history.get(tick);
            if (tick > 0 && frame.timestamp() - history.get(tick - 1).timestamp() != SAMPLE_NS)
                throw new IllegalArgumentException("Support history must use real observations at 20 Hz");
            var byId = new HashMap<RobotId, Robot>();
            for (var bot : frame.robots()) {
                if (byId.put(bot.key(), bot) != null) throw new IllegalArgumentException("Duplicate support robot slot");
            }
            if (byId.size() != roster.size()) throw new IllegalArgumentException("Support robot roster changed");
            int base = tick * capacity * FEATURES;
            float ballX = sign * (float) frame.ballPosition()[0], ballY = sign * (float) frame.ballPosition()[1];
            for (int slot = 0; slot < active; slot++) {
                int offset = base + slot * FEATURES;
                boolean ball = slot == 0;
                var bot = ball ? null : byId.get(roster.get(slot - 1));
                if (!ball && bot == null) throw new IllegalArgumentException("Support robot roster changed");
                double[] pos = ball ? frame.ballPosition() : bot.pose();
                double[] vel = ball ? frame.ballVelocity() : bot.velocity();
                float x = sign * (float) pos[0], y = sign * (float) pos[1];
                float vx = sign * (float) vel[0], vy = sign * (float) vel[1];
                packed[offset] = x / halfLength;
                packed[offset + 1] = y / halfWidth;
                packed[offset + 2] = ball ? (float) pos[2] : 0;
                packed[offset + 3] = vx;
                packed[offset + 4] = vy;
                packed[offset + 5] = ball ? (float) vel[2] : 0;
                packed[offset + 6] = metricNorm(vx, vy);
                if (tick > 0) {
                    int previous = offset - capacity * FEATURES;
                    packed[offset + 7] = (vx - packed[previous + 3]) / .05f;
                    packed[offset + 8] = (vy - packed[previous + 4]) / .05f;
                    packed[offset + 23] = 1;
                }
                if (!ball) {
                    packed[offset + 9] = sign * (float) Math.cos((float) pos[2]);
                    packed[offset + 10] = sign * (float) Math.sin((float) pos[2]);
                    packed[offset + 11] = (float) vel[2];
                    packed[offset + 19] = 1 - opponent[slot];
                    packed[offset + 20] = opponent[slot];
                    packed[offset + 21] = Boolean.TRUE.equals(bot.contact()) ? 1 : 0;
                    packed[offset + 22] = bot.contact() == null ? 0 : 1;
                } else packed[offset + 18] = 1;
                packed[offset + 12] = ballX - x;
                packed[offset + 13] = ballY - y;
                packed[offset + 14] = metricNorm(ballX - x, ballY - y);
                float goalX = halfLength - x, goalY = -y;
                float goalDistance = metricNorm(goalX, goalY);
                packed[offset + 15] = goalDistance;
                packed[offset + 16] = goalX / Math.max(goalDistance, 1e-6f);
                packed[offset + 17] = goalY / Math.max(goalDistance, 1e-6f);
            }
        }
        // The offline corpus passes features through IEEE float16 before model inference.
        for (int i = 0; i < packed.length; i++) {
            packed[i] = Float.float16ToFloat(Float.floatToFloat16(packed[i]));
            if (!Float.isFinite(packed[i])) throw new IllegalArgumentException("Invalid support feature value");
        }
        return new PreparedHistory(roster, team, sign, trigger, fieldLength, fieldWidth, packed, valid, opponent);
    }

    public static Inputs attach(PreparedHistory prepared, RobotId runner, double[] runnerGlobalPosition, double[][] targetsTeamMm) {
        int runnerSlot = 1 + prepared.roster().indexOf(runner);
        if (runnerSlot == 0 || !prepared.team().equals(runner.team()) || targetsTeamMm.length != ACTIONS)
            throw new IllegalArgumentException("Invalid controlled slot or candidate set");
        var actions = new float[ACTIONS * ACTION_FEATURES];
        var controlled = new long[ACTIONS];
        for (int index = 0; index < ACTIONS; index++) {
            int offset = index * ACTION_FEATURES;
            double dx = (float) targetsTeamMm[index][0] / 1000f - prepared.sign() * runnerGlobalPosition[0];
            double dy = (float) targetsTeamMm[index][1] / 1000f - prepared.sign() * runnerGlobalPosition[1];
            actions[offset] = (float) dx;
            actions[offset + 1] = (float) dy;
            actions[offset + 2] = (float) Math.hypot(dx, dy);
            actions[offset + 3 + index] = 1;
            controlled[index] = runnerSlot;
        }
        return new Inputs(prepared.history(), prepared.valid(), prepared.opponent(), actions, controlled);
    }

    public static PlayHistory preparePlay(List<Frame> history, long trigger, String team, int sign,
                                         double fieldLength, double fieldWidth) {
        var prepared = prepare(history, trigger, team, sign, fieldLength, fieldWidth, PLAY_ENTITIES);
        var state = new float[TICKS * PLAY_ENTITIES * PLAY_FEATURES];
        for (int tick = 0; tick < TICKS; tick++) {
            for (int slot = 0; slot < PLAY_ENTITIES && prepared.valid()[slot] != 0; slot++) {
                int index = tick * PLAY_ENTITIES + slot;
                int offset = index * PLAY_FEATURES;
                System.arraycopy(prepared.history(), index * FEATURES, state, offset, FEATURES);
                state[offset + FEATURES] = (float) (fieldLength / 12.0);
                state[offset + FEATURES + 1] = (float) (fieldWidth / 9.0);
            }
        }
        return new PlayHistory(state, prepared.valid());
    }

    /** Append team-frame waypoint geometry from the same guarded history used by Python. */
    public static Inputs enrichActions(Inputs input) {
        var history = input.history();
        var valid = input.valid();
        var opponent = input.opponent();
        var legacy = input.actions();
        if (legacy.length != ACTIONS * ACTION_FEATURES) throw new IllegalArgumentException("Expected the legacy action slate");
        int base = (TICKS - 1) * FEATURES * valid.length;
        var actions = new float[ACTIONS * TACTICAL_ACTION_FEATURES];
        int holder = -1;
        boolean holderContact = false;
        float holderDistance = Float.POSITIVE_INFINITY;
        for (int slot = 1; slot < valid.length; slot++) {
            if (valid[slot] == 0 || opponent[slot] != 0) continue;
            int at = base + slot * FEATURES;
            boolean contact = history[at + 21] > .5f;
            float x = history[at + 12], y = history[at + 13];
            float distance = x * x + y * y;
            if ((contact && !holderContact) || (contact == holderContact && distance < holderDistance)) {
                holder = slot;
                holderContact = contact;
                holderDistance = distance;
            }
        }
        float goalX = history[base + 15] * history[base + 16];
        float goalY = history[base + 15] * history[base + 17];
        for (int k = 0; k < ACTIONS; k++) {
            int original = k * ACTION_FEATURES, target = k * TACTICAL_ACTION_FEATURES;
            int runner = (int) input.controlled()[k], at = base + runner * FEATURES;
            System.arraycopy(legacy, original, actions, target, ACTION_FEATURES);
            float x = legacy[original] - history[at + 12];
            float y = legacy[original + 1] - history[at + 13];
            float lengthSq = Math.max(1e-12f, x * x + y * y);
            float defender = 12f, lane = 12f, spacing = 12f;
            for (int slot = 1; slot < valid.length; slot++) {
                if (valid[slot] == 0) continue;
                int pos = base + slot * FEATURES;
                float px = -history[pos + 12], py = -history[pos + 13];
                if (opponent[slot] != 0) {
                    defender = Math.min(defender, metricNorm(px - x, py - y));
                    float fraction = Math.clamp((px * x + py * y) / lengthSq, 0f, 1f);
                    lane = Math.min(lane, metricNorm(px - fraction * x, py - fraction * y));
                } else if (slot != holder && slot != runner) {
                    spacing = Math.min(spacing, metricNorm(px - x, py - y));
                }
            }
            actions[target + 8] = defender;
            actions[target + 9] = lane;
            actions[target + 10] = metricNorm(goalX - x, goalY - y);
            actions[target + 11] = spacing;
        }
        return new Inputs(history, valid, opponent, actions, input.controlled());
    }
}
