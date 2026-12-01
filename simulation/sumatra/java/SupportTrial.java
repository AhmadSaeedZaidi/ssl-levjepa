package ssl.levjepa;

import edu.tigers.sumatra.ai.BaseAiFrame;
import edu.tigers.sumatra.ai.metis.support.behaviors.SupportBehaviorPosition;
import edu.tigers.sumatra.geometry.Geometry;
import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.ids.ETeamColor;
import edu.tigers.sumatra.referee.proto.SslGcRefereeMessage.Referee.Command;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Bounded support waypoint intervention, leaving role execution to native Sumatra. */
public final class SupportTrial {
    private static SupportTrial active;
    private static NativeOnnxScorer shadowScorer;
    private final ETeamColor team;
    private final long trigger;
    private final int action;
    private int selectedAction;
    private boolean controlsAction;
    private boolean executionRecorded;
    private DeadlineSupportPolicy.Thresholds selectionThresholds = new DeadlineSupportPolicy.Thresholds(false, .02, .025);
    private final Command expectedCommand;
    private BotID selected;
    private SupportPolicy.Candidate candidate;
    private List<SupportPolicy.Candidate> triggerCandidates;
    private boolean finished;
    private long overrideDurationNs = 800_000_000L;
    private NativeOnnxScorer fullShadow;
    private int fullShadowCapacity;
    private List<SupportFeatures.Frame> causalPhysics;
    private SupportFeatures.PreparedHistory preparedHistory;
    private String preparationError;
    private double preparationMs;
    private DeadlineSupportPolicy deadlineShadow;
    private long deadlineStarted;
    private final List<Map<String, Object>> events = new ArrayList<>();

    public SupportTrial(BotID controlledRobot, long trigger, int action, List<Long> observedTimes) {
        this(controlledRobot.getTeamColor(), controlledRobot, trigger, action, observedTimes, null);
    }

    /** Choose a native support role at t0, before any arm-specific waypoint is applied. */
    public SupportTrial(ETeamColor team, long trigger, int action, List<Long> observedTimes, Command command) {
        this(team, null, trigger, action, observedTimes, command);
    }

    private SupportTrial(ETeamColor team, BotID controlledRobot, long trigger, int action,
                         List<Long> observedTimes, Command command) {
        if (action < 0 || action >= 5 || observedTimes.size() != 16
                || observedTimes.getLast() > trigger - 10_000_000L) {
            throw new IllegalArgumentException("Invalid action or noncausal support history");
        }
        for (int index = 1; index < observedTimes.size(); index++) {
            if (observedTimes.get(index) - observedTimes.get(index - 1) != 50_000_000L)
                throw new IllegalArgumentException("Support needs sixteen real 20 Hz observations");
        }
        if (controlledRobot != null && (controlledRobot.getNumber() == 0 || controlledRobot.isUninitializedID()))
            throw new IllegalArgumentException("A support robot must be chosen before intervention");
        this.team = team;
        this.selected = controlledRobot;
        this.trigger = trigger;
        this.action = action;
        this.selectedAction = action;
        this.expectedCommand = command;
    }

    public static synchronized void activate(SupportTrial trial) { active = trial; }
    public static synchronized void setShadowScorer(NativeOnnxScorer scorer) { shadowScorer = scorer; }

    /** Pre-match warm-up on sixteen real HALT observations; outputs never control a robot. */
    public static Map<String, Object> warmDecisionPath(BaseAiFrame frame, List<SupportFeatures.Frame> history,
                                                      NativeOnnxScorer scorer, int capacity,
                                                      DeadlineSupportPolicy deadline) throws InterruptedException {
        if (frame.getRefereeMsg().getCommand() != Command.HALT || (scorer == null) != (deadline == null))
            throw new IllegalArgumentException("Decision-path warm-up requires HALT and either geometry only or bounded scoring");
        long started = System.nanoTime();
        var robots = frame.getWorldFrame().getBots().keySet().stream()
                .filter(id -> id.getTeamColor() == frame.getTeamColor() && id.getNumber() != 0)
                .sorted(java.util.Comparator.comparingInt(BotID::getNumber)).toList();
        if (robots.isEmpty()) throw new IllegalArgumentException("No field robots to warm");
        var statuses = new java.util.TreeMap<String, Integer>();
        SupportFeatures.Inputs last = null;
        for (int i = 0; i < 100; i++) {
            long start = System.nanoTime();
            var robot = robots.get(i % robots.size());
            var choices = SupportPolicy.candidates(frame, robot, null);
            if (scorer == null) {
                statuses.merge("geometry_only", 1, Integer::sum);
                continue;
            }
            var position = frame.getSimpleWorldFrame().getBot(robot).getPos();
            var inputs = SupportFeatures.pack(history, frame.getWorldFrame().getTimestamp(),
                    new SupportFeatures.RobotId(frame.getTeamColor().name(), robot.getNumber()),
                    frame.getWorldFrame().isInverted() ? -1 : 1,
                    Geometry.getFieldLength() / 1000, Geometry.getFieldWidth() / 1000, capacity,
                    new double[]{position.x() / 1000, position.y() / 1000},
                    choices.stream().map(c -> new double[]{c.target().x(), c.target().y()}).toArray(double[][]::new));
            boolean[] legal = new boolean[5];
            for (int k = 0; k < 5; k++) legal[k] = choices.get(k).legal();
            var decision = deadline.decide(start, legal, new DeadlineSupportPolicy.Thresholds(false, .02, .025),
                    () -> inputs.score(scorer));
            statuses.merge(decision.status().name(), 1, Integer::sum);
            last = inputs;
        }
        var finalInputs = last;
        // Drain a possible timed-out native call before referee release.
        if (deadline != null) deadline.warm(() -> finalInputs.score(scorer), 1);
        return Map.of("phase", "HALT_before_referee_release", "calls", 100,
                "wall_ms", (System.nanoTime() - started) / 1e6, "status_counts", statuses,
                "history_last_ns", history.getLast().timestamp(), "controls_action", false,
                "robot_ids", robots.stream().map(BotID::getNumber).toList(),
                "mode", scorer == null ? "geometry_only" : "geometry_and_full_model");
    }

    public void configureFullShadow(NativeOnnxScorer scorer, int capacity, List<SupportFeatures.Frame> history,
                                    DeadlineSupportPolicy deadline, Integer preparationSign) {
        fullShadow = scorer;
        fullShadowCapacity = capacity;
        causalPhysics = List.copyOf(history);
        deadlineShadow = deadline;
        if (preparationSign != null) {
            long start = System.nanoTime();
            try {
                preparedHistory = SupportFeatures.prepare(causalPhysics, trigger, team.name(), preparationSign,
                        Geometry.getFieldLength() / 1000, Geometry.getFieldWidth() / 1000, fullShadowCapacity);
            } catch (IllegalArgumentException error) {
                preparationError = error.toString();
            }
            preparationMs = (System.nanoTime() - start) / 1e6;
        }
    }

    public void configureLearnedPolicy(NativeOnnxScorer scorer, int capacity, List<SupportFeatures.Frame> history,
                                       DeadlineSupportPolicy deadline, Integer preparationSign,
                                       DeadlineSupportPolicy.Thresholds thresholds) {
        if (deadline == null || scorer == null || thresholds == null || action != 0)
            throw new IllegalArgumentException("Live policy requires bounded inference and a single policy trial");
        configureFullShadow(scorer, capacity, history, deadline, preparationSign);
        selectionThresholds = thresholds;
        controlsAction = true;
    }

    public void configureFixedPolicy() {
        if (fullShadow != null) throw new IllegalArgumentException("Fixed controls cannot use a learned scorer");
        controlsAction = true;
    }

    private int minLegal = 5;

    public void requireLegalCandidates(int minimum) {
        if (minimum < 2 || minimum > 5) throw new IllegalArgumentException("Invalid minimum legal candidates");
        minLegal = minimum;
    }

    public void setOverrideDurationMs(int duration) {
        if (duration < 10 || duration > 1500 || duration % 10 != 0)
            throw new IllegalArgumentException("Override duration must be on the physics grid up to 1500 ms");
        overrideDurationNs = duration * 1_000_000L;
    }

    public static synchronized void prepare(BaseAiFrame frame, List<BotID> nativeSupporters) {
        if (active == null || active.finished || active.team != frame.getTeamColor()
                || active.selected != null || frame.getWorldFrame().getTimestamp() != active.trigger) return;
        if (frame.getRefereeMsg().getCommand() != active.expectedCommand) return;
        if (active.deadlineShadow != null || active.controlsAction) active.deadlineStarted = System.nanoTime();
        var supporters = nativeSupporters.stream().filter(id -> id.getNumber() != 0)
                .sorted(java.util.Comparator.comparingInt(BotID::getNumber)).toList();
        for (var id : supporters) {
            var candidates = SupportPolicy.candidates(frame, id, null);
            boolean legal = candidates.getFirst().legal()
                    && candidates.stream().filter(SupportPolicy.Candidate::legal).count() >= active.minLegal;
            if (active.selected == null || legal) {
                active.selected = id;
                active.triggerCandidates = candidates;
            }
            if (legal) break;
        }
        active.events.add(Map.of("event", "support_robot_selection", "timestamp_ns", active.trigger,
                "supporters", supporters.stream().map(BotID::getNumber).toList(),
                "robot", active.selected == null ? -1 : active.selected.getNumber()));
        if (shadowScorer != null && active.selected != null) active.shadowScore(frame);
    }

    /** Exercise live feature packing and batched ORT, without letting the random dummy choose an action. */
    private void shadowScore(BaseAiFrame frame) {
        long started = System.nanoTime();
        try {
            var choices = SupportPolicy.candidates(frame, selected, null);
            var world = frame.getWorldFrame();
            var ball = world.getBall();
            var bot = world.getBot(selected);
            var features = new float[5][64];
            for (int actionIndex = 0; actionIndex < 5; actionIndex++) {
                var choice = choices.get(actionIndex);
                double[] base = {ball.getPos().x() / 1000, ball.getPos().y() / 1000,
                        ball.getVel().x(), ball.getVel().y(), bot.getPos().x() / 1000, bot.getPos().y() / 1000,
                        bot.getVel().x(), bot.getVel().y(), Math.sin(bot.getOrientation()), Math.cos(bot.getOrientation()),
                        choice.target().x() / 1000, choice.target().y() / 1000,
                        choice.target().distanceTo(bot.getPos()) / 1000, choice.legal() ? 1 : 0};
                for (int i = 0; i < base.length; i++) features[actionIndex][i] = (float) base[i];
                features[actionIndex][16 + actionIndex] = 1;
                int offset = 24;
                for (var other : world.getBots().values().stream().sorted(java.util.Comparator.comparingInt(
                        item -> item.getBotId().getNumberWithColorOffset())).toList()) {
                    if (offset + 4 > 64) break;
                    features[actionIndex][offset++] = (float) (other.getPos().x() / 1000);
                    features[actionIndex][offset++] = (float) (other.getPos().y() / 1000);
                    features[actionIndex][offset++] = (float) other.getVel().x();
                    features[actionIndex][offset++] = (float) other.getVel().y();
                }
            }
            var predictions = shadowScorer.score(features);
            long elapsed = System.nanoTime() - started;
            events.add(Map.of("event", "onnx_shadow", "timestamp_ns", trigger, "latency_ms", elapsed / 1e6,
                    "deadline_exceeded", elapsed >= 5_000_000L, "candidates", 5,
                    "predictions", predictions, "runtime_version", shadowScorer.version,
                    "feature_schema", "dummy_world_action_64_v1", "controls_action", false));
        } catch (RuntimeException error) {
            events.add(Map.of("event", "onnx_shadow_error", "timestamp_ns", trigger, "message", error.toString()));
        }
    }

    public synchronized int selectedNumber() { return selected == null ? -1 : selected.getNumber(); }

    private int recordExecution(long timestamp, int choice, String reason) {
        if (controlsAction && timestamp == trigger && !executionRecorded) {
            long elapsed = System.nanoTime() - deadlineStarted;
            String requestedReason = reason;
            if (elapsed >= DeadlineSupportPolicy.BUDGET_NS) {
                choice = 0;
                reason = "deadline";
            }
            events.add(Map.of("event", "support_execution", "timestamp_ns", timestamp, "choice", choice,
                    "reason", reason, "requested_reason", requestedReason, "latency_ms", elapsed / 1e6,
                    "controls_action", true));
            executionRecorded = true;
        }
        return choice;
    }

    private SupportFeatures.Inputs packSupport(BaseAiFrame frame, List<SupportPolicy.Candidate> choices) {
        if (preparationError != null) throw new IllegalArgumentException(preparationError);
        var position = frame.getSimpleWorldFrame().getBot(selected).getPos();
        var targets = choices.stream().map(choice -> new double[]{choice.target().x(), choice.target().y()})
                .toArray(double[][]::new);
        var runner = new SupportFeatures.RobotId(team.name(), selected.getNumber());
        var runnerPosition = new double[]{position.x() / 1000, position.y() / 1000};
        int sign = frame.getWorldFrame().isInverted() ? -1 : 1;
        double length = Geometry.getFieldLength() / 1000, width = Geometry.getFieldWidth() / 1000;
        if (preparedHistory != null) {
            if (preparedHistory.trigger() != frame.getWorldFrame().getTimestamp() || preparedHistory.sign() != sign
                    || preparedHistory.fieldLength() != length || preparedHistory.fieldWidth() != width)
                throw new IllegalArgumentException("Pre-decision history context changed before inference");
            return SupportFeatures.attach(preparedHistory, runner, runnerPosition, targets);
        }
        return SupportFeatures.pack(causalPhysics, trigger,
                runner, sign, length, width, fullShadowCapacity, runnerPosition, targets);
    }

    private void shadowScoreFull(BaseAiFrame frame, List<SupportPolicy.Candidate> choices) {
        long start = System.nanoTime();
        try {
            var inputs = packSupport(frame, choices);
            long packed = System.nanoTime();
            var predictions = inputs.score(fullShadow);
            long stop = System.nanoTime();
            events.add(Map.of("event", "onnx_full_shadow", "timestamp_ns", trigger, "latency_ms", (stop - start) / 1e6,
                    "packing_ms", (packed - start) / 1e6, "inference_ms", (stop - packed) / 1e6,
                    "deadline_exceeded", stop - start >= 5_000_000L, "predictions", predictions,
                    "runtime_version", fullShadow.version, "controls_action", false, "preparation_ms", preparationMs));
        } catch (RuntimeException error) {
            events.add(Map.of("event", "onnx_full_shadow_error", "timestamp_ns", trigger, "message", error.toString()));
        }
    }

    private int shadowScoreWithDeadline(BaseAiFrame frame, List<SupportPolicy.Candidate> choices, long started) {
        String eventName = controlsAction ? "learned_support_decision" : "onnx_deadline_shadow";
        try {
            long packingStarted = System.nanoTime();
            var inputs = packSupport(frame, choices);
            long packed = System.nanoTime();
            var legal = new boolean[choices.size()];
            for (int index = 0; index < legal.length; index++) legal[index] = choices.get(index).legal();
            var decision = deadlineShadow.decide(started, legal, selectionThresholds,
                    () -> inputs.score(fullShadow));
            var event = new java.util.LinkedHashMap<String, Object>(Map.of(
                    "event", eventName, "timestamp_ns", trigger, "latency_ms", decision.elapsedNs() / 1e6,
                    "choice", decision.choice(), "status", decision.status().name(), "controls_action", controlsAction,
                    "preparation_ms", preparationMs, "candidate_ms", (packingStarted - started) / 1e6,
                    "packing_ms", (packed - packingStarted) / 1e6));
            if (decision.predictions() != null) event.put("predictions", decision.predictions());
            events.add(event);
            return decision.choice();
        } catch (RuntimeException error) {
            events.add(Map.of("event", eventName + "_error", "timestamp_ns", trigger, "message", error.toString()));
            return 0;
        }
    }

    /** Called after both AIs finish t0; delayed release never shifts the scheduled decision tick. */
    public synchronized void verifyTrigger(BaseAiFrame frame) {
        if (frame.getWorldFrame().getTimestamp() != trigger) throw new IllegalArgumentException("Wrong trigger check tick");
        if (!finished && candidate == null) {
            finished = true;
            events.add(Map.of("event", "ineligible", "timestamp_ns", trigger, "reason",
                    expectedCommand != null && frame.getRefereeMsg().getCommand() != expectedCommand
                            ? "release_not_acknowledged_at_t0" : "no_native_support_assignment_at_t0"));
        }
    }

    public static synchronized SupportBehaviorPosition apply(BaseAiFrame frame, BotID robot,
                                                              SupportBehaviorPosition nativeTarget) {
        if (active == null || frame.getTeamColor() != active.team || active.finished) return nativeTarget;
        return active.update(frame, robot, nativeTarget);
    }

    private SupportBehaviorPosition update(BaseAiFrame frame, BotID robot, SupportBehaviorPosition nativeTarget) {
        long now = frame.getWorldFrame().getTimestamp();
        if (now < trigger || selected == null || !selected.equals(robot)) return nativeTarget;
        if (now >= trigger + overrideDurationNs) {
            finished = true;
            events.add(Map.of("event", "expired", "timestamp_ns", now));
            return nativeTarget;
        }
        if (candidate == null) {
            long decisionStarted = deadlineStarted;
            if ((deadlineShadow != null || controlsAction) && decisionStarted == 0L) {
                decisionStarted = System.nanoTime();
                deadlineStarted = decisionStarted;
            }
            if (now != trigger) {
                finished = true;
                events.add(Map.of("event", "ineligible", "timestamp_ns", now, "reason", "missed_trigger_tick"));
                return nativeTarget;
            }
            var choices = triggerCandidates == null ? SupportPolicy.candidates(frame, robot, nativeTarget) : triggerCandidates;
            events.add(Map.of("event", "support_candidates", "timestamp_ns", now, "robot", robot.getNumber(),
                    "legal", choices.stream().map(SupportPolicy.Candidate::legal).toList(),
                    "rejection_reasons", choices.stream().map(option -> option.legal() ? ""
                            : SupportPolicy.rejectionReason(frame, robot, option.target())).toList(),
                    "targets_team_mm", choices.stream().map(option -> List.of(option.target().x(), option.target().y())).toList()));
            if (!choices.getFirst().legal() || choices.stream().filter(SupportPolicy.Candidate::legal).count() < minLegal
                    || (!choices.get(selectedAction).legal() && !(controlsAction && deadlineShadow == null))) {
                finished = true;
                events.add(Map.of("event", "ineligible", "timestamp_ns", now, "reason", "illegal_candidate"));
                return nativeTarget;
            }
            // Fixed controls stay eligible on the same slate and use native if their rule is illegal.
            if (!choices.get(selectedAction).legal()) selectedAction = 0;
            if (deadlineShadow != null) {
                int decision = shadowScoreWithDeadline(frame, choices, decisionStarted);
                if (controlsAction) selectedAction = decision;
            }
            else if (fullShadow != null) shadowScoreFull(frame, choices);
            candidate = choices.get(selectedAction);
            events.add(Map.of("event", "support_assignment", "timestamp_ns", now,
                    "robot", robot.getNumber(), "action", candidate.name(),
                    "targets_team_mm", choices.stream().map(option -> List.of(option.target().x(), option.target().y())).toList()));
        }
        if (selectedAction == 0) {
            recordExecution(now, 0, "native");
            return nativeTarget;
        }
        if (!SupportPolicy.legal(frame, robot, candidate.target())) {
            finished = true;
            events.add(Map.of("event", "safety_abort", "timestamp_ns", now));
            recordExecution(now, 0, "safety");
            return nativeTarget;
        }
        var destination = SupportBehaviorPosition.fromDestinationAndRotationTarget(candidate.target(), frame.getWorldFrame().getBall().getPos(), 1);
        if (recordExecution(now, selectedAction, "override") == 0) {
            finished = true;
            return nativeTarget;
        }
        events.add(Map.of("event", "waypoint_applied", "timestamp_ns", now));
        return destination;
    }

    public synchronized List<Map<String, Object>> events() { return List.copyOf(events); }
}
