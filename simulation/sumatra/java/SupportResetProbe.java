import edu.tigers.sumatra.Sumatra;
import edu.tigers.sumatra.ai.AIInfoFrame;
import edu.tigers.sumatra.ai.Agent;
import edu.tigers.sumatra.ai.IAIObserver;
import edu.tigers.sumatra.ids.ETeamColor;
import edu.tigers.sumatra.model.SumatraModel;
import edu.tigers.sumatra.sim.SimState;
import edu.tigers.sumatra.sim.SimulationHelper;
import edu.tigers.sumatra.sim.SumatraSimulator;
import edu.tigers.sumatra.math.vector.Vector3;
import edu.tigers.sumatra.referee.proto.SslGcRefereeMessage.Referee.Command;
import edu.tigers.sumatra.snapshot.SnapObject;
import edu.tigers.sumatra.referee.AReferee;
import edu.tigers.sumatra.referee.control.GcEventFactory;
import edu.tigers.sumatra.ids.BotID;
import ssl.levjepa.SupportTrial;
import ssl.levjepa.NativeOnnxScorer;
import edu.tigers.sumatra.ai.pandora.roles.support.SupportRole;
import edu.tigers.sumatra.ai.pandora.roles.offense.attacker.AttackerRole;
import edu.tigers.sumatra.ai.pandora.roles.offense.PassReceiverRole;
import edu.tigers.sumatra.geometry.Geometry;
import edu.tigers.sumatra.skillsystem.ASkillSystem;
import edu.tigers.sumatra.skillsystem.GenericSkillSystem;
import edu.tigers.sumatra.wp.AWorldPredictor;
import edu.tigers.sumatra.wp.WorldInfoCollector;
import edu.tigers.sumatra.wp.CiGameControllerConnector;
import edu.tigers.sumatra.referee.Referee;
import edu.tigers.sumatra.sim.ISimulatorActionCallback;
import edu.tigers.sumatra.sim.dynamics.bot.SimBotAction;
import edu.tigers.sumatra.sim.dynamics.bot.SimBotState;
import edu.tigers.sumatra.botmanager.BotManager;
import edu.tigers.sumatra.botmanager.data.MatchCommand;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;

/** Tests native fixed-tick reset parity before constructing counterfactual labels. */
public final class SupportResetProbe {
    private static java.util.Random nativeMathRandom() throws ReflectiveOperationException {
        var field = Class.forName("java.lang.Math$RandomNumberGeneratorHolder").getDeclaredField("randomNumberGenerator");
        field.setAccessible(true);
        return (java.util.Random) field.get(null);
    }

    private static long nativeMathState() throws ReflectiveOperationException {
        var field = java.util.Random.class.getDeclaredField("seed");
        field.setAccessible(true);
        return ((java.util.concurrent.atomic.AtomicLong) field.get(nativeMathRandom())).get();
    }

    /** Deliver the real CI command on the last paused frame without publishing another AI tick. */
    private static int acknowledgePausedRelease(SumatraModel model, AIInfoFrame frame, Command expected)
            throws ReflectiveOperationException {
        var world = (WorldInfoCollector) model.getModule(AWorldPredictor.class);
        var field = WorldInfoCollector.class.getDeclaredField("ciGameControllerConnector");
        field.setAccessible(true);
        var connector = (CiGameControllerConnector) field.get(world);
        var referee = (Referee) model.getModule(AReferee.class);
        if (connector == null) throw new IllegalStateException("Paused release requires the native CI controller");
        var inputs = referee.flushChanges();
        for (int exchange = 1; exchange <= 5; exchange++) {
            var results = connector.process(frame.getSimpleWorldFrame(), inputs);
            results.forEach(referee::onNewRefereeMessage);
            if (!results.isEmpty() && results.getLast().getCommand() == expected) return exchange;
            inputs = List.of();
        }
        throw new IllegalStateException("Native referee release was not acknowledged before resuming physics");
    }

    /** Explicit controlled-start actuator policy; physics still advances normally. */
    private static final class PreTriggerHold implements ISimulatorActionCallback {
        private final BotManager manager;
        private final boolean normalizeFeedback;
        volatile boolean enabled;
        long heldFrames;
        PreTriggerHold(BotManager manager, boolean normalizeFeedback) {
            this.manager = manager;
            this.normalizeFeedback = normalizeFeedback;
        }
        void beforeStep() {
            if (enabled && normalizeFeedback) manager.getBots().values().forEach(bot -> {
                bot.sendMatchCommand(new MatchCommand());
                bot.setCurrentTrajectory(null);
            });
        }
        @Override
        public Map<BotID, SimBotAction> nextSimBotActions(Map<BotID, SimBotState> states, long timestamp) {
            if (!enabled) return Map.of();
            heldFrames++;
            return states.keySet().stream().collect(java.util.stream.Collectors.toMap(
                    id -> id, id -> SimBotAction.idle()));
        }
        @Override public void updateConnectedBotList(java.util.Set<BotID> robots) { }
    }

    private static Map<String, Object> observedKinematics(AIInfoFrame frame) {
        var world = frame.getSimpleWorldFrame();
        var robots = new ArrayList<Map<String, Object>>();
        for (var robot : world.getBots().values()) {
            robots.add(Map.of("team", robot.getBotId().getTeamColor().name(), "id", robot.getBotId().getNumber(),
                    "pose_m_rad", new double[] {robot.getPos().x() / 1000, robot.getPos().y() / 1000, robot.getOrientation()},
                    "velocity_mps_radps", new double[] {robot.getVel().x(), robot.getVel().y(), robot.getAngularVel()}));
        }
        var ball = world.getBall();
        return Map.of("timestamp_ns", world.getTimestamp(), "robots", robots,
                "ball", Map.of("position_m", new double[] {ball.getPos3().x() / 1000,
                                ball.getPos3().y() / 1000, ball.getPos3().z() / 1000},
                        "velocity_mps", new double[] {ball.getVel3().x(), ball.getVel3().y(), ball.getVel3().z()}));
    }

    private static Map<String, Object> kinematics(SimState state) {
        var robots = new ArrayList<Map<String, Object>>();
        for (var robot : state.getSimulatedBots().values()) {
            var current = robot.getState();
            robots.add(Map.of("team", robot.getBotId().getTeamColor().name(), "id", robot.getBotId().getNumber(),
                    "pose_m_rad", new double[] {current.getPose().getPos().x() / 1000,
                            current.getPose().getPos().y() / 1000, current.getPose().getOrientation()},
                    "velocity_mps_radps", new double[] {current.getVel().x() / 1000,
                            current.getVel().y() / 1000, current.getVel().z()},
                    "ball_contact", current.isBarrierInterrupted()));
        }
        var ball = state.getSimulatedBall().getState();
        return Map.of("timestamp_ns", state.getSimTime(), "robots", robots,
                "ball", Map.of("position_m", SumatraRecorder.xyz(ball.getPos(), .001),
                        "velocity_mps", SumatraRecorder.xyz(ball.getVel(), .001)));
    }

    private static Map<String, Object> outcomeTick(SimState state) {
        var row = new java.util.LinkedHashMap<String, Object>();
        row.put("timestamp_ns", state.getSimTime());
        row.put("robots", state.getSimulatedBots().values().stream().filter(bot -> bot.getState().isBarrierInterrupted())
                .map(bot -> Map.of("team", bot.getBotId().getTeamColor().name(), "id", bot.getBotId().getNumber(),
                        "ball_contact", true)).toList());
        var kick = state.getLastKickEvent();
        if (kick != null && kick.getTimestamp() == state.getSimTime()) {
            row.put("last_kick_timestamp_ns", kick.getTimestamp());
            row.put("kicking_team", kick.getKickingBot().getTeamColor().name());
            row.put("kicking_bot", kick.getKickingBot().getNumber());
            var command = state.getSimulatedBots().get(kick.getKickingBot()).getAction();
            row.put("kick_command", Map.of("speed_mps", command.getKickSpeed() * .001, "disarmed", command.isDisarm(),
                    "chip", command.isChip()));
            var ball = state.getSimulatedBall().getState().getPos();
            row.put("kick_ball_xy_m", List.of(ball.x() / 1000, ball.y() / 1000));
            row.put("kick_opponents", state.getSimulatedBots().values().stream()
                    .filter(bot -> bot.getBotId().getTeamColor() != kick.getKickingBot().getTeamColor())
                    .map(bot -> {
                        var pos = bot.getState().getPose().getPos();
                        return Map.of("id", bot.getBotId().getNumber(), "xy_m", List.of(pos.x() / 1000, pos.y() / 1000));
                    }).toList());
        }
        var referee = state.getLatestRefereeMessage();
        if (referee != null) {
            row.put("score_blue_yellow", List.of(referee.getBlue().getScore(), referee.getYellow().getScore()));
        }
        return row;
    }

    private static void captureOffense(AIInfoFrame frame, List<Map<String, Object>> output) {
        var roles = frame.getPlayStrategy().getActiveRoles();
        frame.getTacticalField().getOffensiveActions().forEach((id, rated) -> {
            var move = rated.getMove();
            if (move == null) return;
            var event = new java.util.LinkedHashMap<String, Object>(Map.of(
                    "timestamp_ns", frame.getSimpleWorldFrame().getTimestamp(),
                    "team", frame.getTeamColor().name(), "shooter", id.getNumber(), "move", move.name(),
                    "sender_has_action", roles.get(id) instanceof AttackerRole attack && attack.getAction() == rated.getAction()));
            var action = rated.getAction();
            var pass = action == null ? null : action.getPass();
            if (pass != null) {
                var receiver = pass.getReceiver();
                event.put("intended_receiver", receiver.getNumber());
                event.put("receiver_has_pass", roles.get(receiver) instanceof PassReceiverRole role && role.getIncomingPass() == pass);
            }
            output.add(event);
        });
    }

    private static List<Map<String, Object>> activeRoles(AIInfoFrame frame) {
        return frame.getPlayStrategy().getActiveRoles().entrySet().stream()
                .sorted(java.util.Comparator.comparingInt(entry -> entry.getKey().getNumber()))
                .map(entry -> Map.<String, Object>of("robot", entry.getKey().getNumber(),
                        "role", entry.getValue().getClass().getSimpleName())).toList();
    }

    private static Map<String, Object> nativeDecisionTrace(AIInfoFrame frame) {
        var offense = new ArrayList<Map<String, Object>>();
        captureOffense(frame, offense);
        var referee = frame.getRefereeMsg();
        return Map.of("timestamp_ns", frame.getSimpleWorldFrame().getTimestamp(),
                "command", referee.getCommand().name(), "command_counter", referee.getCmdCounter(),
                "stage", referee.getStage().name(), "game_state", frame.getGameState().getState().name(),
                "available_robots", frame.getWorldFrame().getTigerBotsAvailable().keySet().stream()
                        .map(BotID::getNumber).sorted().toList(),
                "native_roles", activeRoles(frame), "native_offense", offense);
    }

    private static void awaitAiBootstrap(Agent agent, long timestamp) throws InterruptedException {
        long deadline = System.nanoTime() + 2_000_000_000L;
        // Native Ai intentionally consumes its first frame without publishing an IAIObserver event.
        for (var team : edu.tigers.sumatra.ids.EAiTeam.values()) {
            var ai = agent.getAi(team).orElseThrow();
            while (ai.getLatestAiFrame() == null || ai.getLatestAiFrame().getSimpleWorldFrame().getTimestamp() != timestamp) {
                if (System.nanoTime() >= deadline) throw new IllegalStateException("Missing paused AI bootstrap for " + team);
                Thread.sleep(1);
            }
        }
    }

    private static final class Barrier implements IAIObserver {
        private final Map<ETeamColor, Long> latest = new EnumMap<>(ETeamColor.class);
        private final Map<ETeamColor, AIInfoFrame> frames = new EnumMap<>(ETeamColor.class);

        synchronized void clear() { latest.clear(); frames.clear(); }

        synchronized AIInfoFrame frame(ETeamColor team) { return frames.get(team); }

        @Override
        public synchronized void onNewAIInfoFrame(AIInfoFrame frame) {
            latest.put(frame.getTeamColor(), frame.getWorldFrame().getTimestamp());
            frames.put(frame.getTeamColor(), frame);
            notifyAll();
        }

        synchronized boolean await(long timestamp) throws InterruptedException {
            long end = System.nanoTime() + 2_000_000_000L;
            while (latest.getOrDefault(ETeamColor.BLUE, -1L) != timestamp
                    || latest.getOrDefault(ETeamColor.YELLOW, -1L) != timestamp) {
                long remaining = end - System.nanoTime();
                if (remaining <= 0) return false;
                wait(Math.max(1, remaining / 1_000_000));
            }
            return true;
        }
    }

    public static void main(String[] args) {
        try {
            run(args);
            System.exit(0);
        } catch (Throwable error) {
            error.printStackTrace();
            System.exit(1);
        }
    }

    private static void run(String[] args) throws Exception {
        var app = new Sumatra();
        app.setHeadless(true);
        app.setModuli("ssl_record");
        app.setAiBlue(true);
        app.setAiYellow(true);
        app.run();
        var model = SumatraModel.getInstance();
        var simulator = model.getModule(SumatraSimulator.class);
        var agent = model.getModule(Agent.class);
        simulator.pause();
        simulator.setManageBotCount(false);
        var field = SumatraSimulator.class.getDeclaredField("simState");
        field.setAccessible(true);
        var barrier = new Barrier();
        agent.addObserver(barrier);
        String[] families = {"open_midfield_transition", "wing_overload", "central_press", "set_piece_direct"};
        int count = Integer.parseInt(args[1]);
        boolean fixedPossession = args.length > 2 && args[2].equals("fixed_possession");
        boolean supportRun = args.length > 3 && args[3].equals("support");
        boolean synchronousSkills = args.length > 4 && args[4].equals("sync_skills");
        int onlyAction = args.length > 5 ? Integer.parseInt(args[5]) : -1;
        boolean firstRelease = args.length > 6 && args[6].equals("first_release");
        boolean holdBeforeTrigger = args.length > 7 && args[7].equals("hold_before_trigger");
        int[] layoutIds = args.length > 8 && !args[8].equals("-")
                ? java.util.Arrays.stream(args[8].split(",")).mapToInt(Integer::parseInt).toArray()
                : java.util.stream.IntStream.range(0, count).toArray();
        if (layoutIds.length != count) throw new IllegalArgumentException("Layout schedule length differs from count");
        int releaseTicks = firstRelease ? 0 : args.length > 9 ? Integer.parseInt(args[9]) : 10;
        boolean seedNativeMath = args.length > 10 && args[10].equals("seed_math");
        boolean resetSkills = args.length > 11 && args[11].equals("reset_skills");
        boolean normalizeHeldFeedback = args.length > 12 && args[12].equals("normalize_held_feedback");
        boolean pausedRelease = args.length > 14 && args[14].equals("paused_release");
        boolean lockstepWarmup = args.length > 16 && args[16].equals("lockstep_warmup");
        String startGenerator = args.length > 15 ? args[15] : "support_starts_v1";
        int startVersion = switch (startGenerator) {
            case "support_starts_v1" -> 1;
            case "balanced_starts_v2" -> 2;
            case "balanced_starts_v3" -> 3;
            case "balanced_starts_v4" -> 4;
            case "balanced_starts_v5" -> 5;
            default -> throw new IllegalArgumentException("Unknown start generator " + startGenerator);
        };
        NativeOnnxScorer shadow = args.length > 13 && !args[13].equals("-")
                ? new NativeOnnxScorer(Path.of(args[13]), Path.of("C:/Windows/System32/onnxruntime.dll")) : null;
        int fullCapacity = args.length > 18 ? Integer.parseInt(args[18]) : 13;
        int fullThreads = args.length > 19 ? Integer.parseInt(args[19]) : 1;
        NativeOnnxScorer fullShadow = args.length > 17 && !args[17].equals("-")
                ? new NativeOnnxScorer(Path.of(args[17]), Path.of("C:/Windows/System32/onnxruntime.dll"), fullThreads) : null;
        boolean learnedPolicy = args.length > 20 && args[20].equals("learned_policy");
        var deadlineShadow = args.length > 20 && (args[20].equals("deadline_shadow") || learnedPolicy)
                ? new ssl.levjepa.DeadlineSupportPolicy() : null;
        boolean prepareHistory = args.length > 21 && args[21].equals("prepare_history_before_trigger");
        boolean warmDeadlineWorker = args.length > 22 && args[22].equals("warm_deadline_worker");
        int physicsTraceTicks = args.length > 23 ? Integer.parseInt(args[23]) : 10;
        boolean warmDecisionPath = args.length > 24 && args[24].equals("warm_decision_path_during_halt");
        Long actionOrderSeed = args.length > 25 && !args[25].equals("-") ? Long.valueOf(args[25]) : null;
        var policyThresholds = new ssl.levjepa.DeadlineSupportPolicy.Thresholds(
                args.length > 28 && args[28].equals("native_only"),
                args.length > 26 ? Double.parseDouble(args[26]) : .02,
                args.length > 27 ? Double.parseDouble(args[27]) : .025);
        int fixedPolicyAction = args.length > 29 ? Integer.parseInt(args[29]) : -1;
        int minLegal = args.length > 30 ? Integer.parseInt(args[30]) : 5;
        boolean dynamicPretrigger = args.length > 31 && args[31].equals("dynamic_pretrigger");
        int overrideDurationMs = args.length > 32 ? Integer.parseInt(args[32]) : 800;
        if (dynamicPretrigger && (!supportRun || !holdBeforeTrigger || !pausedRelease || !lockstepWarmup
                || releaseTicks != 80)) throw new IllegalArgumentException("Dynamic history needs 80 native release ticks");
        if (fixedPolicyAction < -1 || fixedPolicyAction > 4 || (fixedPolicyAction >= 0
                && (learnedPolicy || fullShadow != null || onlyAction != fixedPolicyAction)))
            throw new IllegalArgumentException("Fixed policy needs one matching action and no learned model");
        if (learnedPolicy && (fullShadow == null || onlyAction != 0))
            throw new IllegalArgumentException("Learned policy needs a full model and one policy trial per layout");
        if (warmDecisionPath && (!fixedPossession ||
                (fixedPolicyAction < 0 && (fullShadow == null || deadlineShadow == null))))
            throw new IllegalArgumentException("Decision-path warm-up needs fixed HALT starts and either a fixed control or bounded full scoring");
        if (physicsTraceTicks < 0 || physicsTraceTicks > 250) throw new IllegalArgumentException("Invalid physics trace horizon");
        if (fullShadow != null) {
            var valid = new byte[fullCapacity];
            var opponent = new byte[fullCapacity];
            valid[0] = 1; valid[1] = 1; valid[2] = 1; opponent[2] = 1;
            var emptyHistory = new float[16 * fullCapacity * 24];
            var descriptors = new float[40];
            var slots = new long[]{1, 1, 1, 1, 1};
            if (warmDeadlineWorker) {
                if (deadlineShadow == null) throw new IllegalArgumentException("Worker warm-up needs deadline scoring");
                deadlineShadow.warm(() -> fullShadow.scoreSupport(emptyHistory, valid, opponent, descriptors, slots), 150);
            } else {
                for (int repeat = 0; repeat < 150; repeat++)
                    fullShadow.scoreSupport(emptyHistory, valid, opponent, descriptors, slots);
            }
        }
        if (shadow != null) {
            var warmup = new float[5][64];
            for (int repeat = 0; repeat < 200; repeat++) shadow.score(warmup);
            SupportTrial.setShadowScorer(shadow);
        }
        if (normalizeHeldFeedback && (!holdBeforeTrigger || !synchronousSkills))
            throw new IllegalArgumentException("Held feedback normalization requires idle hold and synchronous skills");
        if (onlyAction < -1 || onlyAction > 4) throw new IllegalArgumentException("Invalid diagnostic action");
        var skills = (GenericSkillSystem) model.getModule(ASkillSystem.class);
        var hold = new PreTriggerHold(model.getModule(BotManager.class), normalizeHeldFeedback);
        if (holdBeforeTrigger) simulator.addSimulatorActionCallback(hold);
        if (synchronousSkills) model.getModule(AWorldPredictor.class).removeConsumer(skills);
        boolean decisionPathWarmed = false;
        try (var output = Files.newBufferedWriter(Path.of(args[0]), StandardOpenOption.CREATE_NEW)) {
            for (int layout : layoutIds) {
                long seed = new SplittableRandom(2026113001L + layout).nextLong();
                String family = TacticalStarts.supportFamily(layout, startVersion);
                int familyIndex = java.util.Arrays.asList(families).indexOf(family);
                int colorParity = startVersion > 1 ? (layout / 4 + layout % 4) % 2 : layout % 2;
                var team = colorParity == 0 ? ETeamColor.BLUE : ETeamColor.YELLOW;
                int[] actionOrder = {0, 1, 2, 3, 4};
                if (actionOrderSeed != null) {
                    var ordering = new SplittableRandom(seed ^ actionOrderSeed);
                    for (int i = actionOrder.length - 1; i > 0; i--) {
                        int j = ordering.nextInt(i + 1), previous = actionOrder[i];
                        actionOrder[i] = actionOrder[j]; actionOrder[j] = previous;
                    }
                }
                for (int orderIndex = 0; orderIndex < 5; orderIndex++) {
                    int replicate = actionOrder[orderIndex];
                    if (onlyAction >= 0 && replicate != onlyAction) continue;
                    if (resetSkills) {
                        var oldExecutors = skills.getExecutorService();
                        skills.stopModule();
                        if (!oldExecutors.awaitTermination(2, java.util.concurrent.TimeUnit.SECONDS))
                            throw new IllegalStateException("Old skill executors did not terminate");
                        skills.deinitModule();
                        skills.initModule();
                        skills.startModule();
                        if (synchronousSkills) model.getModule(AWorldPredictor.class).removeConsumer(skills);
                    }
                    barrier.clear();
                    var snapshot = TacticalStarts.supportSnapshot(seed, family, team, fixedPossession, startVersion);
                    SupportTrial.activate(null);
                    hold.heldFrames = 0;
                    hold.enabled = holdBeforeTrigger;
                    if (seedNativeMath) nativeMathRandom().setSeed(seed);
                    long initialMathState = seedNativeMath ? nativeMathState() : -1;
                    SimulationHelper.loadSimulation(snapshot);
                    if (fixedPossession) {
                        long deadline = System.nanoTime() + 3_000_000_000L;
                        while (((SimState) field.get(simulator)).getLatestRefereeMessage() == null
                                || ((SimState) field.get(simulator)).getLatestRefereeMessage().getCommand() != Command.HALT) {
                            if (System.nanoTime() > deadline) throw new IllegalStateException("HALT was not acknowledged");
                            Thread.sleep(5);
                        }
                    }
                    if (lockstepWarmup) {
                        // The stock reset publishes an empty frame followed by the populated snapshot.
                        // Recreate the native agents after that sequence and bootstrap on the populated frame only.
                        agent.reset();
                        barrier.clear();
                        simulator.publishFilteredVisionFrame();
                        awaitAiBootstrap(agent, ((SimState) field.get(simulator)).getSimTime());
                    }
                    var initial = kinematics((SimState) field.get(simulator));
                    var history = new ArrayList<Map<String, Object>>();
                    var predecisionPhysics = new ArrayList<Map<String, Object>>();
                    Map<String, Object> trigger = null;
                    int missed = 0;
                    for (int tick = 0; tick <= 80; tick++) {
                        hold.beforeStep();
                        simulator.step().orElseThrow().get();
                        var state = (SimState) field.get(simulator);
                        var row = kinematics(state);
                        if (tick % 5 == 0 && tick < 80) history.add(row);
                        if (supportRun && tick % 5 == 1) predecisionPhysics.add(row);
                        if (tick == 80) trigger = row;
                        if (lockstepWarmup || tick >= 10) {
                            if (!barrier.await(state.getSimTime())) {
                                if (lockstepWarmup) throw new IllegalStateException("Missing warm-up AI tick " + tick);
                                missed++;
                            }
                            else if (synchronousSkills) processSkills(skills, barrier);
                        }
                    }
                    var result = new java.util.LinkedHashMap<String, Object>(Map.of(
                            "layout_id", layout, "replicate", replicate, "source_family", family,
                            "initial", initial, "trigger", trigger, "history", history, "missed_ai_ticks", missed,
                            "mode", fixedPossession ? "halted_zero_velocity" : "native_play"));
                    result.put("synchronous_skills", synchronousSkills);
                    result.put("autoref_mode", model.getModule(edu.tigers.autoreferee.module.AutoRefModule.class).getMode().name());
                    result.put("support_controller", learnedPolicy ? "learned_policy" : fixedPolicyAction >= 0 ? "fixed_policy" : "scheduled_action");
                    result.put("action_execution_order", java.util.Arrays.stream(actionOrder).boxed().toList());
                    result.put("execution_order_rank", orderIndex);
                    result.put("lockstep_warmup", lockstepWarmup);
                    result.put("decision_schedule", firstRelease ? "first_release_frame" : "after_" + releaseTicks + "_release_frames");
                    result.put("pretrigger_actuator_policy", dynamicPretrigger ? "idle_until_referee_release"
                            : holdBeforeTrigger ? "all_robots_idle" : "native");
                    result.put("override_duration_ms", overrideDurationMs);
                    result.put("start_generator", startGenerator);
                    result.put("reset_skill_module", resetSkills);
                    result.put("normalize_held_command_feedback", normalizeHeldFeedback);
                    if (seedNativeMath) {
                        result.put("native_math_seed", seed);
                        result.put("native_math_initial_state", initialMathState);
                    }
                    if (supportRun) {
                        var state = (SimState) field.get(simulator);
                        if (warmDecisionPath && !decisionPathWarmed) {
                            result.put("pre_match_decision_warmup", SupportTrial.warmDecisionPath(barrier.frame(team).getBaseAiFrame(),
                                    history.stream().map(ssl.levjepa.SupportFeatures::fromPhysicsRow).toList(),
                                    fullShadow, fullCapacity, deadlineShadow));
                            decisionPathWarmed = true;
                        }
                        history.add(trigger);
                        var command = family.equals("set_piece_direct")
                                ? (team == ETeamColor.BLUE ? Command.DIRECT_FREE_BLUE : Command.DIRECT_FREE_YELLOW)
                                : Command.FORCE_START;
                        model.getModule(AReferee.class).sendGameControllerEvent(GcEventFactory.command(command));
                        if (pausedRelease) result.put("paused_release_ci_exchanges",
                                acknowledgePausedRelease(model, barrier.frame(team), command));
                        if (dynamicPretrigger) hold.enabled = false;
                        var releases = new ArrayList<Map<String, Object>>();
                        result.put("native_before_release", nativeDecisionTrace(barrier.frame(team)));
                        for (int attempt = 0; attempt < releaseTicks; attempt++) {
                            hold.beforeStep();
                            simulator.step().orElseThrow().get();
                            state = (SimState) field.get(simulator);
                            if (!barrier.await(state.getSimTime())) throw new IllegalStateException("Missing release frame");
                            if (synchronousSkills) processSkills(skills, barrier);
                            releases.add(nativeDecisionTrace(barrier.frame(team)));
                            if ((attempt + 1) % 5 == 0) history.add(kinematics(state));
                            if (attempt % 5 == 0) predecisionPhysics.add(kinematics(state));
                            // Fixed duration in every arm: do not let asynchronous referee delivery set t0.
                        }
                        result.put("release_frames", releases);
                        if (!firstRelease && !dynamicPretrigger && (state.getLatestRefereeMessage() == null || state.getLatestRefereeMessage().getCommand() != command))
                            throw new IllegalStateException("Play command " + command + " was not acknowledged at layout "
                                    + layout + " replicate " + replicate + ", observed "
                                    + (state.getLatestRefereeMessage() == null ? "null" : state.getLatestRefereeMessage().getCommand()));
                        long actionTick = state.getSimTime() + 10_000_000L;
                        predecisionPhysics.removeIf(frame -> ((Number) frame.get("timestamp_ns")).longValue()
                                < actionTick - 750_000_000L);
                        for (int i = 0; i < 15; i++) {
                            if (predecisionPhysics.size() != 15
                                    || ((Number) predecisionPhysics.get(i).get("timestamp_ns")).longValue()
                                            != actionTick - (15L - i) * 50_000_000L) {
                                throw new IllegalStateException("Misaligned target-only lead-in");
                            }
                        }
                        while (history.size() > 16) history.removeFirst();
                        var times = history.stream().map(row -> ((Number) row.get("timestamp_ns")).longValue()).toList();
                        var nativeFrame = barrier.frame(team);
                        var supporters = nativeFrame.getPlayStrategy().getActiveRoles().entrySet().stream()
                                .filter(entry -> entry.getValue() instanceof SupportRole)
                                .map(Map.Entry::getKey).sorted(java.util.Comparator.comparingInt(BotID::getNumber)).toList();
                        result.put("preintervention_supporters", supporters.stream().map(BotID::getNumber).toList());
                        var controlled = supporters.stream().filter(id -> ssl.levjepa.SupportPolicy
                                .candidates(nativeFrame.getBaseAiFrame(), id, null).stream()
                                .allMatch(ssl.levjepa.SupportPolicy.Candidate::legal)).findFirst()
                                .orElse(supporters.isEmpty() ? null : supporters.getFirst());
                        result.put("controlled_robot", controlled == null ? -1 : controlled.getNumber());
                        // Role selection belongs to t0; the previous AI frame can assign a different role.
                        var trial = new SupportTrial(team, actionTick, replicate, times,
                                dynamicPretrigger ? nativeFrame.getRefereeMsg().getCommand() : command);
                        trial.requireLegalCandidates(minLegal);
                        trial.setOverrideDurationMs(overrideDurationMs);
                        if (fixedPolicyAction >= 0) trial.configureFixedPolicy();
                        if (learnedPolicy) trial.configureLearnedPolicy(fullShadow, fullCapacity,
                                history.stream().map(ssl.levjepa.SupportFeatures::fromPhysicsRow).toList(), deadlineShadow,
                                prepareHistory ? (nativeFrame.getWorldFrame().isInverted() ? -1 : 1) : null,
                                policyThresholds);
                        else if (fullShadow != null) trial.configureFullShadow(fullShadow, fullCapacity,
                                history.stream().map(ssl.levjepa.SupportFeatures::fromPhysicsRow).toList(), deadlineShadow,
                                prepareHistory ? (nativeFrame.getWorldFrame().isInverted() ? -1 : 1) : null);
                        SupportTrial.activate(trial);
                        var future = new ArrayList<Map<String, Object>>();
                        var outcomeTicks = new ArrayList<Map<String, Object>>();
                        var initialPhysics = new ArrayList<Map<String, Object>>();
                        var decisionTrace = new ArrayList<Map<String, Object>>();
                        var offense = new ArrayList<Map<String, Object>>();
                        for (int tick = 0; tick <= 250; tick++) {
                            hold.beforeStep();
                            simulator.step().orElseThrow().get();
                            state = (SimState) field.get(simulator);
                            if (tick <= physicsTraceTicks) initialPhysics.add(SumatraRecorder.record(state, layout,
                                    "support_initial_physics", seed, tick, familyIndex));
                            if (tick == 0) {
                                var intervention = kinematics(state);
                                result.put("intervention_state", intervention);
                                predecisionPhysics.add(intervention);
                            }
                            if (!barrier.await(state.getSimTime())) throw new IllegalStateException("Missing support AI tick");
                            if (physicsTraceTicks > 10 && tick <= physicsTraceTicks) {
                                decisionTrace.add(Map.of("timestamp_ns", state.getSimTime(),
                                        "BLUE", nativeDecisionTrace(barrier.frame(ETeamColor.BLUE)),
                                        "YELLOW", nativeDecisionTrace(barrier.frame(ETeamColor.YELLOW))));
                            }
                            if (tick == 0) trial.verifyTrigger(barrier.frame(team).getBaseAiFrame());
                            if (tick == 0 && firstRelease) {
                                releases.add(nativeDecisionTrace(barrier.frame(team)));
                            }
                            if (tick == 0) {
                                hold.enabled = false;
                                result.put("held_physics_frames", hold.heldFrames);
                            }
                            if (synchronousSkills) processSkills(skills, barrier);
                            if (tick == 0) {
                                var decision = barrier.frame(team);
                                var referee = state.getLatestRefereeMessage();
                                result.put("score_blue_yellow_at_t0", List.of(referee.getBlue().getScore(), referee.getYellow().getScore()));
                                result.put("field_geometry_m", Map.of("length", Geometry.getFieldLength() / 1000,
                                        "width", Geometry.getFieldWidth() / 1000, "goal_width", Geometry.getGoalTheir().getWidth() / 1000));
                                if (seedNativeMath) result.put("native_math_state_at_t0", nativeMathState());
                                result.put("intervention_observation", observedKinematics(decision));
                                result.put("decision_context", Map.of("team", team.name(),
                                        "team_frame_inverted", decision.getWorldFrame().isInverted(),
                                        "referee_command", decision.getRefereeMsg().getCommand().name(),
                                        "stage", decision.getRefereeMsg().getStage().name(),
                                        "game_state", decision.getGameState().getState().name(),
                                        "for_team", decision.getGameState().getForTeam().name()));
                                result.put("native_roles_at_t0", activeRoles(decision));
                                result.put("bot_id_hashes_at_t0", decision.getSimpleWorldFrame().getBots().keySet().stream()
                                        .sorted(BotID.getComparator()).map(id -> List.of(id.getTeamColor().name(),
                                                id.getNumber(), id.hashCode())).toList());
                                result.put("native_trajectory_predictions_at_t0", decision.getSimpleWorldFrame().getBots().values().stream()
                                        .map(bot -> Map.of("team", bot.getBotId().getTeamColor().name(),
                                                "robot", bot.getBotId().getNumber(),
                                                "has_trajectory", bot.getCurrentTrajectory().isPresent(),
                                                "predicted_position_1s_m", List.of(bot.getPosByTime(1).x() / 1000,
                                                        bot.getPosByTime(1).y() / 1000))).toList());
                            }
                            if (tick > 0 && tick % 5 == 0) future.add(SumatraRecorder.record(state, layout, "support_smoke", seed, tick, familyIndex));
                            if (tick > 0) outcomeTicks.add(outcomeTick(state));
                            captureOffense(barrier.frame(ETeamColor.BLUE), offense);
                            captureOffense(barrier.frame(ETeamColor.YELLOW), offense);
                        }
                        result.put("support_events", trial == null ? List.of(Map.of("event", "ineligible",
                                "reason", "no_native_support_role", "timestamp_ns", actionTick)) : trial.events());
                        result.put("controlled_robot", trial.selectedNumber());
                        result.put("status", "completed");
                        result.put("future", future);
                        result.put("target_prefix_physics", predecisionPhysics);
                        result.put("outcome_ticks_100hz", outcomeTicks);
                        result.put("initial_physics_100hz", initialPhysics);
                        if (!decisionTrace.isEmpty()) result.put("native_decisions_100hz", decisionTrace);
                        result.put("offense_observations", offense);
                        if (seedNativeMath) result.put("native_math_state_at_end", nativeMathState());
                        SupportTrial.activate(null);
                    }
                    output.write(SumatraRecorder.JSON.writeValueAsString(result));
                    output.newLine();
                    output.flush();
                }
                System.out.println("Completed trigger parity layout " + layout);
            }
        } finally {
            SupportTrial.activate(null);
            SupportTrial.setShadowScorer(null);
            if (shadow != null) shadow.close();
            if (deadlineShadow != null) deadlineShadow.close();
            if (fullShadow != null) fullShadow.close();
            hold.enabled = false;
            if (holdBeforeTrigger) simulator.removeSimulatorActionCallback(hold);
            agent.removeObserver(barrier);
            if (synchronousSkills) model.getModule(AWorldPredictor.class).addConsumer(skills);
        }
    }

    private static void processSkills(GenericSkillSystem skills, Barrier barrier) {
        var frame = barrier.frame(ETeamColor.BLUE).getWorldFrameWrapper();
        skills.process(frame, ETeamColor.BLUE);
        skills.process(frame, ETeamColor.YELLOW);
    }
}
