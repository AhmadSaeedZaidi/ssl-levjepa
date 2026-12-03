import edu.tigers.sumatra.Sumatra;
import edu.tigers.sumatra.ai.Agent;
import edu.tigers.sumatra.geometry.Geometry;
import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.ids.ETeamColor;
import edu.tigers.sumatra.math.vector.Vector3;
import edu.tigers.sumatra.model.SumatraModel;
import edu.tigers.sumatra.referee.proto.SslGcRefereeMessage.Referee.Command;
import edu.tigers.sumatra.sim.SimState;
import edu.tigers.sumatra.sim.SimulationHelper;
import edu.tigers.sumatra.sim.SumatraSimulator;
import edu.tigers.sumatra.skillsystem.ASkillSystem;
import edu.tigers.sumatra.skillsystem.GenericSkillSystem;
import edu.tigers.sumatra.snapshot.SnapObject;
import edu.tigers.sumatra.snapshot.Snapshot;
import edu.tigers.sumatra.wp.AWorldPredictor;
import edu.tigers.autoreferee.engine.EAutoRefMode;
import edu.tigers.autoreferee.module.AutoRefModule;
import ssl.levjepa.PlaySelector;
import ssl.levjepa.PlayInference;
import ssl.levjepa.SupportFeatures;
import ssl.levjepa.StickyPlay;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;

/** Dynamic play-selector segments with an optional recorded warm-up for branch qualification. */
public final class PlaySelectorRollout {
    private static final long TICK_NS = 10_000_000L;
    private static final int LEAD_IN_TICKS = 80;
    private static final int REPLAY_BRANCH_TICKS = 4;
    private static final double EXPLORATION = .7;
    private record Prepared(long decision, boolean inverted, SupportFeatures.PlayHistory input, double prepareMs) { }

    public static void main(String[] args) {
        try {
            run(args);
            System.exit(0);
        } catch (Throwable failure) {
            failure.printStackTrace();
            System.exit(1);
        }
    }

    private static Snapshot start(long seed, int blue, int yellow) {
        var random = new SplittableRandom(seed);
        double length = Geometry.getFieldLength(), width = Geometry.getFieldWidth();
        double bx = random.nextDouble(-.2, .2) * length, by = random.nextDouble(-.3, .3) * width;
        double angle = random.nextDouble(-Math.PI, Math.PI), speed = random.nextDouble(.5, 2.1);
        var snapshot = Snapshot.builder().autoContinue(true).command(Command.FORCE_START)
                .ball(new SnapObject(Vector3.fromXYZ(bx, by, 0),
                        Vector3.fromXYZ(speed * Math.cos(angle), speed * Math.sin(angle), 0)));
        placeTeam(snapshot, random, ETeamColor.BLUE, blue, length, width, -1);
        placeTeam(snapshot, random, ETeamColor.YELLOW, yellow, length, width, 1);
        return snapshot.build();
    }

    private static void placeTeam(Snapshot.SnapshotBuilder snapshot, SplittableRandom random, ETeamColor team,
                                  int count, double length, double width, int side) {
        double heading = side < 0 ? 0 : Math.PI;
        snapshot.bot(BotID.createBotId(0, team), new SnapObject(
                Vector3.fromXYZ(side * (length / 2 - 325), 0, heading), Vector3.zero()));
        for (int id = 1; id < count; id++) {
            int row = (id - 1) / 5, lane = (id - 1) % 5;
            double x = side * (length * (.10 + row * .12) + random.nextDouble(-180, 180));
            double y = (lane - 2) * width * .15 + random.nextDouble(-150, 150);
            snapshot.bot(BotID.createBotId(id, team), new SnapObject(Vector3.fromXYZ(x, y, heading), Vector3.zero()));
        }
    }

    private static void run(String[] args) throws Exception {
        Path path = Path.of(args[0]);
        long first = Long.parseLong(args[1]);
        int episodes = Integer.parseInt(args[2]), seconds = Integer.parseInt(args[3]);
        int blue = Integer.parseInt(args[4]), yellow = Integer.parseInt(args[5]);
        int fixed = Integer.parseInt(args[6]);
        boolean divisionA = args[7].equals("DIV_A");
        boolean learned = args.length > 9 && args[9].equals("policy");
        int holdTicks = args.length > 10 ? Integer.parseInt(args[10]) : 1;
        double margin = args.length > 11 ? Double.parseDouble(args[11]) : 0;
        double temperature = args.length > 12 ? Double.parseDouble(args[12]) : 0;
        long layoutFirst = args.length > 13 ? Long.parseLong(args[13]) : first;
        boolean replaySlate = args.length > 14 && args[14].equals("replay_slate");
        boolean replayWarmup = replaySlate || args.length > 14 && args[14].equals("replay_warmup");
        int groupSize = replaySlate ? PlaySelector.Play.values().length + 1 : replayWarmup ? 2 : 1;
        if (episodes < 1 || seconds < 1 || seconds > 20 || Math.min(blue, yellow) < 2
                || Math.max(blue, yellow) > (divisionA ? 11 : 6) || fixed < -3 || fixed >= PlaySelector.Play.values().length
                || replayWarmup && (episodes % groupSize != 0 || fixed < 0 || !args[8].isEmpty())
                || replaySlate && fixed != 0)
            throw new IllegalArgumentException("Invalid play-selector rollout schedule");
        var app = new Sumatra();
        app.setHeadless(true);
        app.setModuli("ssl_record");
        app.setAiBlue(true);
        app.setAiYellow(true);
        app.run();
        if (Geometry.getFieldLength() != (divisionA ? 12_000 : 9_000)
                || Geometry.getFieldWidth() != (divisionA ? 9_000 : 6_000))
            throw new IllegalStateException("Sumatra did not load the registered field geometry");
        var model = SumatraModel.getInstance();
        if (model.getModule(AutoRefModule.class).getMode() != EAutoRefMode.ACTIVE)
            throw new IllegalStateException("Normal match segments require the native active referee");
        var agent = model.getModule(Agent.class);
        var simulator = model.getModule(SumatraSimulator.class);
        var skills = (GenericSkillSystem) model.getModule(ASkillSystem.class);
        simulator.pause();
        simulator.setManageBotCount(false);
        model.getModule(AWorldPredictor.class).removeConsumer(skills);
        var stateField = SumatraSimulator.class.getDeclaredField("simState");
        stateField.setAccessible(true);
        var barrier = new SupportResetProbe.Barrier();
        agent.addObserver(barrier);
        var warmup = replayWarmup ? new PlayWarmupReplay(LEAD_IN_TICKS, TICK_NS) : null;
        if (warmup != null) simulator.addSimulatorActionCallback(warmup);
        try (var scorer = args.length > 8 && !args[8].isEmpty() ? new PlayInference(Path.of(args[8]),
                     Path.of("C:/Windows/System32/onnxruntime.dll")) : null;
             var writer = Files.newBufferedWriter(path, StandardOpenOption.CREATE_NEW)) {
            if (scorer != null) scorer.warm();
            for (int episode = 0; episode < episodes; episode++) {
                long identity = first + episode;
                int slot = episode % groupSize;
                boolean branch = slot != 0;
                long layoutSeed = layoutFirst + episode / groupSize;
                var team = (layoutSeed / 6 + layoutSeed % 2) % 2 == 0 ? ETeamColor.BLUE : ETeamColor.YELLOW;
                PlaySelector.configure(ETeamColor.BLUE, null, 0);
                PlaySelector.configure(ETeamColor.YELLOW, null, 0);
                barrier.clear();
                SimulationHelper.loadSimulation(start(layoutSeed, blue, yellow));
                agent.reset();
                barrier.clear();
                simulator.publishFilteredVisionFrame();
                long reset = ((SimState) stateField.get(simulator)).getSimTime();
                var initialState = SupportResetProbe.kinematics((SimState) stateField.get(simulator));
                SupportResetProbe.awaitAiBootstrap(agent, reset);
                if (warmup != null) warmup.start(reset, branch);
                long firstDecision = reset + (LEAD_IN_TICKS + 1L) * TICK_NS;
                var frames = new ArrayList<Map<String, Object>>();
                var ticks = new ArrayList<Map<String, Object>>();
                var offense = new ArrayList<Map<String, Object>>();
                var choices = new ArrayList<Map<String, Object>>();
                var preDecision = new java.util.LinkedHashMap<String, Object>();
                var prepared = new java.util.concurrent.atomic.AtomicReference<Prepared>();
                var rng = new SplittableRandom(identity ^ 0x36b1a5c7L);
                var sticky = new StickyPlay();
                var branchOpen = new java.util.concurrent.atomic.AtomicBoolean(branch);
                int fixedEpisode = episodePlay(fixed, replayWarmup, replaySlate, layoutSeed, slot, identity);
                PlaySelector.configure(team, frame -> {
                    boolean running = frame.getGameState().isRunning();
                    if (!running) sticky.reset();
                    int previous = sticky.active();
                    int remaining = sticky.remaining();
                    int choice = 0;
                    double propensity = 1;
                    if (running && fixedEpisode == -3) {
                        if (remaining > 0) choice = sticky.takeHeld();
                        else {
                            choice = rng.nextInt(PlaySelector.Play.values().length);
                            propensity = 1.0 / PlaySelector.Play.values().length;
                            sticky.start(choice, 3 + rng.nextInt(2));
                        }
                    }
                    if (running && fixedEpisode >= 0 && (!branch || branchOpen.get() && choices.size() < REPLAY_BRANCH_TICKS))
                        choice = fixedEpisode;
                    if (running && fixedEpisode == -1) {
                        int size = PlaySelector.Play.values().length;
                        choice = rng.nextDouble() < EXPLORATION ? rng.nextInt(size) : 0;
                        propensity = EXPLORATION / size + (choice == 0 ? 1 - EXPLORATION : 0);
                    }
                    long now = frame.getWorldFrame().getTimestamp();
                    boolean inverted = frame.getWorldFrame().isInverted();
                    var decision = new java.util.LinkedHashMap<String, Object>();
                    if (learned && running && remaining > 0) choice = sticky.takeHeld();
                    if (scorer != null && running && (!learned || remaining == 0)) {
                        long started = System.nanoTime();
                        var packed = prepared.getAndSet(null);
                        boolean current = packed != null && packed.decision() == now && packed.inverted() == inverted;
                        var prediction = current && packed.input() != null
                                ? scorer.choose(packed.input(), new byte[]{1, 1, 1, 1, 1, 1}, started,
                                        previous, margin, temperature, rng)
                                : new PlayInference.Result(0, (System.nanoTime() - started) / 1e6,
                                        current ? "invalid_features" : "stale_features");
                        if (packed != null) decision.put("prepare_ms", packed.prepareMs());
                        decision.put("latency_ms", prediction.latencyMs());
                        decision.put("fallback", prediction.fallback());
                        decision.put("onnx_play", prediction.play());
                        if (learned) {
                            choice = prediction.play();
                            propensity = prediction.propensity();
                            if (!prediction.fallback().isEmpty()) sticky.reset();
                            else sticky.start(choice, holdTicks == 4 ? 3 + rng.nextInt(2) : holdTicks);
                        }
                    }
                    decision.put("previous_play", previous);
                    decision.put("hold_before", remaining);
                    decision.put("hold_after", sticky.remaining());
                    decision.putAll(Map.of("timestamp_ns", now, "legal_alternatives", running,
                            "play", choice, "propensity", propensity, "inverted", inverted));
                    choices.add(decision);
                    return PlaySelector.Play.values()[choice];
                }, firstDecision);
                for (int tick = 1; tick <= LEAD_IN_TICKS + seconds * 100; tick++) {
                    simulator.step().orElseThrow().get();
                    var state = (SimState) stateField.get(simulator);
                    if (state.getSimTime() != reset + tick * TICK_NS || state.getSimulatedBots().size() != blue + yellow
                            || !barrier.await(state.getSimTime())) throw new IllegalStateException("Simulation cadence or roster changed");
                    if (warmup != null) warmup.afterStep(state, tick);
                    SupportResetProbe.processSkills(skills, barrier);
                    if (!barrier.frame(team).getGameState().isRunning()) {
                        sticky.reset();
                        if (tick > LEAD_IN_TICKS) branchOpen.set(false);
                    }
                    if (tick % 5 == 0) frames.add(SupportResetProbe.kinematics(state));
                    if (warmup != null && tick == LEAD_IN_TICKS) {
                        preDecision.put("blue", PlayWarmupReplay.decisionState(barrier.frame(ETeamColor.BLUE)));
                        preDecision.put("yellow", PlayWarmupReplay.decisionState(barrier.frame(ETeamColor.YELLOW)));
                    }
                    if (scorer != null && tick >= LEAD_IN_TICKS && (tick - LEAD_IN_TICKS) % 50 == 0
                            && tick < LEAD_IN_TICKS + seconds * 100) {
                        long started = System.nanoTime();
                        long decision = state.getSimTime() + TICK_NS;
                        boolean inverted = barrier.frame(team).getWorldFrame().isInverted();
                        var causal = frames.subList(frames.size() - 16, frames.size()).stream()
                                .map(SupportFeatures::fromPhysicsRow).toList();
                        SupportFeatures.PlayHistory input;
                        try {
                            input = SupportFeatures.preparePlay(causal, decision, team.name(), inverted ? -1 : 1,
                                    Geometry.getFieldLength() / 1000, Geometry.getFieldWidth() / 1000);
                        } catch (IllegalArgumentException error) {
                            input = null;
                        }
                        prepared.set(new Prepared(decision, inverted, input, (System.nanoTime() - started) / 1e6));
                    }
                    if (tick > LEAD_IN_TICKS) {
                        var outcome = SupportResetProbe.outcomeTick(state);
                        outcome.put("running", barrier.frame(team).getGameState().isRunning());
                        ticks.add(outcome);
                        SupportResetProbe.captureOffense(barrier.frame(ETeamColor.BLUE), offense);
                        SupportResetProbe.captureOffense(barrier.frame(ETeamColor.YELLOW), offense);
                    }
                }
                if (choices.size() != seconds * 2) throw new IllegalStateException("Missed an exact 2 Hz decision");
                Map<String, Object> record = Map.ofEntries(
                        Map.entry("episode_id", identity), Map.entry("layout_seed", layoutSeed),
                        Map.entry("team", team.name()), Map.entry("duration_s", seconds),
                        Map.entry("field_size_m", List.of(Geometry.getFieldLength() / 1000, Geometry.getFieldWidth() / 1000)),
                        Map.entry("goal_width_m", Geometry.getGoalTheir().getWidth() / 1000),
                        Map.entry("roster", List.of(blue, yellow)), Map.entry("fixed_play", fixedEpisode),
                        Map.entry("initial_state", initialState),
                        Map.entry("frames", frames), Map.entry("decisions", choices),
                        Map.entry("outcome_ticks_100hz", ticks), Map.entry("offense_observations", offense));
                if (warmup != null) {
                    record = new java.util.LinkedHashMap<>(record);
                    record.put("warmup_replayed", branch);
                    record.put("pre_decision", preDecision);
                    if (replaySlate) record.put("branch_slot", slot);
                }
                writer.write(SumatraRecorder.JSON.writeValueAsString(record));
                writer.newLine();
                writer.flush();
                System.out.println("Completed play-selector episode " + identity);
            }
        } finally {
            if (warmup != null) simulator.removeSimulatorActionCallback(warmup);
            PlaySelector.configure(ETeamColor.BLUE, null, 0);
            PlaySelector.configure(ETeamColor.YELLOW, null, 0);
            agent.removeObserver(barrier);
            model.getModule(AWorldPredictor.class).addConsumer(skills);
        }
    }

    private static int episodePlay(int fixed, boolean replayWarmup, boolean replaySlate, long layout, int slot,
                                   long identity) {
        int plays = PlaySelector.Play.values().length;
        if (!replayWarmup) return fixed == -2 ? (int) (identity % plays) : fixed;
        if (slot == 0) return 0;
        if (!replaySlate) return fixed;
        int[] order = java.util.stream.IntStream.range(0, plays).toArray();
        var rng = new SplittableRandom(layout ^ 0x2956db95L);
        for (int i = order.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int saved = order[i];
            order[i] = order[j];
            order[j] = saved;
        }
        return order[slot - 1];
    }
}
