import edu.tigers.sumatra.Sumatra;
import edu.tigers.sumatra.ai.AIInfoFrame;
import edu.tigers.sumatra.ai.Agent;
import edu.tigers.sumatra.ai.IAIObserver;
import edu.tigers.sumatra.ai.metis.kicking.Pass;
import edu.tigers.sumatra.ai.pandora.roles.offense.PassReceiverRole;
import edu.tigers.sumatra.ai.pandora.roles.offense.attacker.AttackerRole;
import edu.tigers.sumatra.ids.ETeamColor;
import edu.tigers.sumatra.model.SumatraModel;
import edu.tigers.sumatra.sim.SimState;
import edu.tigers.sumatra.sim.SimulationHelper;
import edu.tigers.sumatra.sim.SumatraSimulator;
import ssl.levjepa.ReceiverTrial;
import java.io.BufferedWriter;
import java.io.OutputStreamWriter;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.zip.GZIPOutputStream;
import com.fasterxml.jackson.databind.JsonNode;

/** Runs a small real simulator intervention without changing the archival recorder schema. */
public final class CoordinationSmoke {
    private record Start(int episode, ReceiverTrial.Mode mode, int encoderSeed, int defenders,
                         long assignmentSeed, boolean shortTrace, boolean exactPair,
                         boolean carryPassHistory, boolean tacticalTelemetry, String scenarioFamily, int historyFrames) {}
    private static class Observations implements IAIObserver {
        private List<Map<String, Object>> records = null;
        private final Map<ETeamColor, Long> lastFrame = new EnumMap<>(ETeamColor.class);
        private boolean tacticalTelemetry;

        synchronized void start(boolean tacticalTelemetry) {
            records = new ArrayList<>();
            lastFrame.clear();
            this.tacticalTelemetry = tacticalTelemetry;
        }

        synchronized boolean awaitFrame(long timestamp, long timeoutMs) throws InterruptedException {
            long deadline = System.nanoTime() + timeoutMs*1_000_000L;
            while (lastFrame.getOrDefault(ETeamColor.BLUE,0L) < timestamp
                    || lastFrame.getOrDefault(ETeamColor.YELLOW,0L) < timestamp) {
                long remaining = (deadline-System.nanoTime())/1_000_000L;
                if (remaining <= 0) return false;
                wait(remaining);
            }
            return true;
        }

        synchronized List<Map<String, Object>> finish() {
            var result = List.copyOf(records);
            records = null;
            return result;
        }

        @Override
        public synchronized void onNewAIInfoFrame(AIInfoFrame frame) {
            if (records == null) return;
            var roles = frame.getPlayStrategy().getActiveRoles();
            var wf = frame.getWorldFrame();
            for (var entry : frame.getTacticalField().getOffensiveActions().entrySet()) {
                var action = entry.getValue().getAction();
                var sender = entry.getKey();
                Map<String, Object> data = new LinkedHashMap<>();
                data.put("timestamp_ns", wf.getTimestamp());
                data.put("world_frame", frame.getSimpleWorldFrame().getFrameNumber());
                data.put("team", frame.getTeamColor().name());
                data.put("shooter", sender.getNumber());
                data.put("action", action.getType());
                data.put("move", entry.getValue().getMove());
                Pass pass = action.getPass();
                if (tacticalTelemetry) {
                    data.put("sender_has_action", roles.get(sender) instanceof AttackerRole attack
                            && attack.getAction() == action);
                    if (pass != null) {
                        var history = frame.getTacticalField().getSelectedPasses().values().stream()
                                .map(rated -> rated.getPass())
                                .filter(previous -> previous.getShooter().equals(sender))
                                .toList();
                        data.put("history_has_pass", history.contains(pass));
                        data.put("history_receivers", history.stream()
                                .map(previous -> previous.getReceiver().getNumber()).toList());
                    }
                }
                if (pass != null) {
                    var receiver = pass.getReceiver();
                    var target = pass.getKick().getTarget();
                    double sign = wf.isInverted() ? -1 : 1;
                    data.put("intended_receiver", receiver.getNumber());
                    data.put("target_team_mm", new double[] {target.x(),target.y()});
                    data.put("target_field_m", new double[] {target.x()*sign/1000,target.y()*sign/1000});
                    data.put("team_frame_inverted", wf.isInverted());
                    data.put("sender_has_pass", roles.get(sender) instanceof AttackerRole attack
                            && attack.getAction() != null && attack.getAction().getPass() == pass);
                    data.put("receiver_has_pass", roles.get(receiver) instanceof PassReceiverRole receive
                            && receive.getIncomingPass() == pass);
                    data.put("terminal_source", "AI");
                }
                records.add(data);
            }
            lastFrame.merge(frame.getTeamColor(),wf.getTimestamp(),Math::max);
            notifyAll();
        }
    }

    private static void line(BufferedWriter stream, Map<String, Object> row) throws Exception {
        stream.write(SumatraRecorder.JSON.writeValueAsString(row));
        stream.newLine();
    }

    private static Map<String,Object> initialKinematics(SimState state) {
        var ball = state.getSimulatedBall().getState();
        var robots = new ArrayList<Map<String,Object>>();
        for (var robot : state.getSimulatedBots().values()) {
            var bot = robot.getState();
            var pose = bot.getPose();
            robots.add(Map.of("team",robot.getBotId().getTeamColor(),"id",robot.getBotId().getNumber(),
                    "pose_m_rad",new double[] {pose.getPos().x()/1000,pose.getPos().y()/1000,pose.getOrientation()},
                    "velocity_mps_radps",new double[] {bot.getVel().x()/1000,bot.getVel().y()/1000,bot.getVel().z()}));
        }
        return Map.of("timestamp_ns",state.getSimTime(),"robots",robots,
                "ball",Map.of("position_m",SumatraRecorder.xyz(ball.getPos(),.001),
                              "velocity_mps",SumatraRecorder.xyz(ball.getVel(),.001)));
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
        Path out = Path.of(args[0]);
        boolean schedule = args[1].equals("SCHEDULE");
        int ticks = Integer.parseInt(args[4]);
        int port = schedule ? Integer.parseInt(args[3]) : 0;
        boolean controlled = schedule || (args.length > 5 && args[5].equals("controlled"));
        List<Start> starts = new ArrayList<>();
        if (schedule) {
            for (JsonNode entry : SumatraRecorder.JSON.readTree(Path.of(args[2]).toFile())) {
                starts.add(new Start(entry.get("block").asInt(),ReceiverTrial.Mode.valueOf(entry.get("arm").asText()),
                        entry.get("encoder_seed").asInt(),entry.path("defenders").asInt(4),
                        entry.path("assignment_seed").asLong(0),entry.path("short_trace").asBoolean(false),
                        entry.path("exact_pair").asBoolean(false),entry.path("carry_pass_history").asBoolean(false),
                        entry.path("tactical_telemetry").asBoolean(false),entry.path("scenario_family").asText("legacy"),
                        entry.path("history_frames").asInt(16)));
            }
        } else {
            ReceiverTrial.Mode mode = ReceiverTrial.Mode.valueOf(args[1]);
            int start = Integer.parseInt(args[2]);
            for (int episode = start; episode < start+Integer.parseInt(args[3]); episode++) {
                starts.add(new Start(episode,mode,42,4,0,false,false,false,false,"legacy",16));
            }
        }

        var app = new Sumatra();
        app.setHeadless(true);
        app.setModuli("ssl_record");
        app.setAiBlue(true);
        app.setAiYellow(true);
        app.run();
        var model = SumatraModel.getInstance();
        var sim = model.getModule(SumatraSimulator.class);
        var agent = model.getModule(Agent.class);
        sim.pause();
        sim.setManageBotCount(false);
        Field field = SumatraSimulator.class.getDeclaredField("simState");
        field.setAccessible(true);
        var observer = new Observations();
        agent.addObserver(observer);
        try (var output = new BufferedWriter(new OutputStreamWriter(new GZIPOutputStream(
                Files.newOutputStream(out, StandardOpenOption.CREATE_NEW)), StandardCharsets.UTF_8))) {
            for (Start start : starts) {
                int episode = start.episode();
                var mode = start.mode();
                long seed = new SplittableRandom(2026111801L+episode).nextLong();
                ETeamColor team = episode % 2 == 0 ? ETeamColor.BLUE : ETeamColor.YELLOW;
                boolean tacticalStart = !start.scenarioFamily().equals("legacy");
                ReceiverTrial.activate(null);
                var snapshot = tacticalStart ? TacticalStarts.snapshot(seed,start.scenarioFamily(),team,start.defenders())
                        : controlled ? ControlledPass.snapshot(seed,episode,team,start.defenders())
                                     : SumatraRecorder.expandedInitial(seed, episode);
                SimulationHelper.loadSimulation(snapshot);
                var initial = initialKinematics((SimState) field.get(sim));
                var policy = new PassingPolicy(port, episode, mode.tactical(), start.historyFrames());
                var trial = new ReceiverTrial(mode, team, controlled ? 50_000_000L : 0L,
                        controlled ? (ticks-200)*10_000_000L : Long.MAX_VALUE,policy,start.encoderSeed(),
                        start.assignmentSeed(),start.exactPair(),start.carryPassHistory(),start.tacticalTelemetry(),
                        tacticalStart);
                observer.start(start.tacticalTelemetry());
                ReceiverTrial.activate(trial);
                long previousKick = Long.MIN_VALUE;
                Object lastCollision = null;
                int missedFrames = 0;
                int sample = 0;
                for (int i = 0; i < ticks; i++) {
                    sim.step().orElseThrow().get();
                    var state = (SimState) field.get(sim);
                    var kick = state.getLastKickEvent();
                    var row = SumatraRecorder.record(state,episode,mode.name(),seed,-1,episode);
                    row.put("type","physics");
                    var collision = state.getSimulatedBall().getLastCollision().orElse(null);
                    if (collision != null && collision != lastCollision) {
                        var object = collision.getObject();
                        var bot = object.getBotID();
                        if (!bot.isUninitializedID()) {
                            row.put("latest_collision_bot",bot.getNumber());
                            row.put("latest_collision_team",bot.getTeamColor());
                        }
                    }
                    lastCollision = collision;
                    if (kick != null) {
                        row.put("kicking_team",kick.getKickingBot().getTeamColor());
                        row.put("kicking_bot",kick.getKickingBot().getNumber());
                        if (kick.getTimestamp() != previousKick && kick.getTimestamp() == state.getSimTime()) {
                            ReceiverTrial.stopOnKick(kick.getKickingBot(),kick.getTimestamp());
                        }
                        previousKick = kick.getTimestamp();
                    }
                    if (mode.tactical() ? i % 5 == 0 : i == Math.round(sample*100.0/30)) {
                        policy.observe(row);
                        sample++;
                    }
                    line(output,row);
                    if (controlled && i>=10 && !observer.awaitFrame(state.getSimTime(),6000)) {
                        missedFrames++;
                    }
                    if (start.shortTrace() && ReceiverTrial.completeAt(state.getSimTime())) {
                        break;
                    }
                }
                ReceiverTrial.activate(null);
                var trace = new LinkedHashMap<String,Object>(Map.of("type","episode_trace","episode_id",episode,"team",team,
                        "mode",mode,"seed",seed,"observer",observer.finish(),"trial",trial.trace(),
                        "controlled",controlled,"missed_ai_ticks",missedFrames,"encoder_seed",start.encoderSeed()));
                trace.put("eligibility",trial.eligibility());
                trace.put("defenders",start.defenders());
                trace.put("assignment_seed",start.assignmentSeed());
                trace.put("initial_kinematics",initial);
                if (tacticalStart) {
                    trace.put("scenario_family",start.scenarioFamily());
                }
                if (start.tacticalTelemetry()) {
                    trace.put("carry_pass_history",start.carryPassHistory());
                }
                line(output,trace);
                output.flush();
                System.out.println("Finished " + mode + " episode " + episode);
            }
        } finally {
            ReceiverTrial.activate(null);
            agent.removeObserver(observer);
        }
    }
}
