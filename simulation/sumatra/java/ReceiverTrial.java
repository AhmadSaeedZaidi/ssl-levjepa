package ssl.levjepa;

import edu.tigers.sumatra.ai.BaseAiFrame;
import edu.tigers.sumatra.ai.metis.kicking.Pass;
import edu.tigers.sumatra.ai.metis.offense.action.EOffensiveActionType;
import edu.tigers.sumatra.ai.metis.offense.action.RatedOffensiveAction;
import edu.tigers.sumatra.ai.metis.offense.action.moves.EOffensiveActionMove;
import edu.tigers.sumatra.ai.metis.pass.rating.RatedPass;
import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.ids.ETeamColor;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;

/** Small opt-in selector for native and forced-alternate interface trials. */
public final class ReceiverTrial {
    public enum Mode {
        NATIVE, PREFERRED, ALTERNATE, UNIFORM, STATE, RANDOM, PRETRAINED,
        TACTICAL_RAW, TACTICAL_RANDOM, TACTICAL_PRETRAINED;

        public boolean tactical() {
            return this == TACTICAL_RAW || this == TACTICAL_RANDOM || this == TACTICAL_PRETRAINED;
        }
    }

    public record Response(int receiver, String status, long observedUntil, double latencyMs) {}

    public interface Policy {
        Response choose(Mode mode, int seed, long timestamp, BotID shooter, List<Integer> candidates,
                        Map<Integer,List<Double>> targets);
    }

    private static ReceiverTrial active;
    private final Mode mode;
    private final ETeamColor team;
    private final long stableNs;
    private final long latestAssignment;
    private final Policy policy;
    private final int encoderSeed;
    private final long assignmentSeed;
    private final boolean exactPair;
    private final boolean carryPassHistory;
    private final boolean tacticalTelemetry;
    private final boolean anySender;
    private final Map<BotID, Commitment> commitments = new HashMap<>();
    private final List<Map<String, Object>> log = new ArrayList<>();
    private int stableNearFrames;
    private int maxReceivers;
    private BotID sender;
    private BotID receiver;
    private long assignedAt;
    private long kickedAt = Long.MAX_VALUE;
    private boolean finished;
    private boolean passThrough;

    private record Commitment(BotID receiver, long first, long last) {}

    public ReceiverTrial(Mode mode, ETeamColor team, long stableNs, long latestAssignment,
                         Policy policy, int encoderSeed, long assignmentSeed, boolean exactPair,
                         boolean carryPassHistory, boolean tacticalTelemetry, boolean anySender) {
        this.mode = mode;
        this.team = team;
        this.stableNs = stableNs;
        this.latestAssignment = latestAssignment;
        this.policy = policy;
        this.encoderSeed = encoderSeed;
        this.assignmentSeed = assignmentSeed;
        this.exactPair = exactPair;
        this.carryPassHistory = carryPassHistory;
        this.tacticalTelemetry = tacticalTelemetry;
        this.anySender = anySender;
    }

    public static synchronized void activate(ReceiverTrial trial) {
        active = trial;
    }

    public static synchronized RatedOffensiveAction apply(BaseAiFrame frame, BotID bot,
            RatedOffensiveAction nativeAction, Supplier<List<RatedPass>> candidates,
            Consumer<RatedPass> remember, Function<BotID, String> receiverLoss) {
        if (active == null || frame.getTeamColor() != active.team || active.finished) {
            return nativeAction;
        }
        return active.choose(frame, bot, nativeAction, candidates, remember, receiverLoss);
    }

    private RatedOffensiveAction choose(BaseAiFrame frame, BotID bot, RatedOffensiveAction nativeAction,
            Supplier<List<RatedPass>> available, Consumer<RatedPass> remember,
            Function<BotID, String> receiverLoss) {
        long timestamp = frame.getWorldFrame().getTimestamp();
        if (timestamp >= kickedAt || (sender == null && timestamp > latestAssignment)
                || (sender != null && !sender.equals(bot))
                || (stableNs > 0 && !anySender && sender == null && bot.getNumber() != 1)) {
            return nativeAction;
        }
        if (nativeAction == null || nativeAction.getAction().getType() != EOffensiveActionType.PASS
                || (nativeAction.getMove() != EOffensiveActionMove.STANDARD_PASS
                && nativeAction.getMove() != EOffensiveActionMove.FORCED_PASS)) {
            commitments.remove(bot);
            if (sender != null) {
                record("cancelled", timestamp, "native_action_changed");
                finished = true;
            }
            return nativeAction;
        }
        Pass original = nativeAction.getAction().getPass();
        if (original.getReceiver().isUninitializedID() || original.getReceiver().getTeamColor() != team) {
            commitments.remove(bot);
            if (sender != null) {
                record("cancelled",timestamp,"no_native_receiver");
                finished = true;
            }
            return nativeAction;
        }
        if (sender == null && stableNs > 0 && !stable(bot, original.getReceiver(), timestamp)) {
            return nativeAction;
        }
        if (sender == null && (timestamp < 530_000_000L || (stableNs > 0
                && frame.getWorldFrame().getBot(bot).getPos().distanceTo(
                        frame.getWorldFrame().getBall().getPos()) > 470))) {
            return nativeAction;
        }
        Map<BotID, Pass> byReceiver = new LinkedHashMap<>();
        byReceiver.put(original.getReceiver(), original);
        var rated = available.get();
        rated.stream().map(RatedPass::getPass)
                .filter(pass -> pass.getShooter().equals(bot) && pass.getReceiver().getTeamColor() == team
                        && !pass.getReceiver().isUninitializedID() && !pass.getReceiver().equals(bot))
                .sorted(Comparator.comparingInt(pass -> pass.getReceiver().getNumber()))
                .forEach(pass -> byReceiver.putIfAbsent(pass.getReceiver(), pass));
        if (sender == null) {
            stableNearFrames++;
            maxReceivers = Math.max(maxReceivers,byReceiver.size());
            if (byReceiver.size() < 2 || (exactPair && byReceiver.size() != 2)) {
                return nativeAction;
            }
            sender = bot;
            var ids = byReceiver.keySet().stream().map(BotID::getNumber).toList();
            var targets = new LinkedHashMap<Integer,List<Double>>();
            double sign = frame.getWorldFrame().isInverted() ? -1 : 1;
            byReceiver.forEach((id,pass) -> {
                var point = pass.getKick().getTarget();
                targets.put(id.getNumber(),List.of(sign*point.x()/1000,sign*point.y()/1000));
            });
            Response response;
            if (mode == Mode.NATIVE || mode == Mode.PREFERRED) {
                response = new Response(original.getReceiver().getNumber(),mode==Mode.NATIVE ? "native" : "preferred",0,0);
            } else if (mode == Mode.ALTERNATE) {
                var other = byReceiver.keySet().stream()
                        .filter(id -> !id.equals(original.getReceiver())).findFirst().orElseThrow();
                response = new Response(other.getNumber(), "forced_alternate", 0, 0);
            } else if (mode == Mode.UNIFORM) {
                int slot = new SplittableRandom(assignmentSeed).nextInt(ids.size());
                response = new Response(ids.get(slot), "uniform", 0, 0);
            } else {
                response = policy.choose(mode, encoderSeed, timestamp, bot, ids,targets);
            }
            int requested = response.receiver();
            receiver = byReceiver.keySet().stream()
                    .filter(id -> id.getNumber() == requested).findFirst().orElse(original.getReceiver());
            passThrough = mode.tactical() && receiver.equals(original.getReceiver());
            assignedAt = timestamp;
            var record = new LinkedHashMap<String,Object>(Map.of(
                    "event", "assignment", "timestamp_ns", timestamp, "sender", sender.getNumber(),
                    "native_receiver", original.getReceiver().getNumber(), "assigned_receiver", receiver.getNumber(),
                    "candidates", ids, "mode", mode.name(),
                    "team", team.name()));
            record.put("encoder_seed",encoderSeed);
            record.put("pass_targets_field_m",targets);
            var scores = new LinkedHashMap<Integer,Map<String,Double>>();
            byReceiver.forEach((id,pass) -> rated.stream().filter(option -> option.getPass().equals(pass)).findFirst()
                    .ifPresent(option -> {
                        var values = new LinkedHashMap<String,Double>();
                        option.getScores().forEach((kind,value) -> {
                            if (Double.isFinite(value)) values.put(kind.name(),value);
                        });
                        scores.put(id.getNumber(),values);
                    }));
            record.put("candidate_native_scores",scores);
            if (tacticalTelemetry) {
                var world = frame.getWorldFrame();
                var ball = world.getBall();
                record.put("tracked_world", Map.of(
                        "ball_xy_m", List.of(sign * ball.getPos().x() / 1000, sign * ball.getPos().y() / 1000),
                        "ball_vxy_mps", List.of(sign * ball.getVel().x(), sign * ball.getVel().y()),
                        "robots", world.getBots().values().stream().map(tracked -> Map.of(
                                "team", tracked.getBotId().getTeamColor(),
                                "id", tracked.getBotId().getNumber(),
                                "xy_m", List.of(sign * tracked.getPos().x() / 1000, sign * tracked.getPos().y() / 1000),
                                "vxy_mps", List.of(sign * tracked.getVel().x(), sign * tracked.getVel().y())
                        )).toList()));
            }
            if (mode == Mode.UNIFORM) {
                record.put("propensity",1.0/ids.size());
                record.put("assignment_seed",assignmentSeed);
            }
            record.put("score_status",ids.contains(requested) ? response.status() : "native_fallback_"+response.status());
            record.put("observed_until_ns",response.observedUntil());
            record.put("policy_latency_ms",response.latencyMs());
            log.add(record);
        }
        if (mode == Mode.NATIVE || passThrough) {
            return nativeAction;
        }
        Pass chosen = byReceiver.get(receiver);
        String filter = tacticalTelemetry && chosen == null ? receiverLoss.apply(receiver) : null;
        if (chosen == null || timestamp - assignedAt > 1_500_000_000L) {
            if (filter == null) {
                record("cancelled", timestamp, chosen == null ? "receiver_unavailable" : "decision_timeout");
            } else {
                log.add(Map.of("event", "cancelled", "timestamp_ns", timestamp,
                        "reason", "receiver_unavailable", "filter", filter));
            }
            finished = true;
            return nativeAction;
        }
        if (carryPassHistory) {
            var current = rated.stream().filter(option -> option.getPass().equals(chosen)).findFirst();
            if (current.isPresent()) {
                remember.accept(current.get());
            } else {
                // Native continuity can keep an earlier pass even when it has no current rating.
                log.add(Map.of("event", "missing_history_rating", "timestamp_ns", timestamp));
            }
        }
        return chosen == original ? nativeAction :
                RatedOffensiveAction.buildPass(nativeAction.getMove(), nativeAction.getViability(), chosen);
    }

    private boolean stable(BotID bot, BotID target, long timestamp) {
        var prior = commitments.get(bot);
        long first = prior != null && target.equals(prior.receiver()) && timestamp - prior.last() <= 30_000_000L
                ? prior.first() : timestamp;
        commitments.put(bot, new Commitment(target, first, timestamp));
        return timestamp - first >= stableNs;
    }

    public synchronized void record(String event, long at, String reason) {
        log.add(Map.of("event",event,"timestamp_ns",at,"reason",reason));
    }

    public static synchronized void stopOnKick(BotID kickingBot, long timestamp) {
        if (active != null && active.stableNs > 0 && active.sender == null
                && (active.anySender || kickingBot.getNumber() == 1) && kickingBot.getTeamColor() == active.team) {
            active.kickedAt = timestamp;
            return;
        }
        if (active != null && kickingBot.equals(active.sender) && timestamp >= active.assignedAt
                && active.kickedAt == Long.MAX_VALUE && !active.finished) {
            active.record("sender_kick", timestamp, "native_sim_kick");
            // The AI worker can still be finishing a world frame from before this physics tick.
            active.kickedAt = timestamp;
        }
    }

    public synchronized List<Map<String, Object>> trace() {
        return List.copyOf(log);
    }

    public Map<String,Integer> eligibility() {
        return Map.of("stable_near_frames",stableNearFrames,"max_receivers",maxReceivers);
    }

    public static synchronized boolean completeAt(long timestamp) {
        return active != null && (active.sender==null
                ? timestamp>=active.kickedAt || timestamp>=active.latestAssignment
                : timestamp>=active.assignedAt+2_000_000_000L);
    }
}
