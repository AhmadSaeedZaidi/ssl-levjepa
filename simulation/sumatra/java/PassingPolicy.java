import edu.tigers.sumatra.ids.BotID;
import ssl.levjepa.ReceiverTrial;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.SynchronousQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/** Sends the completed pre-decision ticks to a local frozen-head scorer. */
final class PassingPolicy implements ReceiverTrial.Policy {
    private static final long DEADLINE_NS = 5_000_000L;
    private static final ThreadPoolExecutor LOCAL_SCORER = new ThreadPoolExecutor(
            1, 1, 0, TimeUnit.MILLISECONDS, new SynchronousQueue<>(), task -> {
                var worker = new Thread(task, "tactical-scorer");
                worker.setDaemon(true);
                return worker;
            });
    private final int port;
    private final int layout;
    private final boolean tactical;
    private final int historyFrames;
    private final ArrayDeque<Map<String,Object>> history = new ArrayDeque<>();

    PassingPolicy(int port, int layout, boolean tactical, int historyFrames) {
        if (historyFrames < 1 || historyFrames > 16) throw new IllegalArgumentException("Invalid history length");
        this.port = port;
        this.layout = layout;
        this.tactical = tactical;
        this.historyFrames = historyFrames;
        if (tactical) LOCAL_SCORER.prestartCoreThread();
    }

    synchronized void observe(Map<String,Object> row) {
        history.addLast(tactical ? stateFields(row) : row);
        if (history.size() > 20) history.removeFirst();
    }

    @SuppressWarnings("unchecked")
    private static Map<String,Object> stateFields(Map<String,Object> row) {
        var robots = (List<Map<String,Object>>) row.get("robots");
        return Map.of("timestamp_ns", row.get("timestamp_ns"), "ball", row.get("ball"),
                "field_size_m", row.get("field_size_m"), "robots", robots.stream()
                        .map(bot -> Map.of("team", bot.get("team"), "id", bot.get("id"),
                                "pose_m_rad", bot.get("pose_m_rad"),
                                "velocity_mps_radps", bot.get("velocity_mps_radps"),
                                "ball_contact", bot.get("ball_contact"))).toList());
    }

    @Override
    public synchronized ReceiverTrial.Response choose(ReceiverTrial.Mode mode, int seed, long timestamp,
                                                       BotID shooter, List<Integer> candidates,
                                                       Map<Integer,List<Double>> targets) {
        long started = System.nanoTime();
        var past = history.stream()
                .filter(row -> ((Number)row.get("timestamp_ns")).longValue() <= timestamp-10_000_000L)
                .toList();
        if (past.size() < historyFrames) return new ReceiverTrial.Response(-1, "short_history", 0, 0);
        long last = ((Number)past.getLast().get("timestamp_ns")).longValue();
        var request = Map.of("mode",mode.name(),"seed",seed,"timestamp_ns",timestamp,"layout",layout,
                "sender",shooter.getNumber(),"team",shooter.getTeamColor().name(),"candidates",candidates,
                "pass_targets_field_m",targets,
                "history",past.subList(past.size()-historyFrames,past.size()));
        if (!mode.tactical()) return call(request, last, started, 1000, 4000);
        try {
            var future = LOCAL_SCORER.submit(() -> call(request, last, started, 5, 5));
            try {
                var answer = future.get(Math.max(0, DEADLINE_NS - (System.nanoTime() - started)), TimeUnit.NANOSECONDS);
                if (System.nanoTime() - started < DEADLINE_NS) return answer;
            } catch (TimeoutException ignored) {
                // The caller never waits for late policy work.
            } finally {
                future.cancel(true);
            }
            return fallback("deadline", last, started);
        } catch (RejectedExecutionException error) {
            return fallback("bridge_busy", last, started);
        } catch (ExecutionException error) {
            return fallback("bridge_error", last, started);
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            return fallback("interrupted", last, started);
        }
    }

    private static ReceiverTrial.Response fallback(String status, long last, long started) {
        return new ReceiverTrial.Response(-1, status, last, (System.nanoTime() - started) / 1e6);
    }

    private ReceiverTrial.Response call(Map<String,Object> request, long last, long started, int connectMs, int readMs) {
        try (Socket client = new Socket()) {
            client.connect(new InetSocketAddress("127.0.0.1",port),connectMs);
            client.setSoTimeout(readMs);
            var out = new BufferedWriter(new OutputStreamWriter(client.getOutputStream(),StandardCharsets.UTF_8));
            out.write(SumatraRecorder.JSON.writeValueAsString(request));
            out.newLine();
            out.flush();
            var in = new BufferedReader(new InputStreamReader(client.getInputStream(),StandardCharsets.UTF_8));
            var response = SumatraRecorder.JSON.readTree(in.readLine());
            int choice = response.path("receiver").asInt(-1);
            String status = response.path("status").asText("invalid_response");
            return new ReceiverTrial.Response(choice,status,last,(System.nanoTime()-started)/1e6);
        } catch (java.io.IOException | RuntimeException error) {
            return fallback(error.getClass().getSimpleName(),last,started);
        }
    }
}
