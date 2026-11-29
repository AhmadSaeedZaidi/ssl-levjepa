import com.fasterxml.jackson.databind.ObjectMapper;
import edu.tigers.sumatra.referee.proto.SslGcRefereeMessage.Referee;
import edu.tigers.sumatra.wp.proto.SslVisionWrapperTracked.TrackerWrapperPacket;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Map;
import java.util.TreeMap;
import java.util.zip.GZIPInputStream;

/** Measure observation coverage in existing public SSL logs. */
public class TrackerCoverage {
    public static final class Coverage {
        public long trackedFrames;
        public long openPlayFrames;
        public long singleBallWithVelocity;
        public long completeRobotVelocities;
        public long sixPerSideOrFewer;
        public double contiguousTrackedSeconds;
        public double contiguousOpenPlaySixPerSideSeconds;
        public int maxBlue;
        public int maxYellow;
        double lastTime = Double.NaN;
        boolean lastEligible = false;
    }

    private static Map<String, Object> measure(Path path) throws Exception {
        var trackers = new TreeMap<String, Coverage>();
        boolean openPlay = false;
        try (var input = new DataInputStream(new BufferedInputStream(
                new GZIPInputStream(Files.newInputStream(path), 1024 * 1024), 1024 * 1024))) {
            if (!new String(input.readNBytes(12), java.nio.charset.StandardCharsets.US_ASCII).equals("SSL_LOG_FILE")
                    || input.readInt() != 1) {
                throw new IllegalArgumentException("Expected SSL log version 1: " + path);
            }
            while (input.read() >= 0) {
                input.skipNBytes(7);
                int type = input.readInt();
                int size = input.readInt();
                if (size < 0 || size > 64 * 1024 * 1024) throw new IllegalArgumentException("Invalid packet size");
                if (type != 3 && type != 5) {
                    input.skipNBytes(size);
                    continue;
                }
                byte[] payload = input.readNBytes(size);
                if (payload.length != size) throw new EOFException("Truncated packet");
                if (type == 3) {
                    var command = Referee.parseFrom(payload).getCommand();
                    openPlay = command == Referee.Command.NORMAL_START || command == Referee.Command.FORCE_START;
                    continue;
                }
                var wrapper = TrackerWrapperPacket.parseFrom(payload);
                if (!wrapper.hasTrackedFrame()) continue;
                var frame = wrapper.getTrackedFrame();
                var coverage = trackers.computeIfAbsent(wrapper.getUuid(), key -> new Coverage());
                int blue = 0;
                int yellow = 0;
                boolean robotVelocities = !frame.getRobotsList().isEmpty();
                for (var robot : frame.getRobotsList()) {
                    switch (robot.getRobotId().getTeam().name()) {
                        case "BLUE" -> blue++;
                        case "YELLOW" -> yellow++;
                    }
                    robotVelocities &= robot.hasVel();
                }
                boolean smallRoster = blue > 0 && yellow > 0 && blue <= 6 && yellow <= 6;
                boolean ballVelocity = frame.getBallsCount() == 1 && frame.getBalls(0).hasVel();
                coverage.trackedFrames++;
                coverage.openPlayFrames += openPlay ? 1 : 0;
                coverage.singleBallWithVelocity += ballVelocity ? 1 : 0;
                coverage.completeRobotVelocities += robotVelocities ? 1 : 0;
                coverage.sixPerSideOrFewer += smallRoster ? 1 : 0;
                coverage.maxBlue = Math.max(coverage.maxBlue, blue);
                coverage.maxYellow = Math.max(coverage.maxYellow, yellow);
                boolean eligible = openPlay && smallRoster && ballVelocity && robotVelocities;
                double delta = frame.getTimestamp() - coverage.lastTime;
                if (delta > 0 && delta <= .10) {
                    coverage.contiguousTrackedSeconds += delta;
                    if (eligible && coverage.lastEligible) coverage.contiguousOpenPlaySixPerSideSeconds += delta;
                }
                coverage.lastTime = frame.getTimestamp();
                coverage.lastEligible = eligible;
            }
        }
        return Map.of("file", path.getFileName().toString(), "bytes", Files.size(path), "trackers", trackers);
    }

    public static void main(String[] args) throws Exception {
        var matches = new ArrayList<Map<String, Object>>();
        try (var files = Files.list(Path.of(args[0]))) {
            for (Path file : files.filter(path -> path.getFileName().toString().endsWith(".log.gz")).sorted().toList()) {
                matches.add(measure(file));
            }
        }
        var mapper = new ObjectMapper().writerWithDefaultPrettyPrinter();
        mapper.writeValue(Path.of(args[1]).toFile(), matches);
    }
}
