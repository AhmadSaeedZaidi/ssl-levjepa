import com.fasterxml.jackson.databind.ObjectMapper;
import edu.tigers.sumatra.cam.proto.SslVisionWrapper.SSL_WrapperPacket;
import edu.tigers.sumatra.referee.proto.SslGcRefereeMessage.Referee;
import edu.tigers.sumatra.wp.proto.SslVisionWrapperTracked.TrackerWrapperPacket;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Map;
import java.util.TreeMap;
import java.util.zip.GZIPInputStream;

/** Measure observation coverage in existing public SSL logs. */
public class TrackerCoverage {
    /** Preserve tracker time and frame ID. Downstream cadence selection can never invent observations. */
    private static void extract(Path source, String tracker, Path output) throws Exception {
        var mapper = new ObjectMapper();
        try (var input = new DataInputStream(new BufferedInputStream(
                new GZIPInputStream(Files.newInputStream(source), 1024 * 1024), 1024 * 1024));
             var writer = Files.newBufferedWriter(output, StandardOpenOption.CREATE_NEW)) {
            if (!new String(input.readNBytes(12), java.nio.charset.StandardCharsets.US_ASCII).equals("SSL_LOG_FILE")
                    || input.readInt() != 1) throw new IllegalArgumentException("Expected SSL log version 1");
            Referee referee = null;
            long openPlaySegment = 0;
            long rows = 0;
            int fieldLengthMm = 0, fieldWidthMm = 0;
            int leadingByte;
            while ((leadingByte = input.read()) >= 0) {
                long packetTimestampNs = leadingByte;
                for (int i = 0; i < 7; i++) packetTimestampNs = (packetTimestampNs << 8) | input.readUnsignedByte();
                int type = input.readInt(), size = input.readInt();
                if (size < 0 || size > 64 * 1024 * 1024) throw new IllegalArgumentException("Invalid packet size");
                if (type != 3 && type != 4 && type != 5) {
                    input.skipNBytes(size);
                    continue;
                }
                byte[] payload = input.readNBytes(size);
                if (payload.length != size) throw new EOFException("Truncated packet");
                if (type == 4) {
                    var vision = SSL_WrapperPacket.parseFrom(payload);
                    if (vision.hasGeometry()) {
                        var field = vision.getGeometry().getField();
                        if (fieldLengthMm != field.getFieldLength() || fieldWidthMm != field.getFieldWidth()) openPlaySegment++;
                        fieldLengthMm = field.getFieldLength();
                        fieldWidthMm = field.getFieldWidth();
                    }
                    continue;
                }
                if (type == 3) {
                    var next = Referee.parseFrom(payload);
                    if (referee == null || next.getCommandCounter() != referee.getCommandCounter()
                            || next.getBlueTeamOnPositiveHalf() != referee.getBlueTeamOnPositiveHalf()) openPlaySegment++;
                    referee = next;
                    continue;
                }
                if (fieldLengthMm <= 0 || fieldWidthMm <= 0 || referee == null || !referee.hasBlueTeamOnPositiveHalf()
                        || (referee.getCommand() != Referee.Command.NORMAL_START
                        && referee.getCommand() != Referee.Command.FORCE_START)) continue;
                var wrapper = TrackerWrapperPacket.parseFrom(payload);
                if (!tracker.equals(wrapper.getUuid()) || !wrapper.hasTrackedFrame()) continue;
                var frame = wrapper.getTrackedFrame();
                if (frame.getBallsCount() != 1 || !frame.getBalls(0).hasVel()) continue;
                var robots = new ArrayList<Map<String, Object>>();
                boolean complete = true;
                for (var robot : frame.getRobotsList()) {
                    var team = robot.getRobotId().getTeam().name();
                    if (!robot.hasVel() || !robot.hasVelAngular() || !(team.equals("BLUE") || team.equals("YELLOW"))) {
                        complete = false;
                        break;
                    }
                    robots.add(Map.of("team", team, "id", robot.getRobotId().getId(),
                            "pose_m_rad", new float[] {robot.getPos().getX(), robot.getPos().getY(), robot.getOrientation()},
                            "velocity_mps_radps", new float[] {robot.getVel().getX(), robot.getVel().getY(), robot.getVelAngular()}));
                }
                if (!complete || robots.isEmpty() || robots.size() > 22) continue;
                var ball = frame.getBalls(0);
                writer.write(mapper.writeValueAsString(Map.of("tracker_uuid", tracker,
                        "tracked_frame", Integer.toUnsignedLong(frame.getFrameNumber()),
                        "timestamp_ns", Math.round(frame.getTimestamp() * 1e9),
                        "packet_timestamp_ns", packetTimestampNs,
                        "segment", openPlaySegment, "blue_positive_half", referee.getBlueTeamOnPositiveHalf(),
                        "field_size_m", new double[] {fieldLengthMm / 1000., fieldWidthMm / 1000.},
                        "ball", new float[] {ball.getPos().getX(), ball.getPos().getY(), ball.getPos().getZ(),
                                ball.getVel().getX(), ball.getVel().getY(), ball.getVel().getZ()}, "robots", robots)));
                writer.newLine();
                rows++;
            }
            System.out.println("Extracted " + rows + " original open-play tracker frames");
            if (rows == 0) throw new IllegalStateException("No usable tracked frames");
        }
    }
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
        if (args.length == 4 && args[0].equals("extract")) {
            extract(Path.of(args[1]), args[2], Path.of(args[3]));
            return;
        }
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
