import edu.tigers.sumatra.ids.BotID;
import edu.tigers.sumatra.ids.ETeamColor;
import edu.tigers.sumatra.math.vector.Vector3;
import edu.tigers.sumatra.referee.proto.SslGcRefereeMessage;
import edu.tigers.sumatra.snapshot.SnapObject;
import edu.tigers.sumatra.snapshot.Snapshot;
import java.util.SplittableRandom;

/** Balanced two-lane positions for controlled passing, with native AI and physics. */
final class ControlledPass {
    static Snapshot snapshot(long seed, int block, ETeamColor team, int defenders) {
        var random = new SplittableRandom(seed);
        double bx = random.nextDouble(220,730);
        double by = random.nextDouble(-410,410);
        double sign = team == ETeamColor.BLUE ? 1 : -1;
        double upper = random.nextDouble(680,1120);
        double lower = random.nextDouble(680,1120);
        int lane = (block / 2) % 3;
        var builder = Snapshot.builder().autoContinue(false)
                .command(SslGcRefereeMessage.Referee.Command.FORCE_START)
                .ball(new SnapObject(Vector3.fromXYZ(sign*bx,sign*by,0),Vector3.zero()));
        double[][] attack = {{-4050,0},{bx-random.nextDouble(640,815),by}, {bx+random.nextDouble(950,1600),by+upper},
                {bx+random.nextDouble(950,1600),by-lower}, {bx+600,by+1800}, {-2000,-1550}};
        double[][] defend = {{4110,0},{bx+random.nextDouble(1940,2310),by+(lane==0 ? upper*.56 : lane==1 ? -lower*.56 : 0)},
                {bx+random.nextDouble(1950,2310),by+(lane==0 ? -lower-620 : lane==1 ? upper+620 : upper*.5)},
                {bx+2970,by+(lane==2 ? -lower*.60 : -300)}};
        for (int i=0; i<attack.length; i++) {
            double[] a = attack[i];
            place(builder,team,i,a[0],a[1],sign);
        }
        for (int i=0; i<defenders; i++) {
            double[] d = defend[i];
            place(builder,team.opposite(),i,d[0],d[1],sign);
        }
        return builder.build();
    }

    private static void place(Snapshot.SnapshotBuilder builder, ETeamColor team, int id,
                              double x, double y, double sign) {
        double heading = team == ETeamColor.BLUE ? 0 : Math.PI;
        builder.bot(BotID.createBotId(id,team),
                new SnapObject(Vector3.fromXYZ(sign*x,sign*y,heading),Vector3.zero()));
    }
}
