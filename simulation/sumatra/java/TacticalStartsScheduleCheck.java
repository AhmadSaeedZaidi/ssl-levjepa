import java.util.Arrays;

/** Regression check for legacy schedules and the preregistered v5 family mixture. */
public final class TacticalStartsScheduleCheck {
    public static void main(String[] args) {
        String[] families = {"open_midfield_transition", "wing_overload", "central_press", "set_piece_direct"};
        for (int version = 1; version <= 4; version++) {
            for (int layout = 0; layout < 200; layout++) {
                if (!TacticalStarts.supportFamily(layout, version).equals(families[layout % 4]))
                    throw new AssertionError("Legacy scenario schedule changed");
            }
        }
        for (int base : new int[]{0, 1100, 100000, 110000, 112000, 120000}) {
            int[] counts = new int[4];
            for (int layout = base; layout < base + 100; layout++) {
                int index = Arrays.asList(families).indexOf(TacticalStarts.supportFamily(layout, 5));
                counts[index]++;
            }
            if (!Arrays.equals(counts, new int[]{38, 20, 25, 17}))
                throw new AssertionError("V5 schedule differs from preregistration");
        }
        try { TacticalStarts.supportFamily(-1, 5); throw new AssertionError("Negative layout accepted"); }
        catch (IllegalArgumentException expected) { }
        System.out.println("Legacy schedules preserved; v5 mixture 38/20/25/17 verified across development and all split ranges.");
    }
}
