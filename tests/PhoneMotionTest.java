package com.cocvision.demo;

import java.util.List;

/** Run against the release Kotlin classes. No device or accessibility access needed. */
public class PhoneMotionTest {
    private static int checks;
    private static void test(boolean ok) {
        if (!ok) throw new AssertionError("check " + (checks + 1));
        checks++;
    }

    public static void main(String[] args) {
        for (int[] dim : new int[][]{{2340,1080}, {2400,1080}, {2800,1260}, {3168,1440}, {1640,720}}) {
            int w = dim[0], h = dim[1];
            var phone = new PhoneMotion(w, h);
            var zones = List.of(
                new PhoneMotion.Area(0, h/2 - 50, 75, h/2 + 50),
                new PhoneMotion.Area(0, h - 32, w, h));
            var stroke = List.of(0f, 80f, 191f, h - 100f, 191f, h - 300f, 911.5f, 570f);
            test(phone.path(stroke, 2, false) != null);
            test(phone.frame(w, h, 1, zones, new kotlin.Pair<>(w, h)) == null);
            test(phone.path(stroke, 2, false) == null);
            test(phone.frame(h, w, 0, zones, null) != null);
            test(phone.frame(w, h, 3, zones, null) != null);
            test(phone.frame(w - 100, h, 1, zones, null) != null);
            test(phone.frame(w, h, 1, zones, new kotlin.Pair<>(w - 80, h)) != null);
            test(phone.frame(w, h, 1, zones, null) == null);
            test(phone.path(List.of(12f, h/2f), 0, false) != null);
            test(phone.path(List.of(300f, h - 31f), 0, false) != null);
            test(phone.path(List.of(110f, 200f, 50f, h/2f, 942f, 355f), 0, false) != null);
            test(phone.path(List.of(75f, h/2f), 0, false) == null);
            test(phone.blockedAreas().startsWith("0 " + (h/2 - 50) + " 75 "));
            test(phone.path(List.of(60f, h/2f - 180, 60f, h/2f + 180), 0, false) != null);
            test(phone.path(List.of(10f, h/2f - 100, 112f, h/2f + 100), 0, false) != null);
            test(phone.path(List.of(10f, h/2f - 200, 190f, h/2f + 100), 0, false) == null);
            test(phone.path(List.of(75f, h/2f - 100, 75f, h/2f + 100), 0, false) == null);
            test(phone.frame(w, h, 1, List.of(new PhoneMotion.Area(0, 0, 0, h)), null) == null);
            test(phone.blockedAreas().isEmpty());
            test(phone.frame(w, h, 1, zones, null) == null);
            test(phone.path(List.of((float)w, 10f), 0, false) != null);
            test(phone.path(List.of(500f, -0.1f), 0, false) != null);
            test(phone.path(List.of(Float.NaN, 24f), 0, false) != null);
            test(phone.path(List.of(55f, Float.POSITIVE_INFINITY), 0, false) != null);
            test(phone.path(List.of(55f), 0, false) != null);
            test(phone.path(List.of(0f, 30f, 70f, 3f, 130f, 680f, 130f, 512f, 801f, 401f), 4, false) == null);
            phone.accepted(stroke, true);
            var next = List.of(911.5f, 570f, 1000f, 560f);
            test(phone.path(next, 0, true) == null);
            test(phone.path(List.of(911.6f,570f), 0, true) != null);
            phone.accepted(next, false);
            test(phone.path(next, 0, true) != null);
        }
        System.out.println("PhoneMotion PASS " + checks + " checks");
    }
}
