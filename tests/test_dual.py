"""No live UI. Exercise the cropped map, phone gestures and unchanged tablet dispatch."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "autoplace"))
import droid
import dual
import pad
import quick
import screen
from split import A, LOW, TOP
import view


class Bridge:
    zones = "0 520 168 720;2714 250 2800 546;0 1222 2800 1260"
    reason = ""
    status = 1

    def size(self): return "2800 1260"
    def blockedAreas(self): return self.zones
    def stopped(self): return bool(self.reason)
    def touched(self): return False
    def why(self): return self.reason
    def say(self, msg): self.message = msg
    def play(self, text): self.last = text; return self.status


def active():
    b = screen.fit(Bridge())
    b.mode = "closed"
    b.l, b.r, b.t = 124, 122, 122
    b.bounds()
    b.m, b.cx, b.lean = 24.85/19, 1402., 106.
    b.off = 760 - 549/b.m
    b.tuned = b.sure = b.on = True
    b.eye = None
    b.shut = lambda im: True
    b.ceil, b.floor = -1e9, 1e9
    return b


class LowerCorner(unittest.TestCase):
    """Reproduce a real 3168 x 1440 pan trace. Frames and touch sink are local."""
    def setUp(self):
        host = Bridge()
        host.zones = '0 0 3168 54'
        host.hold = Mock(return_value=1)
        b = screen.fit(host, (3168, 1440))
        b.bounds()
        b.mode = 'closed'
        b.on = b.tuned = b.sure = True
        b.cx, b.m, b.lean = 1620.55, 26.08/A, 0.
        b.off = 760 - 654.29/b.m
        b.ceil, b.floor = -1e9, 1e9
        b.world = {}
        b.eye = Image.new('RGB', (b.w, b.h))
        b.shut = lambda im: True
        dual.system_areas(b)
        b.keep(b.eye, 2)
        steps = iter([(2.36,333.11), (-6.72,-418.56), (-6.68,-389.24), (-4.49,.09), (-2.19,.07)])
        def pan(move, push, first, across=0.):
            dx, dy = next(steps)
            b.requested = move
            b.cx += dx
            b.off -= dy/b.m
            b.keep(b.eye, 2)
            return 1
        b.shift_by = pan
        dual.scan(b)
        b.stuck_low()
        self.addCleanup(b.join)
        s = quick.Quick(resume=None, p=droid.Droid(b))
        s.G = view.fixed_view(1400., TOP, A)
        self.tip = dict(type='hidden_tesla', tx=42, ty=42)
        self.other = dict(type='hidden_tesla', tx=34, ty=38)
        self.card = (320, 12, 'hidden_tesla', 2)
        self.b, self.s = b, s
        self.empty = Image.new('RGB', (1400, 920), (90,90,90))
        s.first = {}
        s.p.guard = Mock()
        s.t.read = Mock(return_value=[self.card])
        s.num.read = Mock(return_value=2)

    def frame(self, at=42, red=False):
        im = self.empty.copy()
        draw = ImageDraw.Draw(im)
        def pos(dx, dy):
            return tuple(round(i/2) for i in self.s.px(at+1+dx, at+1+dy))
        draw.polygon([pos(-1,-1), pos(1,-1), pos(1,1), pos(-1,1)],
                     (220,5,5) if red else (10,160,30))
        for dx, dy in ((0,1.54),(1.54,0),(-1.54,0),(0,-1.54)):
            x, y = pos(dx, dy)
            draw.rectangle((x-4,y-3,x+4,y+3), (25,240,20))
        return im

    def test_tip_requires_measured_limit_and_safe_window(self):
        b, s = self.b, self.s
        release = quick.drop(s.G, 0, 2, 42, 42)[1][-1]
        self.assertIsNone(b.drop_range([release]))
        s.halves([self.tip, self.other], [(37,42)])
        self.assertEqual(b.trace['下半图落点已核对'], 3)
        trace = b.trace['下尖角单独预览']
        self.assertAlmostEqual(trace['原松手纵坐标'], 1063.87, places=1)
        self.assertAlmostEqual(trace['计划松手纵坐标'], 1048.22, places=1)
        self.assertLess(trace['计划松手纵坐标'], b.tip_box()[1]-8)
        self.assertEqual(s.lower_preview, (42,42))
        b.trace['系统避让区'].append((1500,1035,1750,1100))
        s.halves([self.tip], [])
        self.assertNotIn('计划松手纵坐标', b.trace['下尖角单独预览'])
        s.p.half = Mock(return_value=self.empty)
        self.assertFalse(s.preview_tip(self.tip, self.card))
        b.trace['系统避让区'].pop()
        del b.trace['下沿实测']
        self.assertIsNone(quick.P.tip_target(b, s.px, 2, 42, 42))
        b.b.hold.assert_not_called()

    def test_tip_rechecks_icon_and_live_camera_before_touch(self):
        b, s = self.b, self.s
        s.halves([self.tip], [])
        b.off -= 19
        def reach(off, ok, *, stock):
            self.assertTrue(stock)
            self.assertEqual(off, b.floor)
            b.off = off
            return 1
        b.go = Mock(side_effect=reach)
        s.p.half = Mock(return_value=self.empty)
        s.num.read.return_value = 1
        self.assertFalse(s.preview_tip(self.tip, self.card))
        b.go.assert_called_once()
        self.assertEqual(b.trace['下尖角单独预览']['结果'], '栏已变')
        s.num.read.return_value = 2
        b.mode = 'open'
        self.assertFalse(s.preview_tip(self.tip, self.card))
        b.b.hold.assert_not_called()

    def tight_corner(self):
        # A second run at the same resolution. The camera stopped ten pixels
        # earlier, with a different zoom and a subpixel grid correction.
        s, b = self.s, self.b
        b.cx, b.m = 1546., 25.33/A
        b.off = b.floor = LOW - (b.tip_box()[1]-10.4)/b.m
        s.G = view.fixed_view(1399.4, TOP+.6, A)
        draw = ImageDraw.Draw(b.eye)
        for x in range(1340, 1830, 11):
            draw.rectangle((x,1078,x+6,1108), 'white')
        s.halves([self.tip, self.other], [(37,42)])
        return b.trace['下尖角单独预览']

    @patch('time.sleep')
    def test_tight_tip_only_uses_measured_line_for_this_preview(self, sleep):
        s, b = self.s, self.b
        boxes = b.screens()
        trace = self.tight_corner()
        self.assertIsNone(quick.P.tip_target(b, s.px, 2, 42, 42))
        self.assertAlmostEqual(trace['计划松手纵坐标'], 1062.4, places=1)
        s.p.half = Mock(side_effect=[self.empty, self.frame(), self.frame()])
        self.assertTrue(s.preview_tip(self.tip, self.card))
        self.assertLess(trace['实测松手纵坐标']+8, trace['实测文字保护线'])
        self.assertEqual(b.screens(), boxes)
        self.assertEqual(len(trace['预览']), 2)
        self.assertIsNone(b.drop_range([tuple(trace['拖动目标'])]))

    def test_tip_remeasures_and_respects_real_obstructions(self):
        s, b = self.s, self.b
        trace = self.tight_corner()
        s.p.half = Mock(return_value=self.empty)
        b.trace['系统避让区'].append((1500,1035,1750,1100))
        self.assertFalse(s.preview_tip(self.tip, self.card))
        self.assertEqual(trace['结果'], '落点不可达')
        b.trace['系统避让区'].pop()
        b.eye = Image.new('RGB', b.eye.size)
        self.assertFalse(s.preview_tip(self.tip, self.card))
        self.assertEqual(trace['结果'], '提示文字未确认')
        b.b.hold.assert_not_called()

    def test_missed_tip_must_not_abort_or_enter_batch(self):
        s, b = self.s, self.b
        s.leg, s.walls_out, s.strip = 0, False, None
        s.lap = Mock()
        s.p.many = Mock()
        s.moved = Mock(return_value=False)
        s.still = Mock(return_value=[])
        s.quick_buildings([])
        trace = self.tight_corner()
        b.eye = Image.new('RGB', b.eye.size)
        s.p.half = Mock(return_value=self.empty)
        s.leg = 1
        s.still.side_effect = [[self.card], [self.card], []]
        s.quick_buildings([self.tip, self.other])
        self.assertEqual(trace['结果'], '提示文字未确认')
        self.assertEqual(s.todo, [self.tip])
        self.assertEqual(s.placed['hidden_tesla'], [self.other])
        s.p.many.assert_called_once()
        self.assertEqual(s.p.many.call_args.args[0], [quick.drop(s.G, 640, 2, 34, 38)])
        b.b.hold.assert_not_called()

    def test_stationary_limit_can_defer_but_never_swallow_cancel(self):
        s, b = self.s, self.b
        trace = self.tight_corner()
        b.off -= 35
        b.stay = Mock(return_value=True)
        b.shift_by = Mock(return_value=1)
        self.assertFalse(s.preview_tip(self.tip, self.card))
        self.assertEqual(trace['结果'], '已到镜头下限')
        b.shift_by.return_value = -9
        with self.assertRaises(pad.Stopped):
            s.preview_tip(self.tip, self.card)
        b.b.hold.assert_not_called()

    @patch('time.sleep')
    def test_bad_or_single_preview_returns_to_tray(self, sleep):
        s, b = self.s, self.b
        for frame, reason in [(self.frame(red=True), '红'), (self.frame(41), '预览偏移'),
                              (self.frame(), '没看准')]:
            with self.subTest(reason=reason):
                s.halves([self.tip], [])
                s.p.half = Mock(side_effect=[self.empty, frame, frame if reason == '预览偏移' else self.empty]
                                 + [self.empty]*4)
                self.assertFalse(s.preview_tip(self.tip, self.card))
                trace = b.trace['下尖角单独预览']
                self.assertEqual(trace['结果'], reason)
                self.assertTrue(trace['已发撤回'])
                path, held = b.b.hold.call_args.args
                self.assertFalse(held)
                self.assertGreater(float(path.split()[-1]), b.tray_top())

    @patch('time.sleep')
    def test_tip_not_batched_or_counted_twice(self, sleep):
        s, b = self.s, self.b
        for ok in (True, False):
            with self.subTest(confirmed=ok):
                s.halves([self.tip, self.other], [])
                s.leg, s.walls_out, s.strip = 0, False, None
                s.lap = Mock()
                s.p.many = Mock()
                s.moved = Mock(return_value=False)
                s.still = Mock(return_value=[])
                s.quick_buildings([])
                s.leg = 1
                s.still.side_effect = [[self.card], [(320,12,'hidden_tesla',1 if ok else 2)], []]
                s.p.half = Mock(side_effect=[self.empty, self.frame(red=not ok), self.frame()])
                s.quick_buildings([self.tip, self.other])
                self.assertEqual(s.placed['hidden_tesla'], [self.tip, self.other] if ok else [self.other])
                self.assertEqual(s.todo, [] if ok else [self.tip])
                self.assertEqual(s.p.many.call_args.args[0], [quick.drop(s.G, 640, 2, 34, 38)])
                s.p.many.assert_called_once()
                if ok:
                    path, held = b.b.hold.call_args.args
                    self.assertFalse(held)
                    self.assertAlmostEqual(float(path.split()[-1]), 1048.2, places=1)
                    self.assertEqual(len(b.trace['下尖角单独预览']['预览']), 2)


class Camera(unittest.TestCase):
    def lower_limit(self, dy=-19.62):
        # Recorded displacements, 2800 x 1260 with the top 126 px excluded.
        b = active()
        b.b.zones = "0 0 2800 126;0 585 120 675"
        b.cx, b.m, b.lean = 1417.46, 22.30/A, 102.58
        b.off = 760 - 587.5/b.m
        b.eye = Image.new("RGB", (b.w, b.h))
        b.world = {}
        dual.system_areas(b)
        b.keep(b.eye, 2)
        steps = iter([(-.02,326.9), (-.1,-366.23), (-1.81,-346.33),
                      (-5.9,dy), (2.08,.12), (2.11,.12)])
        def pan(move, push, first, across=0.):
            dx, delta = next(steps)
            b.requested = move
            b.cx += dx
            b.off -= delta / b.m
            b.keep(b.eye, 2)
            return 1
        b.shift_by = Mock(side_effect=pan)
        return b

    def test_hard_stop_with_visible_lower_tip(self):
        b = self.lower_limit()
        dual.scan(b)
        self.assertEqual(b.shift_by.call_count, 6)
        self.assertEqual(b.trace['覆盖格数'], 1936)
        self.assertAlmostEqual(b.floor, 604.54, places=2)
        self.assertAlmostEqual(b.trace['地图下尖角纵坐标'], 918.4)
        self.assertEqual(b.eaten, 0)
        self.assertGreater(b.trace['下沿实测']['尖角净空像素'], 9)
        json.dumps(b.trace, allow_nan=False)

    def test_hard_stop_with_tip_too_close_to_hint(self):
        b = self.lower_limit(-15.)
        with self.assertRaisesRegex(view.Lost, '尖角仍靠近底栏'):
            dual.scan(b)
        self.assertNotIn('覆盖格数', b.trace)

    def tight_scan(self):
        # Recorded 3168x1440 sweep. The fourth plan has no item at the tip.
        host=Bridge()
        host.zones='0 0 3168 62'
        b=screen.fit(host,(3168,1440))
        b.bounds()
        b.on=b.sure=b.tuned=True
        b.mode='closed'
        b.cx,b.m,b.lean=1600.13,25.28/A,0.
        b.off=760-623.83/b.m
        b.ceil,b.floor=-1e9,1e9
        b.eye=Image.new('RGB',(3168,1440))
        for x in range(1340,1830,11):
            ImageDraw.Draw(b.eye).rectangle((x,1078,x+6,1108),'white')
        b.world={}
        b.shut=lambda im: True
        dual.system_areas(b)
        b.keep(b.eye,2)
        def go(dest, first, ok):
            b.off=34.01 if dest<300 else 595.60
            b.keep(b.eye,2)
            if dest>=300:raise view.PanLimit('实测下沿')
            return 1
        b.go=go
        return b

    def test_narrow_scan_needs_confirmed_line_and_unchanged_drop_guard(self):
        b=self.tight_scan()
        boxes=b.screens()
        dual.scan(b)
        self.assertEqual(b.trace['覆盖格数'],1936)
        m=b.trace['下沿实测']
        self.assertLess(m['尖角净空像素'],m['最小净空像素'])
        self.assertGreater(m['实测文字净空'],m['最小净空像素'])
        self.assertGreater(m['末格中心净空'],m['最小净空像素'])
        self.assertEqual(b.screens(),boxes)
        s=quick.Quick(resume=None,p=droid.Droid(b))
        s.G=view.fixed_view(1400.,TOP,A)
        s.halves([],[(41,39),(42,43),(43,42),(43,43)])
        self.assertEqual(set(s.lower_walls),{(42,43),(43,42),(43,43)})
        self.assertFalse(hasattr(b.b,'last'))

    def test_narrow_scan_rejects_unconfirmed_or_covered_vertex(self):
        for kind in ('covered','unknown','too_close','cropped'):
            with self.subTest(kind=kind):
                b=self.tight_scan()
                if kind=='covered':b.b.zones+=';1530 1050 1650 1080'
                if kind=='unknown':b.eye=Image.new('RGB',(3168,1440))
                if kind=='too_close':b.tip_text_top=lambda:1062.
                if kind=='cropped':b.band=(62.,1050.)
                with self.assertRaisesRegex(view.Lost,'尖角仍靠近底栏'):
                    dual.scan(b)
                self.assertFalse(hasattr(b.b,'last'))

    def test_measured_limit_still_requires_full_coverage_and_clear_menu(self):
        b = self.lower_limit()
        with patch.object(dual, 'gaps', return_value=np.array([[2,3]])):
            with self.assertRaisesRegex(view.Lost, '1935/1936'):
                dual.scan(b)
        b = self.lower_limit()
        b.shut = lambda im: b.off < 400
        with self.assertRaisesRegex(view.Lost, '菜单未收起'):
            dual.scan(b)

    def test_hard_stop_never_absorbs_lost_registration_or_cancel(self):
        for error in (view.Lost('配准失败'), -9):
            b = self.lower_limit()
            pan = b.shift_by
            def interrupted(move, push, first):
                if not pan.called:
                    return pan(move, push, first)
                if isinstance(error, Exception):
                    raise error
                return error
            b.shift_by = interrupted
            with self.assertRaises(pad.Stopped if error == -9 else view.Lost):
                dual.scan(b)
            self.assertEqual(b.trace['阶段'], '识别下半图')
            self.assertNotIn('下沿实测', b.trace)
        b = self.lower_limit()
        b.go = Mock(side_effect=view.PanLimit('上方卡住'))
        with self.assertRaisesRegex(view.PanLimit, '上方卡住'):
            dual.scan(b)

    def test_preflight_checks_release_not_just_footprint(self):
        b = self.lower_limit()
        dual.scan(b)
        b.stuck_low()
        s = quick.Quick(resume=None, p=droid.Droid(b))
        s.G = view.fixed_view(1400., TOP, A)
        s.halves([dict(tx=40, ty=40, type='town_hall')], [(37,42)])
        self.assertEqual(b.trace['下半图落点已核对'], 2)
        with self.assertRaisesRegex(view.Lost, '落点被遮挡'):
            s.halves([], [(43,43)])
        self.assertEqual(b.trace['下半图受阻目标'], [43,43,1])
        self.assertFalse(hasattr(b.b, 'last'))

    def test_upper_tip_behind_system_bar(self):
        # Measured camera and pan deltas from a 2800 x 1260 screen.
        b = active()
        b.b.zones = "0 0 2800 126;0 585 120 675"
        b.cx, b.m, b.lean = 1437.42, 24.73/A, 103.86
        b.off = 760 - 546.52/b.m
        b.eye = Image.new("RGB", (b.w, b.h))
        b.world = {}
        dual.system_areas(b)
        b.keep(b.eye, 2)
        for dx,dy in ((2.13,330.85), (3.86,-348.66), (.02,-277.69), (-2.01,-186.96)):
            b.cx += dx
            b.off -= dy/b.m
            b.keep(b.eye, 2)
        self.assertEqual(dual.covered(b), 1930)
        missing = [[0,0],[0,1],[0,2],[1,0],[1,1],[2,0]]
        self.assertEqual(dual.gaps(b).tolist(), missing)
        def pan(goal, first, ok):
            b.off = goal + 5
            b.keep(b.eye, 2)
            return 1
        b.go = pan
        dual.scan(b)
        self.assertEqual(b.trace["覆盖格数"], 1936)
        self.assertGreater(b.trace["地图上尖角纵坐标"], 126)
        self.assertGreater(b.trace["中心衔接像素"], 0)
        for u,v in missing:
            self.assertIsNotNone(b.drop_range([(1400+(u-v)*A, TOP+(u+v+1+2*1.12)*.75*A)]))

    def test_late_bar_replans_once_before_placing(self):
        for heights in ([126,126,126], [126,164]):
            b = active()
            b.world = {2: Image.new("RGB", (1400, 920))}
            b.murk = Image.new("L", (1400, 920), 0)
            moves = []
            def pan(goal, first, ok):
                b.b.zones = f"0 0 2800 {heights[len(moves)]}"
                moves.append(goal)
                b.off = goal
                return 1
            b.go = pan
            if heights[-1] == 126:
                dual.scan(b)
                self.assertEqual(b.trace["顶边变化"][1], 126)
                self.assertLess(moves[1], moves[0])
                self.assertGreater(moves[2], moves[0])
            else:
                with self.assertRaisesRegex(view.Lost, "反复变化"):
                    dual.scan(b)
            self.assertEqual(len(moves), len(heights))
            self.assertFalse(hasattr(b.b, "last"))

    def test_local_cutouts_and_flicker(self):
        b = active()
        old = b.band
        b.b.zones = "0 0 112 1260;0 585 130 675"
        dual.system_areas(b)
        self.assertEqual(b.band, old)
        self.assertFalse(b.free(120, 600))
        b.b.zones = "1280 0 1520 132"
        dual.system_areas(b)
        b.b.zones = ""
        dual.system_areas(b)
        self.assertEqual(b.band, (132, old[1]))
        self.assertGreater(b.hand[0], 132)
        b.b.zones = "0 0 2800 790"
        self.assertRaises(view.Lost, dual.scan_windows, b)
        self.assertFalse(hasattr(b.b, "last"))

    def test_centred_phone_skips_redundant_drag(self):
        p, G = Mock(far=True), object()
        mid, a = 710., 24.73
        p.lowest.return_value = mid+30+(42+20+3+2*1.12-44)*.75*a
        with patch.dict(view.now, {'o':(1400.,mid-33*a), 'a':a}):
            self.assertIs(view.pull(p, G), G)
        p.middle.assert_not_called()

    def test_two_missing_tips(self):
        for w, h in ((2800, 1260), (2340, 1080), (2400, 1080), (3120, 1440)):
            cx, cy, a = .505*w, .435*h, 24.85*w/2800
            self.assertLess(cy-33*a, 0)
            self.assertGreater(cy+33*a, h)
            y, x = np.ogrid[:h, :w]
            pixels = np.zeros((h, w, 3), dtype=np.uint8)
            pixels[abs(x-cx)+abs(y-cy)/.75 < 44*a] = (191, 173, 97)
            pixels[:int(.13*h), :int(.42*w)] = 25
            pixels[int(.79*h):] = 130
            found = dual.diamond(Image.fromarray(pixels))
            self.assertIsNotNone(found)
            for got, want, tol in zip(found, (cx, cy, a), (4., 4., .2)):
                self.assertAlmostEqual(got, want, delta=tol)

    def test_plain_frame_cannot_produce_calibration(self):
        for color in ((0,0,0), (191,173,97), (90,90,90)):
            self.assertIsNone(dual.diamond(Image.new("RGB", (2800,1260), color)))

    def test_ambiguous_tile_fit_rejected(self):
        b = active()
        with patch.object(dual, 'diamond', return_value=(1402., 549., 24.85)), \
             patch.object(view, 'lock_to_tiles', return_value=Mock(residual=.25)), \
             patch.object(view, 'to_fixed_view', return_value=(700.,66.5,9.5)):
            self.assertRaises(view.Lost, dual.grid, b, None)

    def test_scan_order_and_overlap(self):
        b = active()
        b.world = {2: Image.new("RGB", (1400, 920))}
        b.murk = Image.new("L", (1400, 920), 0)
        moves = []
        def shift(target, first, ok):
            self.assertTrue(first)
            moves.append((b.off-target)*b.m)
            b.off = target + 3
            return 1
        b.go = shift
        dual.scan(b)
        self.assertGreater(moves[0], 0)
        self.assertLess(moves[1], 0)
        self.assertEqual(b.trace["覆盖格数"], 1936)
        self.assertAlmostEqual(b.ceil, b.trace["识别上半图"][0], delta=.01)
        self.assertGreater(b.trace["两屏直接重叠像素"], 0)
        self.assertAlmostEqual(b.floor, b.trace["识别下半图"][0], delta=.01)
        json.dumps(b.trace)
        b.murk.putpixel((700, 73), 255)
        self.assertEqual(dual.covered(b), 1935)
        self.assertRaises(view.Lost, dual.scan, b)

    def test_camera_limits_keep_calibrated_centre_and_fill_obscured_pixels(self):
        b = active()
        b.world = {2: Image.new("RGB", (1400, 920), (20, 40, 60))}
        b.murk = Image.new("L", (1400, 920), 0)
        b.murk.putpixel((700, 73), 255)
        def limited(target, first, ok):
            b.off = max(98., min(712., target))
            self.assertTrue(ok[0] <= b.off <= ok[1])
            b.world[2].paste((3, 4, 5), (0, 0, 1400, 920))
            b.murk.putpixel((700, 73), 0)
            return 1
        b.go = limited
        dual.scan(b)
        self.assertEqual((b.ceil, b.floor), (98., 712.))
        self.assertEqual(b.world[2].getpixel((700, 380)), (20, 40, 60))
        self.assertEqual(b.world[2].getpixel((700, 73)), (3, 4, 5))
        self.assertIsNotNone(b.drop_range([(1400, LOW+1.24*.75*A)]))

    def test_unreachable_lower_edge_refuses_an_apparently_complete_map(self):
        b = active()
        b.world = {2: Image.new("RGB", (1400, 920))}
        b.murk = Image.new("L", (1400, 920), 0)
        def limited(target, first, ok):
            b.off = min(685., target)
            return 1
        b.go = limited
        with self.assertRaisesRegex(view.Lost, '下半图.*遮挡'):
            dual.scan(b)

    def test_half_by_footprint_and_single_owner_for_seam(self):
        b = active()
        b.ceil, b.floor = 76., 730.
        p = droid.Droid(b)
        s = quick.Quick(resume=None, p=p)
        s.G = view.fixed_view(1400., 133., 19.)
        buildings = [dict(tx=x, ty=y, type="town_hall") for x,y in [(0,0),(20,20),(20,21),(40,40)]]
        walls = [(x,y) for x in range(44) for y in range(44)]
        upper, lower = s.halves(buildings, walls)
        self.assertEqual(upper[0], buildings[:2])
        self.assertEqual(lower[0], buildings[2:])
        for k, (_, chains, singles) in enumerate((upper, lower)):
            targets = [q for q in walls if (sum(q)+1 > 44) == k]
            self.assertCountEqual(chains + singles, targets)

    def test_tablet_keeps_original_camera(self):
        tablet = screen.fit(Bridge(), (2800,1840))
        self.assertIsInstance(tablet, screen.Table)
        self.assertFalse(droid.Droid(tablet).far)
        self.assertFalse(screen.Small(Bridge(), 2800, 1840).far)


class PhoneMatrix(unittest.TestCase):
    @staticmethod
    def edge(w, h, sign, shift=0):
        y, x = np.ogrid[:h, :w]
        a = np.zeros((h, w, 3), np.uint8)
        tip = (.78 if sign == 1 else .06)*h + shift
        a[abs(x-w/2)*.75 < sign*(tip-y)] = (191, 173, 97)
        a[int(.79*h):] = 130
        return Image.fromarray(a)

    def test_end_view_moves_only_toward_centre(self):
        for w, h in ((2400,1080), (2412,1080), (2712,1220), (2800,1260), (3168,1440)):
            for sign in (1, -1):
                with self.subTest(w=w, h=h, sign=sign):
                    p = Mock()
                    b = p.b
                    b.w, b.h, b.m, b.trace = w, h, 1., {}
                    b.eye = self.edge(w, h, sign)
                    b.mid.return_value = .4537*h
                    self.assertIsNone(dual.diamond(b.eye))
                    with patch('time.sleep'):
                        dual.centre_empty(p, None)
                    p.middle.assert_called_once()
                    delta = p.middle.call_args.args[-1]*sign
                    self.assertGreater(delta, 0)
                    self.assertLessEqual(delta, .28*h)
                    p.check.assert_called_once()
                    self.assertEqual(p.half.call_count, 2)

    def test_no_input_on_moving_or_unknown_edges(self):
        p = Mock()
        p.b.h, p.b.trace = 1080, {}
        p.b.eye = Image.new('RGB', (2400,1080), (191,173,97))
        self.assertIsNone(dual.centre_empty(p, None))
        p.b.eye = self.edge(2400, 1080, 1)
        p.half.side_effect = lambda: setattr(p.b, 'eye', self.edge(2400,1080,1,-30))
        with self.assertRaisesRegex(view.Lost, '移动'):
            dual.centre_empty(p, None)
        p.middle.assert_not_called()

    def test_wall_preview_requires_inventory_change(self):
        s = Mock()
        s.lower_walls = {(43,43): {}}
        s.wall_stock.side_effect = [{'wall19': (144,q)} for q in (2,1,1,1)]
        s.preview_tip.return_value = True
        with patch.object(quick.P,'deselect'):
            quick.Quick.preview_wall(s, (43,43))
            self.assertEqual(s.lower_walls[43,43]['城墙库存减少'], 1)
            with self.assertRaisesRegex(pad.Unsafe, '库存不符'):
                quick.Quick.preview_wall(s, (43,43))
        self.assertTrue(quick.P.bottom_tip(1,43,43))
        self.assertFalse(quick.P.bottom_tip(1,42,43))

    def test_2412_neighbouring_wall_release_points(self):
        host = Bridge()
        host.zones = '0 0 2412 62'
        b = screen.fit(host, (2412,1080))
        self.addCleanup(b.join)
        b.bounds()
        b.mode = 'closed'
        b.on = b.tuned = b.sure = True
        b.cx, b.m, b.lean = 1225.48, 19.62/A, 0.
        b.ceil, b.floor = 19.8, 632.53
        b.off = b.floor
        b.trace['下沿实测'] = {}
        dual.system_areas(b)
        s = quick.Quick(resume=None,p=droid.Droid(b))
        s.G = view.fixed_view(1400.,TOP,A)
        cells = [(42,43), (43,42), (43,43)]
        with patch.object(b, 'tip_text_top', return_value=806):
            s.halves([], cells+[(43,41),(41,43)])
        self.assertEqual(set(s.lower_walls),set(cells))
        self.assertEqual(len(b.trace['下尖角城墙']),3)
        for cell in cells:
            point, span = quick.P.tip_target(b,s.px,1,*cell,hint_top=806)
            self.assertLess(b.map_at(*point)[1], 806-8)
            self.assertLessEqual(span[0],b.floor)
            self.assertGreaterEqual(span[1],b.floor)
        self.assertFalse(quick.P.corner_wall(43,41))
        self.assertFalse(quick.P.corner_wall(44,42))
        self.assertFalse(hasattr(host, 'last'))

    def test_wall_other_level_only_after_verified_return(self):
        for reason, returned, expected in (('没看准',True,2), ('红',True,1), ('没看准',False,1)):
            s = Mock()
            trace = {}
            s.lower_walls = {(42,43):trace}
            stock = {'wall19':(144,120), 'wall20':(432,103)}
            s.wall_stock.side_effect = [stock, stock, {**stock,'wall20':(432,102)}]
            def preview(target, card):
                if card[2] == 'wall20':
                    trace['结果'] = 'ok'
                    return True
                trace.update(结果=reason, 已发撤回=returned, 建筑=card[2], 预览=[])
                return False
            s.preview_tip.side_effect = preview
            with patch.object(quick.P,'deselect'):
                quick.Quick.preview_wall(s, (42,43))
            self.assertEqual(s.preview_tip.call_count, expected)
            self.assertEqual(trace['城墙库存减少'],expected-1)
            if expected == 2:
                self.assertEqual(trace['首次预览']['结果'],reason)
                s.trouble.append.assert_not_called()
            else:
                s.trouble.append.assert_called_once()

    def test_wall_different_decrement_is_not_a_success(self):
        s = Mock()
        s.lower_walls = {(43,43):{}}
        s.preview_tip.return_value = True
        s.wall_stock.side_effect = [{'wall19':(144,120), 'wall20':(432,k)} for k in (103,102)]
        with patch.object(quick.P,'deselect'), self.assertRaises(pad.Unsafe):
            quick.Quick.preview_wall(s, (43,43))
        s.preview_tip.assert_called_once()

    def test_wall_plan_2400_horizontal_drift_keeps_every_target_once(self):
        lines = [((18,8), [((1,0),10)]), ((8,18), [((0,1),7)]),
                 ((11,15), [((1,0),7)]), ((29,9), [((0,1),5)]), ((15,11), [((0,1),3)])]
        singles = [(0,0), (9,18), (30,12), (16,11)]
        targets = singles + [cell for line in lines for cell in quick.cells_of(line)]
        for lower in (False, True):
            for origin, cx in ((1292.65,1328.32), (1328.61,1328.90), (1200,1212), (1200,1188)):
                cam = Mock(w=2400, cx=cx, trace={'中心与半格宽':[origin,454.44,20.95]})
                kept, cells = quick.phone_wall_plan(cam, lines, singles, lower)
                self.assertFalse(kept)
                self.assertEqual(cells,sorted(targets,key=sum,reverse=lower))
                self.assertEqual(len(set(cells)),41)
                self.assertEqual(cam.trace['城墙路径'][0]['转逐格'],5)

    def test_centred_phone_preserves_wall_plan(self):
        cam = Mock(w=3168, cx=1614, trace={'中心与半格宽':[1614,631,25.6]})
        lines, singles = [((18,8), [((1,0),10)])], [(2,2)]
        self.assertEqual(quick.phone_wall_plan(cam, lines, singles, False),(lines,singles))
        self.assertEqual(cam.trace['城墙路径'][0]['转逐格'],0)

    def test_phone_chain_counts_rechecked_before_more_drops(self):
        lines = [((18,8), [((1,0),10)])]
        for left in [189,190,191]:
            s = Mock(leg=1)
            s.p.far = True
            s.p.b = Mock(w=2400,cx=1200,trace={'中心与半格宽':[1200,455,20.95]})
            s.sent_chains = []
            s.reachable.return_value = lines,[(0,0)]
            s.wall_stock.side_effect = [{'wall19':[144,q]} for q in (200,left)]
            s.read_stock.return_value = 191
            s.moved.return_value = False
            s.G = view.fixed_view(1400.,TOP,A)
            s.walk = quick.Quick.walk
            if left == 189:
                quick.Quick.quick_walls(s,quick.cells_of(lines[0])+[(0,0)],None)
                self.assertEqual(s.p.many.call_count,2)
                s.check_phone_walls.assert_called_once()
            else:
                with self.assertRaisesRegex(pad.Unsafe,'连摆'):
                    quick.Quick.quick_walls(s,quick.cells_of(lines[0])+[(0,0)],None)
                self.assertEqual(s.p.many.call_count,1)
                self.assertIn('连墙差额',s.p.b.trace)

    def test_unresolved_wall_count_stops_before_buildings(self):
        for left in (232,226):
            s = Mock()
            s.p.b.trace = {}
            cells = [(x//44,x%44) for x in range(123)]
            s.wall_stock.return_value = {'wall19':(144,left)}
            clear = np.zeros((44,44),dtype=bool)
            with patch.object(quick.audit, 'untouched', return_value=(clear,)), \
                    patch.object(quick.P, 'deselect'), self.assertRaisesRegex(pad.Unsafe, '未开始摆本区建筑'):
                quick.Quick.check_phone_walls(s,cells,350)
            s._put_stock.assert_not_called()
            self.assertEqual(s.p.b.trace['分区城墙'][0]['应剩'],227)

    def test_recheck_wall_uses_visible_empty_target_and_stock(self):
        import resume_stock
        cells = [(5,8), (5,9), (6,9)]
        clear = {cells[0]: False, cells[1]: True, cells[2]: True}
        for after in (4,5):
            with self.subTest(after=after):
                s = Mock()
                s.p.b.trace = {}
                s.wall_stock.side_effect = [{'wall20': (144,q)} for q in (5,after)]
                s._put_stock.return_value = 'ok'
                with patch.object(quick.audit, 'untouched', return_value=(clear,)), \
                        patch.object(quick.P, 'deselect'), \
                        patch.object(resume_stock, 'visible', side_effect=lambda _, c:c!=cells[1]):
                    if after == 4:
                        quick.Quick.check_phone_walls(s, cells, 7)
                        self.assertEqual(s.p.b.trace['分区城墙'][0]['剩余'], 4)
                    else:
                        with self.assertRaisesRegex(pad.Unsafe, '实际库存'):
                            quick.Quick.check_phone_walls(s, cells, 7)
                s._put_stock.assert_called_once_with('wall20', 1, 6, 9, s.card_source.return_value)

    def test_recheck_wall_unchanged_when_count_matches(self):
        s = Mock()
        s.p.b.trace = {}
        s.wall_stock.return_value = {}
        quick.Quick.check_phone_walls(s, [(8,9),(9,9)], 2)
        s._put_stock.assert_not_called()
        s.p.half.assert_not_called()
        self.assertTrue(s.walls_out)

    def test_phone_home_ignores_aligned_mid_tray_and_preserves_tablet(self):
        import tray
        p = Mock(far=True)
        p.b.t = 0
        good = Image.new('RGB', (1400,920), (49,189,230))
        mid = good.copy()
        ImageDraw.Draw(mid).polygon([(9,839),(20,829),(20,849)], fill='white')
        self.assertTrue(tray.more_left(p, mid))
        self.assertFalse(tray.more_left(p, good))
        p.tray.side_effect = [mid,good,good]
        with patch.object(tray.time, 'sleep'), patch.object(tray,'cells',return_value=[tray.FIRST]):
            self.assertIs(tray.home(p),good)
        self.assertEqual(p.touch.call_count,2)
        self.assertIn('w 34',p.touch.call_args.args[0])
        p.far=False
        self.assertFalse(tray.more_left(p,mid))
        tray.fling(p)
        self.assertIn('w 8',p.touch.call_args.args[0])

    def test_phone_home_rejects_persistent_left_arrow_and_checks_inset(self):
        import tray
        p=Mock(far=True)
        p.b.t=108
        blink=Image.new('RGB',(11,11),'black')
        ImageDraw.Draw(blink).rectangle((0,0,6,10),fill='white')
        p.b.piece.return_value=blink
        p.tray.return_value=p.half.return_value=Image.new('RGB',(1400,920))
        with patch.object(tray.time,'sleep'), self.assertRaisesRegex(pad.Unsafe,'左箭头'):
            tray.home(p)
        self.assertEqual(p.touch.call_count,8)

    def test_lower_wall_stock_fails_closed_before_dragging_from_wrong_page(self):
        import tray
        for recover in (True, False):
            s=Mock(leg=1)
            s.p.far=True
            s.p.hit.return_value=False
            s.p.b.trace={}
            s.know_walls.side_effect=lambda c:c
            misread=[(tray.FIRST,4,'gold_storage',3)]
            partial=[(tray.FIRST,1,'wall19',130)]
            wall=[(tray.FIRST,1,'wall19',157)]
            s.still.side_effect=[misread,partial,wall] if recover else [misread]*12
            with patch.object(tray,'more_left',return_value=False), patch.object(tray.time,'sleep'):
                if recover:
                    stock=quick.Quick.wall_stock(s,False,157)
                    self.assertEqual(stock['wall19'][1],157)
                    self.assertEqual(s.p.b.trace['下半区仓库复核']['回滑重试'],2)
                else:
                    with self.assertRaisesRegex(pad.Unsafe,'城墙数量'):
                        quick.Quick.wall_stock(s,False,157)
            s.p.many.assert_not_called()

    def test_shrine_can_follow_castle_only_on_unique_match(self):
        import tray
        t = object.__new__(tray.Tray)
        t.lone = {'guardian_shrine': 0}
        t.names = ['guardian_shrine','clan_castle','wizard_tower']
        t.order = [0,1,2]
        for scores, accepted in (([[11,45,49]],True), ([[11,45,49]]*2,False),
                                 ([[14,19,45]],False), ([[20,44,45]],False)):
            rows = [[51,2,49], *scores, [37,40,2]]
            t.compare = Mock(side_effect=rows)
            with patch.object(tray,'cells',return_value=list(range(len(rows)))), patch.object(tray,'icon'):
                names = [x[2] for x in t.read(None)]
            self.assertEqual(names[0], 'clan_castle')
            self.assertEqual(names[-1], 'wizard_tower')
            self.assertEqual(names.count('guardian_shrine'), int(accepted))


class Pan(unittest.TestCase):
    def test_all_points_clear_in_both_directions(self):
        b = active()
        for base in (55, 315, 549, 898):
            b.off = 760 - base / b.m
            for dy in (-365., 365., 166., -120.):
                (x, y), delta = dual.route(b, dy, shorten=True)
                self.assertGreater(dy*delta, 0)
                for v in np.linspace(y, y+delta, 150):
                    self.assertTrue(b.free(x, v))
                    self.assertTrue(b.outside(*b.back(x, v), by=1.))
                    self.assertFalse(x <= 168 and 520 <= v <= 720)

    def test_blocked_lane_uses_other_side_or_no_input(self):
        b = active()
        b.b.zones = '1400 0 2800 1260'
        (x, _), _ = dual.route(b, 240, shorten=True)
        self.assertLess(x, 1400)
        b.b.zones = '0 0 2800 1260'
        self.assertRaises(view.Lost, dual.route, b, 365, shorten=True)
        self.assertFalse(hasattr(b.b, "last"))

    def test_open_menu_prevents_pan(self):
        b = active()
        b.shut = lambda im: False
        self.assertRaises(view.Lost, dual.route, b, 365)
        self.assertFalse(hasattr(b.b, "last"))

    def test_offset_finger_clears_chat_even_if_target_is_clear(self):
        b = active()
        b.ceil, b.floor = 76., 730.
        u, v = 1400-43*19, 760+1.12*28.5
        x, y = b.map_at(u, v)
        self.assertTrue(b.free(x, y, 4))
        self.assertFalse(b.free(x-b.lean, y, 4))
        lo, hi = b.need([(u,v,False)])
        self.assertLess(lo, hi)
        self.assertFalse(lo <= b.off <= hi)
        for b.off in np.linspace(lo, hi, 12):
            finger = b.point(u, v, (144.,1690.))
            self.assertTrue(b.landing(u, v, *finger))

    def test_short_pan_to_middle_row(self):
        b = active()
        b.off = 710
        b.go = Mock(return_value=1)
        b.reach(100, 670)
        goal = b.go.call_args.args[0]
        self.assertLessEqual(goal, 670)
        self.assertGreater(goal, 630)

    def test_unknown_system_geometry_does_not_issue_input(self):
        b = active()
        for b.b.zones in ("NaN 0 0 10", "0 0 30"):
            self.assertRaises(view.Lost, dual.route, b, -300)
            self.assertFalse(hasattr(b.b, "last"))

    def test_same_return_code_different_causes(self):
        b = active()
        b.b.status = -9
        for cause in ("无障碍服务被中断", "系统拒绝执行手机手势", "点了停止", ""):
            b.b.reason = cause
            with self.assertRaises(pad.Stopped) as result:
                b.send(((2600,100), (2600,450)), 260)
            self.assertIn(cause or "未提供原因", str(result.exception))
            self.assertEqual("点了停止" in str(result.exception), cause == "点了停止")
            self.assertEqual(b.trace["滑图"][-1]["返回值"], -9)
            self.assertEqual(b.trace["滑图"][-1]["轨迹"], [2600,100,2600,450])

    def test_do_not_start_if_service_is_interrupted(self):
        b = active()
        b.b.reason = "屏幕共享已中断"
        with self.assertRaisesRegex(pad.Stopped, b.b.reason):
            dual.route(b, -330)
        self.assertFalse(hasattr(b.b, "last"))


if __name__ == '__main__':
    unittest.main()
