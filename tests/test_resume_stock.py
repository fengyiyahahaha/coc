"""End-to-end Android resume entry with an in-memory tablet and the real tray library."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "autoplace"), str(ROOT)]
import audit
import droid
import main
import pad
import phone
import place
import quick
import remaining as stock
import resume_stock as resume
import screen
import tray
import view


class Tablet:
    def __init__(self):
        self.width = 2800
        self.record = []
        self.cancel = self.halt = False
        self.feedback = 2
        self.frames = 0

    def size(self):
        return f"{self.width} 1840"

    def ask(self, text, yes):
        assert yes == "确认续摆" and "不清空" in text
        self.record.append(yes)
        return not self.cancel

    def confirmResume(self):
        self.record.append("差额确认")
        return self.feedback

    def strict(self, strict):
        assert strict

    def say(self, text):
        pass

    def stopped(self):
        return self.halt

    def why(self):
        return "点了停止"

    def touched(self):
        return False

    def shot(self, full):
        assert not full
        self.frames += 1
        return self.frame.convert("RGBA").tobytes()


class Resume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = tray.Tray(saved=False)
        cls.grid = view.fixed_view(1400., 133., 19.)
        cls.base = Image.new("RGB", (1400, 920), (90, 125, 50))
        cls.base.paste(Image.open(ROOT/"autoplace/nav/key.png").convert("RGB"), (1304, 410))
        # Real correlation on stationary textured scenery outside the board.
        noise = np.random.default_rng(42).integers(0, 255, size=(250, 200), dtype=np.uint8)
        cls.base.paste(Image.fromarray(noise), (95, 100))
        cls.base.paste(Image.fromarray(noise), (1095, 100))
        cls.buildings = [dict(type="town_hall", tx=x, ty=y) for x in (10, 20, 29) for y in (11, 22)]
        cls.walls = [(0, 0), (43, 43)]
        cls.occupied = stock.occupied(quick.Quick.__new__(quick.Quick), cls.buildings, cls.walls)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = self.tmp.name
        self.b = Tablet()
        self.p = droid.Droid(screen.fit(self.b))
        self.p.stock_path = resume.reset(self.folder)
        self.p.game = phone.CHINA
        self.p.only = False
        self.s = quick.Quick(resume=None, p=self.p)
        self.s.G = self.s.Gb = self.grid
        self.s.base = self.base
        self.moved = set()
        self.inventory = [6, 13, 63, 67, 72]
        self.draw()
        self.p.half()
        self.out = {}
        resume.checkpoint(self.s, self.buildings, self.walls, self.out)
        self.assertTrue(self.out.get("可续摆"), self.out)
        self.b.frames = 0
        for name in ("time.sleep", "remaining.place.deselect", "remaining.tray.home"):
            item = patch(name)
            mock = item.start()
            if name.endswith(".home"):
                self.home = mock
            self.addCleanup(item.stop)
        for obj, name in ((phone, "confirm_location"), (phone, "_steady"), (phone, "_fast"),
                          (main, "place_main"), (place, "clear"), (place, "menu"), (place, "open_menu")):
            item = patch.object(obj, name, side_effect=AssertionError(name))
            mock = item.start()
            self.addCleanup(item.stop)
            self.addCleanup(mock.assert_not_called)
        item = patch.dict(os.environ)
        item.start()
        self.addCleanup(item.stop)

    def draw(self, filled=True):
        im = self.base.copy()
        if filled:
            for tx, ty in self.occupied:
                x, y = [round(float(v)/2) for v in self.grid.tile_to_pixel(tx+.5, ty+.5)]
                im.paste((221, 44, 58), (x-5, y-5, x+6, y+6))
        for i, k in enumerate(self.inventory):
            x = round(tray.FIRST + i * tray.PITCH)
            im.paste((43, 190, 241), (x-68, 772, x+69, 905))
            im.paste(Image.fromarray(self.lib.icons[k].astype("uint8")), (x-53, 800))
        self.b.frame = im

    def put(self, kind, n, x, y, source):
        card = source(self.b.frame)
        k = round((card/2 - tray.FIRST) / tray.PITCH)
        self.assertEqual(stock.TYPES[self.inventory[k]], kind)
        self.assertEqual(stock.item_size(kind), n)
        area = set(stock.cells_at(n, x, y))
        self.assertTrue(area.isdisjoint(self.occupied | self.moved))
        self.moved.update(area)
        self.b.record.append(kind)
        del self.inventory[k]
        self.draw()
        return "ok"

    def read(self):
        return resume.load(self.folder, phone.CHINA)[1]

    def call(self, game=phone.CHINA, put=None):
        with patch.object(quick.Quick, "put", side_effect=put or self.put):
            raw = phone.resume_remaining(self.b, self.folder, game, "")
        return json.loads(raw)

    def test_reopen_without_layout(self):
        view.now.clear()
        report = self.call()
        self.assertTrue(report["ok"], report.get("detail", report))
        self.assertEqual(self.b.record, ["确认续摆", stock.TESLA, "giant", "bomb", "skeleton"])
        self.assertEqual(self.inventory, [6])
        self.assertEqual(len(self.read()["confirmed"]), 4)
        self.assertIsNone(self.read()["pending"])
        self.assertEqual(len(report["续摆复核"]), 2)
        second = self.call()
        self.assertEqual(second["补摆"]["结果"], "未发现")
        self.assertEqual(second["累计确认"], 4)
        self.assertIn("未放置新物品", second["text"])
        self.assertEqual(len(self.moved), 10)

    def test_late_target_past_long_decorations_and_one_missed_swipe(self):
        self.inventory = list(range(9))
        self.draw()
        def page(*args):
            n = scroll.call_count
            if n == 1:
                return
            self.inventory = [3, 73] if n == 12 else list(range(14+n, 23+n))
            self.draw()
        with patch("tray.scroll", side_effect=page) as scroll:
            report = self.call()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["补摆"]["仓库翻页"], 12)
        self.assertEqual(report["补摆"]["明细"], {"飓风陷阱": 1})
        self.assertEqual(self.b.record, ["确认续摆", "tornado"])
        self.assertEqual(self.home.call_count, 2)

    def test_end_of_full_tray_requires_two_stationary_swipes(self):
        self.inventory = list(range(9))
        self.draw()
        with patch("tray.scroll") as scroll:
            report = self.call()
        self.assertEqual(report["补摆"]["结果"], "未发现", report)
        self.assertEqual(scroll.call_count, 2)
        self.assertEqual(report["补摆"]["仓库末端"], "连续两次不动")
        self.assertEqual(self.b.record, ["确认续摆"])

    def test_safety_limit_processes_last_page_before_reporting_partial(self):
        self.inventory = list(range(9))
        self.draw()
        def page(*args):
            # Ninth card is fully visible. A tenth would be clipped by the viewport.
            self.inventory = list(range(1, 9)) + [71]
            self.draw()
        with patch.object(stock, "MAX_TRAY_SCROLLS", 1), patch("tray.scroll", side_effect=page):
            report = self.call()
        self.assertFalse(report["ok"], report)
        self.assertEqual(report["补摆"]["明细"], {"骷髅陷阱": 1})
        self.assertEqual(report["补摆"]["仓库末端"], "翻页上限")
        self.assertIn("未到末尾", report["text"])
        self.assertNotIn("自行保存", report["text"])

    def test_clipped_card_is_not_picked_at_scan_limit(self):
        self.inventory = list(range(1, 10)) + [71]
        self.draw()
        with patch.object(stock, "MAX_TRAY_SCROLLS", 0):
            report = self.call()
        self.assertEqual(report["补摆"]["结果"], "部分", report)
        self.assertEqual(self.b.record, ["确认续摆"])
        self.assertEqual(self.inventory[-1], 71)

    def test_stop_during_warehouse_scan(self):
        self.inventory = list(range(9))
        self.draw()
        with patch("tray.scroll", side_effect=pad.Stopped("用户已停止")) as scroll:
            report = self.call()
        self.assertFalse(report["ok"])
        self.assertEqual(report["补摆"]["结果"], "已停止")
        self.assertEqual(self.b.record, ["确认续摆"])
        self.home.assert_called_once()
        scroll.assert_called_once()

    def test_stop_and_resume_uses_real_tray(self):
        def stop(*args):
            if len(self.moved):
                raise pad.Stopped("点了停止")
            return self.put(*args)
        report = self.call(put=lambda *a, source: stop(*a, source))
        self.assertFalse(report["ok"], report)
        self.assertEqual(report["补摆"]["已放"][0][0], stock.TESLA)
        self.assertEqual(len(self.read()["confirmed"]), 1)
        self.assertTrue(self.read()["pending"])
        self.inventory.append(73)  # on a later page or newly visible after the interruption
        self.draw()
        second = self.call()
        self.assertTrue(second["ok"], second)
        self.assertEqual(len(second["补摆"]["已放"]), 4)
        self.assertEqual(self.inventory, [6])
        self.assertEqual(self.b.record.count(stock.TESLA), 1)
        self.assertEqual(len(self.read()["confirmed"]), 5)

    def test_release_before_inventory_acknowledgment(self):
        def cut(*args, source):
            self.put(*args, source)
            raise pad.Unsafe("系统中断")
        first = self.call(put=cut)
        self.assertFalse(first["ok"])
        self.assertEqual(self.read()["confirmed"], [])
        self.assertEqual(self.read()["pending"][0], stock.TESLA)
        self.assertEqual(self.call()["待用户核对"][0], stock.TESLA)
        self.assertEqual(len(self.moved), 10)
        self.assertEqual(self.b.record.count(stock.TESLA), 1)

    def test_resume_two_tesla_levels_between_drags(self):
        self.inventory = [6, 12, 13, 63]
        remaining = [4]
        reader = self.s.num

        def draw():
            self.draw()
            if remaining[0] > 1:
                x = round(tray.FIRST + tray.PITCH)
                for dx, digit in [(-15, "x"), (1, str(remaining[0]))]:
                    badge = reader.v[reader.k.index(digit)].astype("uint8")
                    self.b.frame.paste(Image.fromarray(badge).convert("RGB"), (x + dx, 778))
                self.assertEqual(reader.read(self.b.frame, x), remaining[0])

        def place_one(*args, source):
            self.put(*args, source)
            if remaining[0] > 0:
                remaining[0] -= 1
                if remaining[0]:
                    self.inventory.insert(1, 12)
                draw()
            return "ok"

        def stop(*args, source):
            if remaining[0] == 2:
                raise pad.Stopped("测试中断")
            return place_one(*args, source=source)

        draw()
        self.assertFalse(self.call(put=stop)["ok"])
        self.assertEqual(len(self.read()["confirmed"]), 2)
        self.assertEqual(self.inventory, [6, 12, 13, 63])
        view.now.clear()
        report = self.call(put=place_one)
        self.assertTrue(report["ok"], report)
        self.assertEqual(self.b.record.count(stock.TESLA), 5)
        self.assertEqual(len(report["补摆"]["已放"]), 4)
        self.assertEqual(len(self.moved), 21)
        self.assertEqual(self.inventory, [6])

    def test_no_stale_or_changed_placements(self):
        for data in (self.base.copy(), Image.new("RGB", (1400, 920), "black")):
            self.b.frame = data
            r = self.call()
            self.assertFalse(r["ok"])
            self.assertNotIn("补摆", r)
        self.home.assert_not_called()
        self.assertFalse(self.moved)

    def test_no_fallback_on_corrupt_or_missing_checkpoint(self):
        for content in ("{", "{}", "null", None):
            path = Path(self.p.stock_path)
            if content is None:
                path.unlink()
            else:
                path.write_text(content)
            self.assertFalse(self.call()["ok"])
        self.assertEqual(self.b.frames, 0)
        self.assertEqual(self.b.record, [])

    def test_user_cancel_and_wrong_game(self):
        self.b.cancel = True
        self.assertFalse(self.call()["ok"])
        self.b.cancel = False
        self.assertFalse(self.call(game="other")["ok"])
        self.assertEqual(self.b.frames, 0)
        self.assertEqual(self.b.record, ["确认续摆"])

    def test_screen_and_base_mismatch(self):
        self.b.width = 2700
        self.assertIn("分辨率", self.call()["text"])
        self.b.width = 2800
        self.b.frame.save(Path(self.folder)/"base.png")
        self.assertIn("底图", self.call()["text"])
        self.assertFalse(self.moved)
        self.home.assert_not_called()

    def test_new_checkpoint_refreshes_old_base_and_keeps_the_main_warning(self):
        self.b.frame.save(Path(self.folder)/"base.png")
        resume.checkpoint(self.s, self.buildings, self.walls, self.out, "防空火箭 1")
        report = self.call()
        self.assertEqual(report["补摆"]["结果"], "完成")
        self.assertIn("防空火箭 1", report["text"])
        self.assertFalse(report["ok"])
        self.assertEqual(self.inventory, [6])

    def test_tablet_waits_for_two_closed_frames_before_alignment(self):
        good = self.b.frame.convert("RGBA").tobytes()
        black = bytes(len(good))
        with patch.object(self.b, "shot", side_effect=[black, good, black, good, good]) as shot, \
                patch.object(resume, "restore_camera", side_effect=pad.Unsafe("镜头复核")) as camera:
            report = self.call()
        self.assertEqual(shot.call_count, 5)
        camera.assert_called_once()
        self.assertIn("镜头复核", report["text"])
        self.home.assert_not_called()
        self.assertFalse(self.moved)

    def test_tablet_never_grabs_from_black_or_open_menu(self):
        with patch.object(resume, "restore_camera") as camera:
            with patch.object(self.b, "shot", return_value=bytes(1400*920*4)):
                self.assertIn("黑屏", self.call()["text"])
            with patch.object(place, "menu_reading", return_value=("full", False)):
                self.assertIn("收起右侧扳手", self.call()["text"])
        camera.assert_not_called()
        self.home.assert_not_called()
        self.assertFalse(self.moved)

    def test_reorientation_requires_another_closed_frame(self):
        b = Mock(sure=False)
        b.stay.return_value = False
        b.shut.return_value = True
        b.find_again.side_effect = [False, True]
        self.assertTrue(resume.align(self.p, b))
        self.assertEqual(b.take.call_count, 2)
        b.find_again.side_effect = [False, True]
        b.shut.side_effect = [True, False]
        with self.assertRaises(pad.Unsafe):
            resume.align(self.p, b)
        self.assertFalse(self.moved)

    def test_special_trap_excludes_original_cards_and_unknown_counts(self):
        for icon in self.lib.icons:
            self.assertGreater(stock.giga_distance(icon), 30)
        self.assertEqual(stock.item_size("giga"), 2)
        icon = np.zeros((72, 106, 3), np.float32)
        icon[:, 25:97] = stock.GIGA.repeat(12, axis=0).repeat(12, axis=1)
        with patch.object(tray, "icon", return_value=icon), patch.object(tray, "cells", return_value=[230]), \
             patch.object(stock, "tray_frame", side_effect=lambda t, frame: frame):
            for count in (None, 2, 1):
                with patch.object(self.s.num, "read", return_value=count):
                    cards = stock.cards(self.s, self.lib, self.b.frame)
                    self.assertEqual([c.kind for c in cards], ["giga"] if count == 1 else [])

    def test_two_sided_zoom_fit_and_second_frame(self):
        boxes = [(x, y, x+56, y+42) for x in (160, 1120) for y in (200, 320, 390)]
        b = Mock(ceil=-40, floor=560)
        b.mid.return_value = 554
        b.spots.return_value = boxes
        b.shut.return_value = b.stay.return_value = b.within.return_value = True
        def shifts(scale, offset=0, v=0):
            return [(offset + (l+r-1400)*scale, v + (a+d-760)*scale, .93)
                    for l, a, r, d in boxes]
        def register(*rounds):
            with patch("cam.shift", side_effect=rounds):
                return resume.refit_scale(self.p, b, {"cx": 1399., "m": 1.16}, {})
        self.assertTrue(register(shifts(.064, -8, 45), shifts(.0004)))
        self.assertAlmostEqual(b.m, 1.16*1.064*1.0004)
        self.assertAlmostEqual(b.cx, 1399-8*1.16)
        self.assertAlmostEqual((760-b.off)*b.m, 554+45*1.16)
        self.assertFalse(register(shifts(.23)))
        self.assertFalse(register(shifts(.064), shifts(.02)))
        self.assertFalse(register(shifts(.064)[:3]))
        b.shut.side_effect = [True, False]
        with self.assertRaises(pad.Unsafe):
            register(shifts(.064))
        self.assertFalse(self.moved)
        b.play.assert_not_called()

    def test_tablet_split_view_can_refit_without_a_gesture(self):
        self.p.b.raw.shot = Mock()
        cfg = dict(m=1.11, cx=1301., off=191., lean=0., band=[87, 1376],
                   hand=[87, 1362], ceil=-120., floor=193., known=[[0, 1400]])
        with patch.object(resume, "align", return_value=False), \
                patch.object(resume, "refit_scale", return_value=True) as register:
            resume.restore_camera(self.s, cfg, {})
        register.assert_called_once()
        self.assertIsInstance(register.call_args.args[1], screen.Small)
        self.assertEqual(self.b.record, [])
        self.p.b.raw.shot.assert_not_called()

    def tablet_zoom(self, answer, align, states=("closed", "closed")):
        cfg = dict(m=1.11, cx=1301., off=191., lean=0., band=[87, 1376],
                   hand=[87, 1362], ceil=-120., floor=193., known=[[0, 1400]])
        self.b.ask = Mock(return_value=answer)
        self.b.play = Mock(return_value=1)
        with patch.object(resume, "align", side_effect=align), \
                patch.object(resume, "refit_scale", return_value=False), \
                patch.object(self.p, "state_of", side_effect=lambda im: states[int(self.b.ask.called)]):
            resume.restore_camera(self.s, cfg, self.out)

    def test_tablet_zoom_declined_or_menu_changed_sends_no_input(self):
        for answer, state in ((False, "closed"), (True, "open"), (True, "other")):
            with self.assertRaises(pad.Unsafe):
                self.tablet_zoom(answer, [False], ("closed", state))
            self.b.ask.assert_called_once()
            self.assertEqual(self.b.ask.call_args.args[1], "缩小复核")
            self.b.play.assert_not_called()
            self.assertNotIn("缩小复核", self.out)

    def test_tablet_pinch_uses_screen_coordinates_then_refits(self):
        self.tablet_zoom(True, [False, True])
        self.b.play.assert_called_once()
        paths = self.b.play.call_args.args[0].split(";")
        self.assertEqual(len(paths), 2)
        self.assertEqual(sorted(list(map(float, p.split()[2:4])) for p in paths),
                         [[800., 760.], [2000., 760.]])
        self.assertTrue(self.out["缩小复核"])
        self.assertIsInstance(self.p.b.at, screen.Small)

    def test_tablet_pinch_is_not_repeated_if_still_misaligned(self):
        with self.assertRaisesRegex(pad.Unsafe, "镜头或缩放已变"):
            self.tablet_zoom(True, [False, False])
        self.b.ask.assert_called_once()
        self.b.play.assert_called_once()

    def resumed_camera(self, start, stop):
        b = self.p.b.at = screen.Small(self.b, 2560, 1660)
        self.p.resume_tablet = b.on = b.sure = True
        b.m, b.cx, b.off = 1.08706, 1312.6, start
        b.ceil, b.floor = -150., 194.
        b.eye = None
        b.shut = Mock(return_value=True)
        b.stay = Mock(return_value=True)
        def move(*args):
            b.off = stop
            return 1
        b.shift_by = Mock(side_effect=move)
        return b

    def test_restored_tablet_accepts_visible_target_before_old_endpoint(self):
        b = self.resumed_camera(25.7, 154.)
        trace = {}
        self.assertTrue(place.aim_stock(self.p, (1305., 1333.), trace))
        self.assertEqual(b.shift_by.call_count, 1)
        self.assertTrue(place.stock_visible(self.p, (1305., 1333.), 720.))
        self.assertEqual(trace["续摆取景"][-1], 154.)
        self.assertTrue(place.aim_stock(self.p, (1305., 1333.), {}))
        self.assertEqual(b.shift_by.call_count, 1)

    def test_plateau_blocks_hidden_target_before_pickup(self):
        b = self.resumed_camera(154., 154.)
        target = (1362., 1376.)
        self.assertFalse(place.aim_stock(self.p, target, {}))
        self.assertEqual(b.shift_by.call_count, 2)
        self.assertEqual(b.floor, 154.)
        self.assertIsNone(place.stock_window(b, *target))
        self.assertTrue(place.aim_stock(self.p, (1267., 1305.), {}))
        self.assertEqual(b.shift_by.call_count, 2)
        self.assertFalse(self.moved)

    def test_plateau_requires_stable_registration_and_closed_editor(self):
        for closed, stable in [(False, True), (True, False), (True, None)]:
            b = self.resumed_camera(154., 154.)
            b.shut.return_value, b.stay.return_value = closed, stable
            with self.assertRaises(view.Lost):
                place.aim_stock(self.p, (1362., 1376.), {})
            self.assertEqual(b.floor, 194.)
        b = self.resumed_camera(154., 154.)
        b.shift_by.side_effect = pad.Touched()
        with self.assertRaises(pad.Touched):
            place.aim_stock(self.p, (1362., 1376.), {})
        self.assertEqual(b.floor, 194.)

    def test_tablet_stock_perimeter_first_then_visible_interior(self):
        b = self.resumed_camera(25.7, 154.)
        self.s.G = view.fixed_view(1400., 133., 19.)
        choices = {(38, 43), (0, 18), (20, 20)}
        used = set(stock.positions(1)) - choices
        edge, inside = stock.free_sites(self.s, 1, used)
        self.assertEqual(list(edge), [(0, 18), (38, 43)])
        self.assertEqual(list(inside), [(20, 20)])
        self.assertEqual(stock.vacancy(self.s, 1, used, {(1, *c) for c in edge},
                                       (edge, inside)), (20, 20))
        b.shift_by.assert_not_called()

    def test_stop_before_read_and_cancel_reset(self):
        self.b.halt = True
        self.assertFalse(self.call()["ok"])
        self.assertFalse(self.moved)
        self.assertTrue(Path(self.p.stock_path).exists())
        resume.reset(self.folder)
        self.assertFalse(Path(self.p.stock_path).exists())

    def test_discrepancy_requires_new_consent(self):
        self.b.feedback = 1
        stock.offer(self.b, self.s, self.buildings, self.walls, self.out, manual=True)
        self.assertEqual(self.out["补摆"]["结果"], "跳过")
        self.assertEqual(self.b.record, ["差额确认"])
        self.assertFalse(self.moved)
        self.home.assert_not_called()


class Discrepancy(unittest.TestCase):
    """An account with one unrecognized defense must still get a separate choice."""
    def check(self, mode, answer, lost=False):
        b = Tablet()
        b.feedback = answer
        b.ask = lambda text, yes: yes == "就摆这里"
        lib = tray.Tray(saved=False)
        empty = Image.new("RGB", (1400, 920), (28, 37, 49))
        empty.paste(Image.open(ROOT/"autoplace/nav/key.png").convert("RGB"), (1304, 410))
        town = dict(type="town_hall", tx=20, ty=20)
        missing = dict(type="air_defense", tx=5, ty=7)
        layout = dict(buildings=[town, missing], walls=[[0, 0], [0, 1]], meta={})
        rows = [6, 63]
        def refresh():
            b.frame = empty.copy()
            b.frame.paste((230, 60, 103), (658, 350, 742, 413))
            for i, k in enumerate(rows):
                x = round(tray.FIRST + i * tray.PITCH)
                b.frame.paste((43, 190, 241), (x-68, 772, x+69, 905))
                b.frame.paste(Image.fromarray(lib.icons[k].astype("uint8")), (x-53, 800))
        def finish(s, buildings, walls, again):
            b.record.append("主阵")
            s.G = s.Gb = view.fixed_view(1400., 133., 19.)
            s.wall_have = 2
            s.base = empty
            s.laps, s.mark_t, s.spent = [], s.t0, 3
            s.placed = {"town_hall": [town]}
            s.rest = {}
            s.first = {4: ("town_hall", 1)}
            s.at_start = True
            s.unknown = 1
            s.new_look = []
            s.p.only = False
            refresh()
        def put(s, kind, n, x, y, source):
            self.assertEqual(b.record, ["主阵", "差额确认"])
            self.assertEqual(kind, "bomb")
            self.assertGreater(source(b.frame), 300)
            b.record.append(kind)
            rows.remove(63)
            refresh()
            return "ok"
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ), patch("time.sleep"), \
             patch.object(main, "place_main", finish), patch.object(phone, "_lost", return_value=lost), \
             patch.object(phone, "_stuck", return_value=""), patch.object(place, "deselect"), \
             patch.object(droid.Droid, "stayed", return_value=True), \
             patch.object(quick.Quick, "put", put), patch.object(tray, "home") as home, \
             patch.object(place, "clear", side_effect=AssertionError("clear")), \
             patch.object(place, "menu", side_effect=AssertionError("menu")):
            path = Path(folder)/"plan.json"
            path.write_text(json.dumps(layout), encoding="utf8")
            report = json.loads(phone.run(b, str(path), folder, 0, phone.CHINA, mode, log_dir=""))
            self.assertTrue(report.get("可续摆"), report)
            self.assertFalse(report["ok"])  # main still requires inspection
            self.assertIn("防空火箭", report["text"])
            self.assertIn("防空火箭", resume.load(folder, phone.CHINA)[1]["missing"])
            self.assertIn([5,7], resume.load(folder,phone.CHINA)[1]["reserved"])
            self.assertEqual(b.record, ["主阵"] if lost else ["主阵", "差额确认"] + (["bomb"] if answer==2 else []))
            home.assert_not_called()

    def test_both_engines_offer_and_decline(self):
        for mode in ("steady", "fast"):
            for choice in (1, 2):
                with self.subTest(mode=mode, choice=choice):
                    self.check(mode, choice)

    def test_lost_editor_never_prompts(self):
        self.check("steady", 2, lost=True)


if __name__ == "__main__":
    unittest.main()
