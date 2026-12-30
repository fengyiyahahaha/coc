"""Device-free phone regression tests. Fixtures use the project's navigation icons."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "autoplace"))
import droid
import pad
import phone
import place
import quick
import screen
import view


def editor(opened=True, left=54, right=67):
    # The template grid is 1,704 x 767 for a 2,800 x 1,260 display.
    frame = Image.new('RGB', (1704, 767), (72, 70, 66))
    def put(name, x, y):
        with Image.open(Path(screen.__file__).parent/'nav'/(name+'.png')) as icon:
            frame.paste(icon.convert('RGB'), (x, y))
    put('chat', 20+left, 348)
    if opened:
        put('open', 1704-320-right, 232)
        for i, row in enumerate((46, 112, 181, 249, 318, 388, 471, 541)):
            color = (245, 89, 92) if i==7 else (188, 232, 104)
            frame.paste(color, (1704-220-right, row-22, 1704-10-right, row+22))
    else:
        put('key', 1704-96-right, 334)
    for i in range(10):
        x=left+6+i*144
        frame.paste((67,166,230), (x,625,x+132,753))
    return frame.resize((2800,1260), Image.Resampling.BILINEAR)


def device():
    raw=Mock(spec=['size','stopped','touched','why','shot','play','hold','paced','done','ask','say'])
    raw.size.return_value='2800 1260'
    raw.touched.return_value=raw.stopped.return_value=False
    raw.done.return_value=0
    raw.why.return_value=''
    raw.play.return_value=raw.hold.return_value=raw.paced.return_value=1
    return raw


def positioned():
    raw=device()
    b=screen.fit(raw)
    b.mode='closed'
    b.tuned=b.on=b.sure=True
    b.t=b.l=120
    b.r=122
    b.bounds()
    b.m=23.12/19
    b.cx=1436.
    b.ceil=-50.
    b.floor=730.
    b.off=200.
    b.lean=41.
    def pan(target,ok=None):
        b.off=target
        return 1
    b.go=pan
    return raw,b,droid.Droid(b)


class ScreenTests(unittest.TestCase):
    def test_guarded_sizes(self):
        raw=device()
        self.assertIsInstance(screen.fit(raw,(2800,1840)),screen.Table)
        for size in ((2400,1080),(2800,1260),(3168,1440),(2220,1000),(2592,1080)):
            self.assertIsInstance(screen.fit(raw,size),screen.Phone)
        self.assertIsInstance(screen.fit(raw,(1640,720),inspect=True),screen.Phone)
        for size in ((1640,720),(3200,1080),(1080,2400),(1450,1440),(0,0)):
            self.assertRaises(pad.Unsafe,screen.fit,raw,size)
        self.assertRaises(pad.Unsafe,screen.fit,raw,(1500,690),inspect=True)

    def test_anchor_requires_repeat_and_right_control_changes_height(self):
        for opened in (False,True):
            b=screen.fit(device())
            im=editor(opened)
            b.tune(im)
            self.assertFalse(b.tuned)
            b.tune(im)
            self.assertTrue(b.tuned,b.unclear)
            self.assertAlmostEqual(b.l,108,delta=3)
            self.assertAlmostEqual(b.r,134,delta=3)
            b.mode='open' if opened else 'closed'
            _,y=b.point(2540,224) if opened else b.point(2688,920)
            self.assertAlmostEqual(y,184 if opened else 630,delta=3)

    def test_different_frames_cannot_authorize(self):
        b=screen.fit(device())
        b.tune(editor(right=20))
        b.tune(editor(right=78))
        self.assertFalse(b.tuned)
        b.tune(Image.new('RGB',(2800,1260)))
        self.assertFalse(b.tuned)
        self.assertIsNone(b.seen)

    def test_truncated_frame_cannot_tune(self):
        raw=device()
        raw.shot.return_value=b'\x00'*400
        self.assertRaises(pad.Unsafe,screen.fit(raw).shot,False)
        raw.play.assert_not_called()

    @patch('time.sleep')
    def test_inspect_never_sends_input(self,_):
        raw=device()
        raw.shot.return_value=editor().convert('RGBA').tobytes()
        result=phone.inspect_editor(raw)
        self.assertIn('菜单已展开',result)
        self.assertIn('UI×',result)
        for f in (raw.play,raw.hold,raw.paced):f.assert_not_called()

    def test_cancel_location(self):
        raw=device()
        raw.ask.return_value=False
        self.assertFalse(phone.confirm_location(raw))
        raw.shot.assert_not_called()
        raw.play.assert_not_called()

    def test_color_alone_cannot_confirm(self):
        b=screen.fit(device())
        im=editor()
        b.tune(im)
        b.tune(im)
        start=b.compose(im,2)
        dialog=Image.new('RGB',(1400,920),(24,24,24))
        dialog.paste((241,242,233),(440,285,952,511))
        dialog.paste((179,231,76),(767,529,928,597))
        dialog.paste((248,102,24),(450,525,640,613))
        self.assertIsNotNone(place.confirm_target(dialog))
        self.assertFalse(place.collect_prompt(dialog))
        p=Mock(far=True,b=Mock(mode='box'))
        p.state_of.return_value='other'
        p.half.return_value=dialog
        with self.assertRaisesRegex(pad.Unsafe,'收集全部'):
            place.clear_once(p,start)
        p.tap.assert_called_once()
        p.raw.assert_not_called()
        with self.assertRaisesRegex(pad.Unsafe,'未再次清空'):
            place.clear_once(p,start)
        p.tap.assert_called_once()


class DragTests(unittest.TestCase):
    def test_bottom_corner_between_parking_positions(self):
        raw,b,p=positioned()
        G=view.fixed_view(1400.,133.,19.)
        for n in (1,2):
            point=place.stock_target(p,G.tile_to_pixel,n,44-n,44-n)
            self.assertIsNotNone(point)
            p.aim(point)
            self.assertTrue(place.stock_visible(p,point,1400))
            got=b.point(*point,(1400,1690))
            gx,gy=b.map_at(*point)
            self.assertAlmostEqual(got[0]+b.lean,gx)
            self.assertAlmostEqual(got[1],gy)
        raw.hold.assert_not_called()

    def test_hidden_corner_is_rejected_without_clamping(self):
        raw,b,p=positioned()
        b.off=b.ceil
        self.assertFalse(place.stock_visible(p,(1400.,1404.7),1400))
        self.assertRaises(pad.Unsafe,b.path,['1400','1690','1400','1440','1400','1404.7'])
        raw.paced.assert_not_called()

    def test_blocked_by_overlay(self):
        _,b,p=positioned()
        b.off=360
        self.assertFalse(place.stock_visible(p,(1070.,401.),1007))

    def test_lean_limit_and_interior_position(self):
        _,b,p=positioned()
        for shift in (0,38,-43):
            b.lean=shift
            self.assertTrue(place.stock_visible(p,(1400.,760.),1007))
        b.lean=501
        self.assertFalse(place.stock_visible(p,(1400.,760.),1007))

    def test_stroke_keeps_its_initial_offset_until_lift(self):
        raw,b,p=positioned()
        p.raw('d 0 1007 1690;w 70')
        p.raw('m 0 1007 1440;w 65;m 0 1400 760;w 80')
        b.lean=-22
        p.raw('w 50;u 0')
        strokes=[tuple(map(float,c.args[0].split()[2:])) for c in raw.hold.call_args_list]
        self.assertEqual(len(strokes),3)
        self.assertEqual(strokes[0][-2:],strokes[1][:2])
        self.assertEqual(strokes[1][-2:],strokes[2][:2])
        self.assertAlmostEqual(strokes[1][-2],1436-41,delta=1.1)
        self.assertIsNone(b.held)
        self.assertIsNone(p.at)

    def test_failure_at_any_stage_ends_the_sequence(self):
        ops=('d 0 1007 1690;w 60','m 0 1100 800;w 80','w 60;u 0')
        for index in range(3):
            for code in (-1,-2,-3,-9):
                raw,b,p=positioned()
                raw.hold.side_effect=[1]*index+[code]
                with self.assertRaises(pad.Stopped):
                    for op in ops:p.raw(op)
                self.assertEqual(raw.hold.call_count,index+1)
                self.assertIsNone(b.held)
                self.assertIsNone(p.at)

    def test_no_auto_resume_after_touch(self):
        raw,b,p=positioned()
        raw.why.return_value='手势被打断'
        with self.assertRaisesRegex(pad.Stopped,'手势被打断'):
            p.settle_down()
        raw.play.assert_not_called()

    def test_batches_are_short_and_stop_after_cancel(self):
        raw,b,p=positioned()
        G=view.fixed_view(1400.,133.,19.)
        drops=[quick.drop(G,1007,3,i,16) for i in range(12,23)]
        raw.paced.side_effect=[70,-1,70]
        with patch.object(p,'guard'),self.assertRaises(pad.Stopped):
            p.many(drops)
        self.assertEqual([len(c.args[0].split(';')) for c in raw.paced.call_args_list],[4,4])

    def test_excess_bias_never_reaches_the_tray(self):
        raw,b,p=positioned()
        b.lean=500
        with patch.object(p,'guard'),self.assertRaises(pad.Unsafe):
            p.many([quick.drop(view.fixed_view(1400.,133.,19.),1007,3,17,19)])
        raw.paced.assert_not_called()


if __name__=='__main__':
    unittest.main()
