import time
import numpy as np
from PIL import Image
from pad import Base, Stopped, Touched, Unsafe, W, H, W2, H2

MOST = 19
MANY = 24


def settle(pts, share, amp=3.0):
    L = sum(((b[0]-a[0])**2 + (b[1]-a[1])**2) ** .5 for a, b in zip(pts, pts[1:])); x, y = pts[-1]
    share = min(share, 0.8)
    if share <= 0.05 or L < 1: return pts if L >= 1 else [pts[0], (pts[0][0] + 1, pts[0][1])]
    k = max(2, int(L * share / (1 - share) / amp)); return pts + [(x + (amp if i % 2 == 0 else 0), y) for i in range(k)] + [(x, y)]

def tidy(track):
    t0, t1 = track[0][0], track[-1][0]; x, y = track[-1][1:]; k = len(track) - 1
    while k > 0 and abs(track[k-1][1] - x) <= 4 and abs(track[k-1][2] - y) <= 4: k -= 1
    pts = [q[1:] for q in track[:k]] + [(x, y)]; rest = t1 - track[k][0]
    return pts, rest / max(1, t1 - t0) if k and rest > 20 else 0.0

def strokes(ops):
    t, live, out = 0, {}, []
    for op in ops.split(";"):
        p = op.split()
        if not p: continue
        if p[0] == "w": t += int(p[1])
        elif p[0] == "d": live[p[1]] = [(t, float(p[2]), float(p[3]))]
        elif p[0] == "m":
            for i in range(1, len(p) - 2, 3): live.setdefault(p[i], []).append((t, float(p[i+1]), float(p[i+2])))
        elif p[0] == "u":
            k = live.pop(p[1]); k.append((max(t, k[0][0] + 10), *k[-1][1:])); pts, share = tidy(k); out.append((k[0][0], k[-1][0], settle(pts, share)))
    return sorted(out, key=lambda q: q[0]), live, t

def text(items):
    return ";".join(f"{int(a)} {int(max(b, a + 1))} " + " ".join(f"{x:.1f} {y:.1f}" for x, y in pts) for a, b, pts in items)


def blocks(im):
    return np.asarray(im.convert("L").crop((260, 100, 1140, 760)), dtype=np.float32).reshape(33, 20, 44, 20).mean((1, 3))


def idle(im):
    from nav import find
    return find(im, "idle", (500, 700, 900, 772))[0] >= 0.6
def holding(im):
    from nav import find; from place import arrow_mask
    return not idle(im) and int(arrow_mask(im)[100:650, 260:1140].sum()) >= 30 and find(im, "remove", (300, 600, 1100, 760))[0] < 0.8


class Droid(Base):
    FRESH = 2.5
    knows_idle = False
    def see_idle(self, im): self.knows_idle = self.knows_idle or idle(im)

    def __init__(self, bridge):
        super().__init__(); self.b = bridge; self.at = None; self.near = 30
        self.gap, self.lift, self.carry, self.wait, self.grab, self.pull, self.share = 0, 30, 30, 60, 40, 40, .5

    def tell(self, text): self.words = text; self.b.say(text)
    def halt(self):
        if self.b.stopped():
            raise Stopped(self.b.why() or "操作已中断，系统未提供原因")
    def check(self):
        self.halt()
        if self.b.touched(): raise Touched()
    def hit(self): return self.b.touched()
    def guard(self, why, allow=("closed",), at=()):
        self.check()
        try: super().guard(why, allow, at)
        except Unsafe: self.check(); raise
    def settle_down(self, edit=True, again=True):
        if self.far:
            self.at = None
            raise Stopped((self.b.why() or "手机手势中断") + "，未自动重摆，未完成勿保存")
        print("  被碰了，先停手：", self.b.why(), flush=True); self.at = None; self.only = None if getattr(self, "only", False) is not False else False; words = "你碰了屏幕，3 秒没动静就接着摆"; self.b.say(words); t = time.time(); left = box = False; held = 0; away = 0; before = None; still = time.time(); from place import asks; from nav import page
        gone = False
        while True:
            self.halt()
            if not edit: here = True; time.sleep(0.2)
            else:
                im = self.half(); now = blocks(im); still = time.time() if before is not None and int((np.abs(now - before) > 12).sum()) >= 60 else still
                if self.knows_idle and self.state_of(im) == "closed" and holding(im): held = held or time.time(); still = time.time() if time.time() - held < 20 else still
                else: held = 0
                before = now; box = asks(im); here = box or self.state_of(im) in ("closed", "open"); away = 0 if here else away + 1; left = left or away >= 2 or away == 1 and page(im) in ("home", "village", "war"); self.gone = left
            new = "你碰了屏幕，3 秒没动静就接着摆" if here else "回到编辑画面，我就接着摆"
            if new != words: words = new; self.b.say(words)
            if here and self.b.quiet() >= 3000 and time.time() - still >= 3:
                if left: self.only = False
                if left and again:
                    self.away = True
                    if not self.b.ask("刚才离开过，会清空这个位置重摆", "重摆"): raise Stopped("你点了停止")
                    gone, left, away, before, box, still, t = True, False, 0, None, False, time.time(), time.time(); continue
                if self.b.calm(3000): break
            if time.time() - t > 300: raise Stopped("等了五分钟，没回到编辑画面")
        left = left or gone; self.last = (0.0, None); self.owed = True; self.gone = False; self.disturbed = getattr(self, "disturbed", 0) + (1 if edit else 0); self.away = getattr(self, "away", False) or left
        if box: self.b.play("0 60 1098 1143 1099 1143"); time.sleep(0.8)
        print(f"  等了 {time.time()-t:.1f} 秒，接着来", "离开过编辑画面" if left else "", flush=True); self.b.say(getattr(self, "words", "接着摆")); return left
    def _image(self, full):
        t = time.time(); n = 0
        while n < 4 or time.time() - t < 6:
            self.halt(); b = bytes(self.b.shot(full)); w, h = (W, H) if full else (W2, H2); n += 1
            if self.far: self.halt()
            if len(b) == w * h * 4: return Image.frombuffer("RGBA", (w, h), b, "raw", "RGBA", 0, 1).convert("RGB")
            print(f"  第 {n} 次没截到图，代号 {b[0] if len(b) else '空'}", flush=True)
            if len(b) and b[0] in (97, 99) and n >= 2: break
            time.sleep(0.2)
        raise Unsafe("系统没给截图")
    def half(self):
        im = self._image(False); self.last = (time.time(), im)
        if self.owed and self.state_of(im) == "open": self.owed = False
        return im
    def alive(self):
        see = lambda im: self.b.stir() if getattr(self.b, "on", False) else blocks(im)
        im = self.half(); a = see(im); run = 0
        for _ in range(8):
            ok = self.state_of(im) == "closed"; im = self.half(); b = see(im); run = run + 1 if ok and self.state_of(im) == "closed" and np.abs(a - b).max() > 0.5 else 0; a = b
            if run >= 3: return True
        return False
    def shot(self): return self._image(True)

    def _ok(self, r):
        if r == -9: raise Stopped(self.b.why() or "手势中断（-9），系统未提供原因")
        if self.far and r < 0:
            raise Stopped((self.b.why() or f"手机手势失败（{r}）") + "，未完成勿保存")
        if r == -1: raise Touched()
        if r < 0: raise Unsafe(f"系统没有执行手势（{r}）")
        return True
    def play(self, items):
        for i in range(0, len(items), MOST):
            part = items[i:i+MOST]; z = part[0][0]; self.check(); self._ok(self.b.play(text([(a - z, b - z, p) for a, b, p in part])))
    def raw(self, ops, why=""):
        done, live, t = strokes(ops) if self.at is None else ([], None, 0)
        if self.at is None and not live: self.play(done); return True
        p = [q.split() for q in ops.split(";") if q.strip()]; track = [(0, *self.at)] if self.at else []; t = 0; up = False
        for q in p:
            if q[0] == "w": t += int(q[1])
            elif q[0] in "dm": track.append((t, float(q[2]), float(q[3])))
            elif q[0] == "u": up = True
        t = max(t, 16); track.append((t, *track[-1][1:])); pts, share = tidy(track); self.check()
        if self.at and tuple(pts[0]) != self.at: pts = [self.at, *pts]
        q = settle(pts, share); self.at = None if up else tuple(round(v, 1) for v in q[-1])
        try: return self._ok(self.b.hold(text([(0, t, q)]), not up))
        except Exception: self.at = None; raise
    def many(self, items, why=""):
        out = []
        for kind, pts in items:
            (x0, y0), (x1, y1) = pts[-2:]; d = max(1.0, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5); at = lambda r: (x0 + (x1 - x0) * r / d, y0 + (y1 - y0) * r / d)
            near = min(self.near, d / 2); first = [*pts[:-1], at(d - near)]
            wait, a, b = (self.gap, self.lift, self.carry) if kind == "放" else (self.wait, self.grab, self.pull)
            q = settle([first[-1], pts[-1]], self.share); out.append(f"{wait} {a} {b} {len(first)} " + " ".join(f"{x:.1f} {y:.1f}" for x, y in [*first, *q[1:]]))
        batch = 4 if self.far else MANY
        for i in range(0, len(out), batch):
            sent = False
            try: self.guard(why); self.check(); sent = True; self._ok(self.b.paced(";".join(out[i:i+batch])))
            except Touched as e: e.done = i + (self.b.done() if sent else 0); raise
        if self.hit(): e = Touched(); e.done = len(out); raise e
    @property
    def far(self): return getattr(self.b, "far", False) is True
    def split(self, o, a):
        go = getattr(self.b, "split", None)
        if go is None: return None
        self.check(); got = go(o, a); self.last = (0.0, None); return got
    def save_key(self, x, y):
        near = getattr(self.b, "near_save", None) if getattr(self.b, "on", False) else None; return super().save_key(x, y) or near is not None and near(x, y)
    def stayed(self, im, G): return self.b.stay_or_back() if getattr(self.b, "on", False) else super().stayed(im, G)
    def buttons(self): return self.b.buttons() if getattr(self.b, "on", False) else None
    @property
    def halved(self): return bool(getattr(self.b, "on", False))
    def side(self, pts): return self.b.side(pts) if self.halved else 0
    def lowest(self): return self.b.lowest() if self.far else super().lowest()
    def reaches(self, x, y): return self.b.reaches(x, y) if self.far else super().reaches(x, y)
    def sees(self, x, y): return self.b.sees(x, y) if self.halved else True
    def presses(self, x, y): return self.b.presses(x, y) if self.halved else True
    def turn(self, k):
        if self.halved: self.check(); self.b.turn(k); self.last = (0.0, None)
    def recentre(self): self.check(); self.b.recentre(); self.last = (0.0, None)
    def middle(self, o, a, d): self.check(); self._ok(self.b.middle(o, a, d)); self.last = (0.0, None)
    def astray(self):
        if not getattr(self.b, "on", False): return False
        self.b.ensure(); return self.b.look_again() is not True
    def aim(self, *pts):
        go = getattr(self.b, "aim", None)
        if go is not None: self.check(); go(*pts); self.last = (0.0, None) if getattr(self.b, "on", False) else self.last
    def eye(self, full=False):
        for _ in range(4):
            self.halt(); b = bytes(getattr(self.b, "look", self.b.shot)(full)); w, h = (W, H) if full else (W2, H2)
            if len(b) == w * h * 4:
                im = Image.frombuffer("RGBA", (w, h), b, "raw", "RGBA", 0, 1).convert("RGB")
                if not full: self.last = (time.time(), im)
                if self.owed and not full and self.state_of(im) == "open": self.owed = False
                return im
            time.sleep(0.1)
        raise Unsafe("系统没给截图")
    def slower(self): self.gap, self.lift, self.carry, self.wait, self.grab, self.pull = 40, 50, 130, 150, 40, 200
