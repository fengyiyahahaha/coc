import os
import numpy as np
from PIL import Image
from split import Split, FAR as AWAY
W, H = 2800, 1840
LEFT, RIGHT, TRAY = 200, 2480, 1536
LIFT = 1395
WIDE = 1.68
READY = False
FAR = 180
KEY, CHAT, OPEN = (1304, 410), (20, 424), (1080, 232)
TILE, BASE = 6, 906


def fit(bridge, size=None):
    import audit
    w, h = size or real(bridge); audit.COVER.clear()
    if w > h * WIDE:
        if not READY: from pad import Unsafe; raise Unsafe("手机上自动摆阵还没做好，识别可以照常用")
        return Phone(bridge, w, h)
    return Table(bridge if (w, h) == (W, H) else Screen(bridge, w, h), bridge, w, h)


def real(bridge):
    try: w, h = (int(q) for q in str(bridge.size()).split())
    except Exception:
        b = bridge.getSystemService("window").getMaximumWindowMetrics().getBounds(); w, h = b.width(), b.height()
    return max(w, h), min(w, h)


class Screen:
    other = True
    def __init__(s, bridge, w, h): s.b, s.w, s.h, s.k = bridge, w, h, h / H; s.over = w / s.k - W; print(f"  屏幕 {w}×{h}，按高度缩放 {s.k:.4f}，比标准屏宽 {s.over:.0f}", flush=True)
    def __getattr__(s, name): return getattr(s.b, name)

    def shot(s, full):
        big = full or s.k < 1.2; raw = bytes(s.b.shot(big)); w, h = (s.w, s.h) if big else (s.w // 2, s.h // 2)
        if len(raw) != w * h * 4: return raw
        return s.compose(Image.frombuffer("RGBA", (w, h), raw, "raw", "RGBA", 0, 1).convert("RGB"), 1 if full else 2).convert("RGBA").tobytes()
    def compose(s, im, d=1):
        o = s.over / d; im = im.resize((round((W + s.over) / d), H // d), Image.BILINEAR); out = Image.new("RGB", (W // d, H // d)); put = lambda x0, x1, y0, y1, dx: out.paste(im.crop((round(x0 // d + dx), y0 // d, round(x1 // d + dx), y1 // d)), (x0 // d, y0 // d))
        put(0, LEFT, 0, TRAY, 0); put(LEFT, RIGHT, 0, TRAY, o / 2); put(RIGHT, W, 0, TRAY, o); put(0, W, TRAY, H, 0); return out

    def point(s, x, y, start=None):
        u, v = start or (x, y); tray = v >= TRAY
        if y >= TRAY or tray and abs(x - u) < 3 and y >= LIFT: dx = 0
        elif tray: dx = 0 if x < LEFT else s.over if x >= RIGHT else s.over / 2
        elif u < LEFT: dx = 0
        elif u >= RIGHT or 2138 <= u <= 2260 and 380 <= v <= 680: dx = s.over
        else: dx = s.over / 2
        return (x + dx) * s.k, y * s.k
    def path(s, v, start=None):
        p = [float(q) for q in v]; a = start or (p[0], p[1]); out = []
        for i in range(0, len(p) - 1, 2): out += ["%.1f" % q for q in s.point(p[i], p[i+1], a)]
        return out
    def strokes(s, text, head): return ";".join(one if one.startswith("@") else " ".join([*one.split()[:head], *s.path(one.split()[head:])]) for one in text.split(";"))
    held = None
    def hold(s, text, more):
        one = text.split(); s.held = s.held or (float(one[2]), float(one[3]))
        try: got = s.b.hold(" ".join([*one[:2], *s.path(one[2:], s.held)]), more)
        except Exception: s.held = None; raise
        if not more or got < 0: s.held = None
        return got
    def play(s, text): s.held = None; return s.b.play(s.strokes(text, 2))
    def paced(s, text): s.held = None; return s.b.paced(s.strokes(text, 4))
    def flow(s, text): s.held = None; return s.b.flow(s.strokes(text, 4))
    def line(s, x, y): return s.point(x, y)
    def mark(s, text):
        turn = lambda v: " ".join("%.1f" % c for i in range(0, len(v) - 1, 2) for c in s.line(float(v[i]), float(v[i+1])))
        return s.b.mark(";".join(turn(one.split()) for one in text.split(";")) if text.strip() else text)


class Phone(Split, Screen):
    HIGH = 190
    lean = None
    tilt = 0.0
    def hold(s, text, more):
        if s.held is None: s.on and s.ensure(); s.tilt = s.lean or 0
        return super().hold(text, more)
    GUESS = 1.2; far = True; up = 70
    def __init__(s, bridge, w, h):
        s.b, s.w, s.h = bridge, w, h; s.l = s.r = s.t = s.d = s.c = 0; s.tuned = False; s.mode = "other"; s.pop = False; s.seen = None; s.unclear = s.asked = ""; s.scale(s.GUESS); s.plain(); f = h / 1080; s.band, s.hand = (5 * f, 795 * f), (14 * f, 845 * f)
        print(f"  手机 {w}×{h}，按钮先当 {s.z:.2f} 倍，地图 {s.m:.4f}", flush=True)
    def mid(s): return .4537 * s.h
    def plain(s): s.m = s.w / W; s.cx = s.w / 2; s.off = 760 - s.mid() / s.m
    def scale(s, z): s.z = z; s.k = s.h / H * z; s.tall = s.h / s.k; s.wide = s.w / s.k; s.cut = H - s.tall; s.over = s.wide - W

    def small(s, im): return im.resize((round(s.wide / 2), round(s.tall / 2)), Image.BILINEAR)
    @staticmethod
    def find(g, name, at, x0, x1):
        import view
        t = np.asarray(Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nav", name + ".png")).convert("L"), dtype=np.float32); y0 = max(0, round(at) - 12); x0 = max(0, x0); b = g[y0:round(at) + t.shape[0] + 12, x0:min(g.shape[1], x1 + t.shape[1])]
        if b.shape[0] < t.shape[0] or b.shape[1] < t.shape[1]: return -1.0, 0, 99
        q, i, j = view._ncc(b, t); return q, x0 + int(i), y0 + int(j) - round(at)
    def key(s, im, z):
        s.scale(z); g = np.asarray(s.small(im).convert("L"), dtype=np.float32); edge = g.shape[1] - (W // 2 - KEY[0]); q, x, dy = s.find(g, "key", KEY[1] - s.cut / 4, edge - FAR, edge + 2); return q, edge - x, dy, x, g
    def tune(s, im):
        z = s.z; q, r, dy, x, g = s.key(im, z)
        if q < .93:
            best = max((s.key(im, y)[:1] + (y,) for y in np.arange(.96, 1.45, .02)), key=lambda p: p[0]); z = best[1]
            if best[0] >= .8: z = max((s.key(im, y)[:1] + (y,) for y in np.arange(z - .015, z + .016, .005)), key=lambda p: p[0])[1]
            q, r, dy, x, g = s.key(im, z)
        a = np.asarray(s.small(im), dtype=np.int16); up = round(s.cut / 2); blue = (a[..., 2] > 140) & (a[..., 2] > a[..., 0] + 15); xs = np.flatnonzero(blue[780 - up:890 - up].mean(0) > .5)
        full = "" if len(xs) else "点“移除全部”，再收起菜单"
        if q < .85 or abs(dy) > 3:
            s.scale(s.GUESS); g = np.asarray(s.small(im).convert("L"), dtype=np.float32); e = g.shape[1] - (W // 2 - OPEN[0]); o, i, _ = s.find(g, "open", OPEN[1], e - FAR, e + 2); on = o > .8
            if on and np.percentile(g[OPEN[1]:OPEN[1] + 112, i:i + 42], 90) < 200: return s.no("画面压暗了，多半有弹窗")
            return s.no("菜单开着" if on else f"没看到收着的扳手键 {q:.2f} {dy}", (full or "收起右边的菜单") if on else "")
        if np.percentile(g[KEY[1] - up // 2:KEY[1] - up // 2 + 100, x:x + 80], 96) < 215: return s.no("画面压暗了，多半有弹窗")
        if full: return s.no("建筑栏是空的", full)
        t = int(xs[0]) - TILE; q, x, dy = s.find(g, "chat", CHAT[1] - s.cut / 4, CHAT[0] - 2, CHAT[0] + FAR); l = x - CHAT[0] if q > .8 and abs(dy) <= 3 else None
        ok = [k for k in ((l,) if l is not None else (0, r)) if abs(t - k) <= 3]
        if not ok and abs(t) > 2: return s.no(f"建筑栏不在开头，或者没认准：栏 {t}，左边按钮 {l}，右边 {r}", "把建筑栏拖到最左边")
        rows = np.flatnonzero(blue[-220:, xs[0]:xs[0] + 130].mean(1) > .4)
        if not len(rows): return s.no("建筑栏太暗，多半有弹窗")
        d = BASE - 700 - int(rows[-1])
        if not -3 <= d <= 60: return s.no(f"建筑栏的高度不对：{d}")
        d, off = s.level(s.small(im), t, d)
        if off > 24: return s.no(f"建筑栏里的图标都不认识 {off:.0f}", "点“移除全部”，再收起菜单")
        dark = np.flatnonzero(a[140:].max((0, 2)) > 8); c = (int(dark[0]) - (a.shape[1] - 1 - int(dark[-1]))) / 2
        new = (round(z, 3), *(2 * (0 if abs(v) <= 1 else v) for v in (t if l is None else l, r, t, d, c)))
        if new != s.seen: s.seen = new; return s.no("再看一张")
        _, s.l, s.r, s.t, s.d, s.c = new; s.tuned = True; s.band, s.hand = (s.band[0], s.tip_at(0, 1444)[1] - 6), (s.hand[0], s.low(0, TRAY)[1] - 20); print(f"  手机：按钮 {s.z:.3f} 倍，左边让 {s.l}，右边让 {s.r}，建筑栏右移 {s.t}、抬高 {s.d}，正中偏 {s.c:.0f}", flush=True)
    def level(s, im, t, d):
        import tray
        lib = tray.Tray(); h = im.height; score = lambda k: s.match(lib, tray, im.crop((t, h - 148 - k, t + W // 2, h - k))); best = None
        for k in ([0] if abs(d) <= 3 else []) + [d, d - 1, d + 1, d - 2, d + 2]:
            q = score(k); best = min(best or (q, k), (q, k))
            if q < 12: break
        return best[1], best[0]
    @staticmethod
    def match(lib, tray, low):
        full = Image.new("RGB", (W // 2, H // 2)); full.paste(low, (0, H // 2 - 148)); xs = tray.cells(full)[:8]
        return float(np.median([np.min(lib.compare(tray.icon(full, x))) for x in xs])) if xs else 99.0
    def no(s, why, words=""):
        s.scale(s.GUESS)
        if why != s.unclear: s.unclear = why; print(f"  手机画面还没认齐：{why}", flush=True)
        if words and words != s.asked: s.asked = words; s.b.say(words)
    @property
    def hint(s): return s.asked or "请打开阵型编辑画面"
    @property
    def stuck(s): return "" if s.tuned else f"手机画面没认齐（{s.unclear}），请截一张编辑画面发给作者"

    def low(s, x, y): return (x + s.t) * s.k, (y - s.cut - s.d) * s.k
    def key_at(s, x, y): return (x + s.over - s.r) * s.k, (y - s.cut / 2) * s.k
    def menu_at(s, x, y): return (x + s.over - s.r) * s.k, y * s.k
    def box_at(s, x, y): return (x + s.over / 2 + s.c) * s.k, (y - s.cut / 2) * s.k
    def tip_at(s, x, y): return (x + s.over / 2 + s.c) * s.k, (y - s.cut - s.d) * s.k
    def side_at(s, x, y): return (x + s.l) * s.k, (y - s.cut / 2) * s.k
    def screens(s):
        box = lambda at, x0, y0, x1, y1: (*at(x0, y0), *at(x1, y1)); top = (0, 0, .42 * s.w, .13 * s.h) if s.far else box(s.box_at, 0, 0, 1460, 94)
        return [top, box(s.side_at, 0, 800, 270, 1036), box(s.low, -9999, TRAY - 6, 9999, 2400), box(s.tip_at, 1100, 1436, 1700, TRAY), box(s.menu_at, 2100, 0, 3400, 1190) if s.mode == "open" else box(s.key_at, 2590, 806, 3400, 1034)]
    def tip_box(s): return (*s.tip_at(1100, 1436), *s.tip_at(1700, 1512))
    def menu_box(s): return (*s.menu_at(2100, 0), *s.menu_at(3400, 1190))
    def save_box(s): return (*s.menu_at(2290, 850), *s.menu_at(3400, 1180))
    def shut(s, im):
        from pad import Base
        half = Image.new("RGB", (W // 2, H // 2)); half.paste(s.piece(im, s.key_at, (RIGHT, 780, W, 1060), 2), (RIGHT // 2, 390)); return Base.state_of(half) == "closed"
    def panel(s): return (*s.tip_at(990, 1235), *s.tip_at(1810, 1520))

    def shot(s, full):
        raw = bytes(s.b.shot(True))
        if len(raw) != s.w * s.h * 4: return raw
        im = s.eye = Image.frombuffer("RGBA", (s.w, s.h), raw, "raw", "RGBA", 0, 1).convert("RGB")
        if not s.tuned:
            try: s.tune(im)
            except Exception as e: s.no(f"量边距时出错 {type(e).__name__}：{e}")
        if s.on and not s.sure: s.find_again(im)
        keep = (dict((k, v.copy()) for k, v in s.world.items()), s.murk.copy()) if s.on and not s.sure else None
        out = s.compose(im, 1 if full and not s.on else 2)
        if keep: s.world, s.murk = keep
        if s.on and full: im = s.sweep(); out = s.compose(im, 1, laid=s.far)
        if not s.tuned: out.paste((128, 128, 128), tuple(q // (1 if full else 2) for q in (RIGHT, 800, W, 1180)))
        return out.convert("RGBA").tobytes()
    def piece(s, im, at, box, d):
        x0, y0 = at(box[0], box[1]); x1, y1 = at(box[2], box[3]); w, h = (box[2] - box[0]) // d, (box[3] - box[1]) // d; fx, fy = (x1 - x0) / w, (y1 - y0) / h
        a, b, c, e = max(0, int(np.ceil(-x0 / fx - 1e-6))), max(0, int(np.ceil(-y0 / fy - 1e-6))), min(w, int((im.width - x0) / fx + 1e-6)), min(h, int((im.height - y0) / fy + 1e-6))
        if (a, b, c, e) == (0, 0, w, h): return im.resize((w, h), Image.BILINEAR, (max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)))
        out = Image.new("RGB", (w, h), (90, 90, 90))
        if c > a and e > b: out.paste(im.resize((c - a, e - b), Image.BILINEAR, (max(0, x0 + a * fx), max(0, y0 + b * fy), min(im.width, x0 + c * fx), min(im.height, y0 + e * fy))), (a, b))
        return out
    def compose(s, im, d=1, laid=False):
        from pad import Base
        from place import asks
        from nav import find
        if s.on:
            old = {k: v.copy() for k, v in s.world.items() if k == d}; was = s.mode; laid or s.keep(im, d, s.menu_at(2100, 0)[0] if was == "open" else 1e9); out = s.world[d].copy()
        else: out = Image.new("RGB", (W // d, H // d), (90, 90, 90))
        put = lambda at, *box: out.paste(s.piece(im, at, box, d), (box[0] // d, box[1] // d)); half = lambda: out if d == 2 else out.resize((W // 2, H // 2), Image.BILINEAR)
        top, bot = max(0, round(s.off)), min(TRAY, round(s.off + (s.h - (H - TRAY + s.d) * s.k) / s.m)); s.on or put(s.map_at, 0, top, W, bot); put(s.low, 0, TRAY, W, H); put(s.tip_at, 1080, 1430, 1720, TRAY); s.mode, s.pop = "other", False
        put(s.menu_at, RIGHT, 0, W, 1180)
        if Base.state_of(half()) == "open":
            s.mode = "open"
            if s.on and was != "open" and d in old: s.world[d] = old[d]; s.keep(im, d, s.menu_at(2100, 0)[0]); put(s.menu_at, 2100, 0, RIGHT, 1190)
            return out
        out.paste(s.world[d].crop((RIGHT // d, 0, W // d, 1180 // d)) if s.on else s.piece(im, s.map_at, (RIGHT, top, W, min(bot, 1180)), d), (RIGHT // d, 0 if s.on else top // d)); put(s.key_at, RIGHT, 780, W, 1060); s.mode = "closed" if Base.state_of(half()) == "closed" else "other"
        if s.on and d in old and (s.mode == "other" or s.b.touched()): s.world[d] = old[d]
        keep = out.copy(); put(s.box_at, 880, 560, 1920, 1300)
        if asks(half()):
            s.mode = "box"
            if s.on and d in old: s.world[d] = old[d]
            return out
        out.paste(keep); put(s.tip_at, 1100, 1220, 2000, 1430)
        if find(half(), "remove", (560, 610, 1000, 750))[0] > .8: s.pop = True; return out
        out.paste(keep); return out

    def where(s, x, y, start=None):
        u, v = start or (x, y)
        if y >= TRAY: return "tray"
        if v >= TRAY: return "lift" if abs(x - u) < 3 and y >= LIFT else "map"
        if s.mode == "box": return "box"
        if s.mode == "open" and (u >= RIGHT or 2138 <= u <= 2260 and 380 <= v <= 680): return "menu"
        if u >= RIGHT: return "key"
        if s.pop and start and 1100 <= u <= 2000 and 1220 <= v <= 1500: return "tip"
        return "map"
    def point(s, x, y, start=None):
        at = s.where(x, y, start)
        if at == "tray": return s.low(x, y - s.up * max(0, min(1, (y - 1600) / 90)))
        if at == "lift": return s.low(x, y - s.HIGH * max(0, min(1, (TRAY - y) / 96)))
        if at != "map": return {"box": s.box_at, "menu": s.menu_at, "key": s.key_at, "tip": s.tip_at}[at](x, y)
        X, Y = s.map_at(x, y); lean = (s.lean or 0 if s.held is None else s.tilt) if start and start[1] >= TRAY else 0
        if s.on and start and start[1] >= TRAY: Y = min(Y, s.hand[1])
        if s.on and s.outside(x, y, AWAY) and not (s.hand[0] < Y < s.hand[1] and 8 < X < s.w - 8 and s.free(X, Y)): X, Y = s.blank(x < 1400); return max(8.0, X - lean), Y
        X = max(8.0, X - lean) if lean else X
        return (X, Y) if s.on else (X, max(4.0, min(Y, s.hand[1])))
    def lowest(s): return s.hand[1] / s.m + s.off
    def reaches(s, x, y): return s.hand[0] <= s.map_at(x, y)[1] <= s.hand[1]
    def mark(s, text):
        if not s.on or not text.strip(): return s.b.mark(";".join(" ".join("%.1f" % c for i in (0, 2) for c in s.map_at(*map(float, one.split()[i:i+2]))) for one in text.split(";")) if text.strip() else text)
        L = [[float(q) for q in one.split()] for one in text.split(";")]; T, E = s.ends(); see = lambda off, v: all(s.hand[0] < (y - off) * s.m < s.hand[1] for y in v[1::2])
        best = max(np.linspace(T, E, 13), key=lambda off: (sum(see(off, v) for v in L), -abs(off - (T + E) / 2))); s.go(best) if sum(see(best, v) for v in L) > sum(see(s.off, v) for v in L) else None
        return s.b.mark(";".join(" ".join("%.1f" % c for i in (0, 2) for c in s.map_at(*v[i:i+2])) for v in L if see(s.off, v)))


class Small(Phone):
    far = False; up = HIGH = 0; tuned = True
    def __init__(s, bridge, w, h):
        s.b, s.w, s.h = bridge, w, h; s.l = s.r = s.t = s.d = s.c = 0; s.mode = "closed"; s.pop = False; s.unclear = s.asked = ""; s.scale(1.0); s.plain(); s.band, s.hand = (95 * s.k, 1526 * s.k), (95 * s.k, 1512 * s.k)
    def mid(s): return 760 * s.k
    def plain(s): s.m = s.k; s.cx = s.w / 2; s.off = 0.0


class Table:
    def __init__(s, plain, bridge, w, h): s.at = s.plain = plain; s.raw, s.w, s.h = bridge, w, h
    def __getattr__(s, name):
        if name in ("at", "plain", "raw", "w", "h"): raise AttributeError(name)
        return getattr(s.at, name)
    def middle(s, o, a, d): return Small(s.raw, s.w, s.h).middle(o, a, d)
    def split(s, o, a):
        q = Small(s.raw, s.w, s.h); got = q.split(o, a); s.at = q; return got
    def play(s, text):
        r = s.at.play(text)
        if s.at is not s.plain and not s.at.on: s.at = s.plain
        return r
