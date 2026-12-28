from droid import settle
from pad import Touched
from place import BLANK

FLOW = dict(gap=2, lift=10, carry=20, up=1440, wait=62, grab=20, pull=20, amp=6.0, tail=0, rest=None)


def words(p, items):
    f = FLOW; out = []
    for kind, pts in items:
        put = kind == "放"; wait, a, b = (f["gap"], f["lift"], f["carry"]) if put else (f["wait"], f["grab"], f["pull"])
        if put: first = [pts[0], (pts[0][0], f["up"])]
        else: (x0, y0), (x1, y1) = pts; d = max(1.0, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5); r = max(d - p.near, d / 2) / d; first = [pts[0], (x0 + (x1 - x0) * r, y0 + (y1 - y0) * r)]
        q = settle([first[-1], pts[-1]], max(.05, 1 - 15 / b) + .02, f["amp"] if put else 3.0)
        out.append(f"{wait} {a} {b} {len(first)} " + " ".join(f"{x:.1f} {y:.1f}" for x, y in [*first, *q[1:]]))
    return out


def send(p, items, why="", most=60):
    if getattr(p.b, "old", False): return p.many(items, why)
    out = words(p, items); f = FLOW; x, y = BLANK; tail = [f"{f['gap']} {f['lift']} {f['carry']} 2 {x} {y} {x} {y - 4} {x} {y} {x + 3} {y} {x} {y}"] if f["tail"] else []; head = [] if f["rest"] is None else [f"@{f['rest']}"]
    for i in range(0, len(out), most):
        sent = False
        try: p.guard(why); p.check(); sent = True; p._ok(p.b.flow(";".join(head + out[i:i+most] + tail)))
        except Touched as e: e.done = i + min(most, p.b.done() if sent else 0); raise
    if p.hit(): e = Touched(); e.done = max(0, len(out) - 1); raise e
