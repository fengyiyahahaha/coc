from coc_vision.schema import building_size
from holes import HIDDEN, holes


def cells_at(size, tx, ty): return {(tx + i, ty + j) for i in range(size) for j in range(size)}

def covers(hole, size, tx, ty):
    return all(tx - 1 <= x <= tx + size and ty - 1 <= y <= ty + size for x, y in hole)

def spots(hole, size, taken):
    xs, ys = [x for x, _ in hole], [y for _, y in hole]
    return [(tx, ty) for tx in range(max(xs) - size, min(xs) + 2) for ty in range(max(ys) - size, min(ys) + 2)
            if 0 <= tx <= 44 - size and 0 <= ty <= 44 - size and covers(hole, size, tx, ty) and not cells_at(size, tx, ty) & taken]

def mirrors(walls):
    W = set(walls); best = max(((lambda x, y, n=1: (y, x)), (lambda x, y, n=1: (44 - n - y, 44 - n - x))), key=lambda m: sum(m(*c) in W for c in W))
    return best if W and sum(best(*c) in W for c in W) / len(W) >= 0.9 else None

def fill(buildings, walls, missing, walls_left):
    B, W, more_b, more_w, left = list(buildings), set(walls), [], [], {k: v for k, v in missing.items() if v > 0 and k != HIDDEN}
    m = mirrors(W)
    while True:
        taken = W | {c for t, x, y in B for c in cells_at(building_size(t), x, y)}; H = holes(taken - {c for t, x, y in B if t == HIDDEN for c in cells_at(2, x, y)}); did = False
        for h in H:
            fits = {}
            for t, n in left.items():
                if n > 0:
                    for p in spots(h, building_size(t), taken): fits.setdefault((building_size(t), p), []).append(t)
            if m:
                P = {(x, y, building_size(t)) for t, x, y in B}; ok = lambda size, p: m(*p, size) == p or (*m(*p, size), size) in P; fits = {k: v for k, v in fits.items() if ok(*k)}
            wall = [p for p in spots(h, 1, taken) if walls_left > 0 and (not m or m(*p) == p or m(*p) in W)]
            if len(fits) == 1 and len(next(iter(fits.values()))) == 1 and (len(h) > 3 or not wall):
                (size, p), (t,) = next(iter(fits.items())); B.append((t, *p)); more_b.append((t, *p)); left[t] -= 1; did = True; break
            if not fits and len(wall) == 1: W.add(wall[0]); more_w.append(wall[0]); walls_left -= 1; did = True; break
        if not did: return more_b, more_w, H

def sure(hole, left, taken):
    out = [(t, *p) for t, n in left.items() if n > 0 and t != HIDDEN for p in spots(hole, 1 if t == "wall" else building_size(t), taken)]
    return out[0] if len(out) == 1 else None
