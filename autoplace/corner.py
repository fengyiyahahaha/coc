import numpy as np

EMPTY, FULL = .25, .75
WRONG = 1
FAR = 4
WAYS = 2
LIMIT = 20000


def unsure(g, foot, walls, dark, tesla):
    bit = lambda c: 1 << (c[0] * 44 + c[1])
    many = lambda m: bin(m).count('1')
    def mask(C):
        m = 0
        for c in C: m |= bit(c)
        return m
    dark = {tuple(c) for c in dark}; walls = {tuple(c) for c in walls}; D = mask(dark)
    if not D: return []
    see = {(x, y) for x in range(44) for y in range(44)} - dark
    smoke = {(k[1] + i, k[2] + j) for k in foot if k[0] == 'dark_spell_factory' for i, j in ((0, 0), (0, 1), (1, 0))}
    E = mask(c for c in see - smoke if -.5 < g[c] < EMPTY)
    O = mask(c for c in see - smoke if g[c] > FULL)
    for t in foot.values(): E &= ~mask(t)
    fixed = mask((walls - dark) | {tuple(c) for c in tesla})
    keys = list(foot) + [('wall', *c) for c in sorted(walls & dark)]
    T = [mask(foot[k]) for k in foot] + [bit(k[1:]) for k in keys[len(foot):]]
    size = [round(many(t) ** .5) for t in T]
    owned = 0
    for t in T: owned |= t
    same = {}
    for t, n in zip(T, size): same.setdefault(n, set()).add(t)
    spots = {}
    def where(n):
        if n not in spots:
            sq = sum(((1 << n) - 1) << (44 * i) for i in range(n)); L = []
            for x in range(45 - n):
                for y in range(45 - n):
                    p = sq << (44 * x + y)
                    if p & fixed or p in same[n] or n == 1 and not p & D: continue
                    v = many(p & E)
                    if v <= WRONG: L.append((x, y, p, v))
            spots[n] = L
        return spots[n]
    moves = {}
    def cand(i):
        if i not in moves:
            _, a, b = keys[i]
            moves[i] = [(p, v, (x - a, y - b) if i < len(foot) else None) for x, y, p, v in where(size[i]) if max(abs(x - a), abs(y - b)) <= FAR or not p & (owned & ~T[i])]
        return moves[i]
    dead, step = set(), [0]
    def solve(M, U):
        key = frozenset((i, p) for i, (p, _, _) in M.items())
        if key in dead: return None
        step[0] += 1
        if step[0] > LIMIT: return M
        used = {d for _, _, d in M.values() if d}; ok = lambda d: not d or d in used or len(used) < WAYS
        for i in range(len(T)):
            if i not in M and T[i] & U:
                tries = [(i, p, v, d) for p, v, d in cand(i) if not p & U and ok(d)]; break
        else:
            tries = None
            for i, (p, v, _) in M.items():
                left = T[i] & O & ~U
                if v + many(left) > WRONG:
                    hit, m = 0, left
                    for _ in range(WRONG - v + 1): hit |= m & -m; m &= m - 1
                    tries = [(j, q, w, d) for j in range(len(T)) if j not in M for q, w, d in cand(j) if q & hit and not q & U and ok(d)]; break
            if tries is None: return M
        for i, p, v, d in tries:
            r = solve({**M, i: (p, v, d)}, U | p)
            if r: return r
        dead.add(key); return None
    bad = set(); free = see - walls - {tuple(c) for c in tesla} - {c for v in foot.values() for c in v}
    for i, k in enumerate(foot):
        if any((x + a, y + b) in free and not g[x + a, y + b] < EMPTY for x, y in foot[k] for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))): bad.add(i)
    if bad: bad |= {i for i in range(len(T)) if T[i] & D}
    for i in range(len(T)):
        if i in bad: continue
        for p, v, d in cand(i):
            if (T[i] | p) & D:
                r = solve({i: (p, v, d)}, p)
                if r: bad |= set(r); break
    return [keys[i] for i in sorted(bad)]
