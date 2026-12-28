import json, os, time
import numpy as np
from PIL import Image
import digits, feel, place as P, tray
from coc_vision.schema import building_size
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
KIND = list(dict.fromkeys(n for n in tray.ORDER if n != 'wall'))

def limits():
    L = json.load(open(os.path.join(DATA, 'buildings.json'), encoding='utf-8')); L = L if isinstance(L, list) else L['buildings']; zh = {b['name_zh']: b['id'] for b in L}
    return {zh[k]: v for k, v in json.load(open(os.path.join(DATA, 'th19_max_counts.json'), encoding='utf-8'))['上限'].items()}

def solve(cells):
    cap = limits(); n, m = len(cells), len(KIND); INF = 10**6; best = [[(INF, 0)] * (n + 1) for _ in range(m + 1)]; best[0][0] = (0, 1)
    for j, kind in enumerate(KIND):
        size, most = building_size(kind), cap.get(kind, 1)
        for i in range(n + 1):
            c, ways = best[j][i]
            if c >= INF: continue
            got, k = 0, i
            while True:
                cost = c + (most - got) * 3 + (max(0, k - i - 1) * 0.1); old = best[j+1][k]
                if cost < old[0] - 1e-6: best[j+1][k] = (cost, ways)
                elif abs(cost - old[0]) < 1e-6: best[j+1][k] = (cost, old[1] + ways)
                if k == n or cells[k][0] != size or got + cells[k][1] > most: break
                got += cells[k][1]; k += 1
    end = min(range(n + 1), key=lambda i: (best[m][i][0] + (n - i) * 50)); names = [None] * n; i = end; tied = best[m][end][1] > 1
    for j in range(m, 0, -1):
        size, most = building_size(KIND[j-1]), cap.get(KIND[j-1], 1)
        for h in range(i, -1, -1):
            seg = cells[h:i]
            if any(q[0] != size for q in seg) or sum(q[1] for q in seg) > most: break
            c = best[j-1][h][0]
            if c < INF and abs(c + (most - sum(q[1] for q in seg)) * 3 + max(0, len(seg) - 1) * 0.1 - best[j][i][0]) < 1e-6:
                for t in range(h, i): names[t] = KIND[j-1]
                i = h; break
    return names, best[m][end][0], tied

def measure(p, x):
    before = p.half(); p.touch(f'd 0 {x:.0f} 1690;w 60', '量占地'); cur = (x, 1400); P.move(p, (x, 1690), cur, settle=0, wiggle=0); wide = None
    try:
        for dx in (0, 60, -60):
            q = (1400 + dx, 800); P.move(p, cur, q, settle=80); cur = q; im = p.half(); m = (P.arrow_mask(im) * (1 - P.arrow_mask(before)) > 0).astype(np.uint8); m[752:] = 0
            b = [c for c in feel.blobs(m) if abs(c[0] - (q[0] / 2)) < 60 and abs(c[1] - q[1] / 2) < 70]
            hit = [(b[i][1], b[j][0] - b[i][0]) for i in range(len(b)) for j in range(len(b)) if b[j][0] - b[i][0] > 12 and abs(b[j][1] - b[i][1]) < 3]
            if hit: low = max(h[0] for h in hit); wide = max(h[1] for h in hit if h[0] > low - 3); break
    finally:
        P.move(p, cur, P.OUTSIDE, wiggle=2); p.raw('u 0', '放回去'); time.sleep(0.25); P.deselect(p)
    return wide

def scan(p):
    num = digits.Reader(); im = tray.home(p); out = []; hall = None; first = True
    for _ in range(40):
        fresh = 0
        for x in tray.cells(im):
            if not (60 if first else 100) < x < 1300: continue
            ic = tray.icon(im, x); c = num.read(im, x) or 1
            if out and any(tray.differ(ic, q['icon']) < 13 and q['count'] == c for q in out[-9:]) and not first: continue
            w = measure(p, 2 * x); fresh += 1; hall = hall or (w if w and out and w > 1.6 * out[0]['wide'] else None)
            if hall and w and w < 0.5 * hall and out[-1]["wide"] > 0.5 * hall and len(out) > 20:
                rest = [tray.icon(im, q) for q in tray.cells(im) if x - 5 < q < 1300]; return out, rest
            out.append({'icon': ic, 'count': c, 'wide': w})
        first = False; tray.scroll(p, -1150); im = p.half()
    return out, []

def learn(p):
    cs, rest = scan(p); big = max(c['wide'] or 0 for c in cs[:12]); a = big / 2.473
    size = [max(1, min(4, round(2 * (c['wide'] / a - 0.473)))) if c['wide'] else None for c in cs]; w = next(i for i, n in enumerate(size) if n != 1)
    names, cost, tied = solve([(n, c['count']) for n, c in zip(size[w:], cs[w:])]); allnames = [f'wall_{i+1}' for i in range(w)] + names
    for i, (c, n, s) in enumerate(zip(cs, allnames, size)): print(f"  第 {i+1} 格 占地 {s} 数量 {c['count']} → {n}")
    return cs, allnames, rest, cost, tied

def save(cs, names, rest):
    np.savez_compressed(os.path.join(HERE, 'icons.npz'), icons=np.array([c['icon'] for c in cs] + rest), names=np.array([n or '?' for n in names] + ['其他'] * len(rest)))

if __name__ == '__main__':
    import pad, sys
    p = pad.Pad(); P.clear(p); p.pinch(1400, 1000, 800, 180); time.sleep(0.9); t = time.time(); cs, names, rest, cost, tied = learn(p); print(round(time.time() - t), '秒，差', round(cost, 1), '，有别的可能' if tied else '，只有一种可能')
    if '--save' in sys.argv and None not in names: save(cs, names, rest); print('图标库已更新')
    old = tray.Tray(); print('和现有图标库比：', sum(1 for c, n in zip(cs, names) if n and (n.startswith('wall') or old.names[int(np.argmin(old.compare(c['icon'])))] == n)), '/', len(cs), '一致')
