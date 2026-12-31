"""Phone camera. Work in physical display pixels until the two views share a grid."""
import numpy as np
from PIL import Image
from split import A, LOW, NEED, TOP


def diamond(im):
    """Fit the four diagonals of an empty field. The two tips need not be visible."""
    scale = im.width / 700
    height = round(im.height / scale)
    r, g, b = np.asarray(im.resize((700, height), Image.BILINEAR), dtype=np.int16).transpose(2, 0, 1)
    grass = (g > 118) & (r > g) & (r - g < 51) & (g - b > 35) & (b > 40)
    if grass[round(.33*height):round(.59*height), 272:428].mean() < .92:
        return None
    # A contiguous strip keeps embers and isolated UI pixels out of the contour.
    count = np.cumsum(np.pad(grass, ((0, 0), (1, 0))), axis=1)
    runs = count[:, 10:] - count[:, :-10] >= 9
    left = runs.argmax(axis=1)
    right = 700 - runs[:, ::-1].argmax(axis=1)
    y = np.arange(height) + .5

    def intercept(edge, sign, upper):
        idx = (y >= (.15 if upper else .48)*height) & (y <= (.47 if upper else .73)*height)
        values = (edge + sign*y/.75)[idx & runs.any(axis=1)]
        if len(values) < 14:
            return None
        values.sort()
        end = np.searchsorted(values, values + 6)
        i = int((end - np.arange(len(values))).argmax())
        if end[i] - i < .095*height:
            return None
        return float(np.median(values[i:end[i]]))

    ul, ur = intercept(left, 1, True), intercept(right, -1, True)
    ll, lr = intercept(left, -1, False), intercept(right, 1, False)
    if None in (ul, ur, ll, lr) or abs((ul-ll) - (lr-ur)) > 6:
        return None
    cx, cy = (ul + ur + ll + lr)/4, (ul - ll + lr - ur)*.75/4
    pitch = (ur + lr - ul - ll)/176
    if not (290 < cx < 410 and .29*height < cy < .62*height and 4.3 < pitch < 7.7):
        return None
    return cx*scale, cy*scale, pitch*scale


def grid(s, half):
    """Refine the empty-field estimate with the original tablet tile fitter."""
    import view
    guess = diamond(s.eye)
    if guess is None:
        raise view.Lost("四条斜边没有同时看清")
    cx, cy, a = guess
    x, y = s.back(cx, cy)
    a /= s.m
    try:
        fit = view.lock_to_tiles(half, view.fixed_view(x/2, (y-33*a)/2, a/2), 'checker')
        ox, oy, pitch = (2*float(q) for q in view.to_fixed_view(fit.projection))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
        raise view.Lost("中心地砖看不清") from e
    if not (fit.residual <= .06 and abs(ox-x) < 12 and abs(oy+33*pitch-y) < 12 and abs(pitch-a) < .35):
        raise view.Lost("地砖与四条边对不齐")
    return ox, oy, pitch


def locate(p, cellx, template=None):
    import edges, feel, view
    s = p.b
    phase(s, '定位地图中心')
    if not cellx:
        raise view.Lost('底栏没有可用于校准的三格建筑')
    if template:
        half = p.half()
        view.now.update(template[1])
        G = view.grid(half, corners=False)
        last = (*map(float, G.tile_to_pixel(0, 0)), float(view.now['a']))
    else:
        first = grid(s, p.half())
        half = p.half()
        last = grid(s, half)
        if any(abs(a-b) > tol for a, b, tol in zip(first, last, (4, 5, .12))):
            raise view.Lost('手机画面还在移动')
    if s.mode != 'closed':
        raise view.Lost('手机校准时右侧菜单未收起')
    G = view.adopt(half, *last)
    s.trace['中心初测'] = [round(float(k), 2) for k in (*s.map_at(*G.tile_to_pixel(22, 22)), s.m*last[2])]
    print('  手机定位，中心与半格宽', s.trace['中心初测'], flush=True)
    G = view.pull(p, G)
    phase(s, '核对拖动偏移和四边')
    feel.try_lean(p, G, cellx)
    if edges.check(p, G, cellx) != (0, 0):
        s.lean = None
        raise view.Lost('四边预览未通过')
    s.trace['定位'] = '场景模板、八点外圈' if template else '斜边、地砖、八点外圈'
    return G


def phase(s, label):
    s.trace['阶段'] = label
    s.b.say('手机 · ' + label)
    print('  手机', label, flush=True)


def system_areas(s):
    read = getattr(s.b, 'blockedAreas', None)
    raw = str(read()) if read else ''
    if s.b.stopped():
        s.check(-9)
    try:
        zones = [tuple(map(int, part.split())) for part in raw.split(';') if part]
    except ValueError as e:
        raise s.lost('无法读取系统手势区') from e
    if any(len(q) != 4 for q in zones):
        raise s.lost('无法核对系统手势区')
    s.trace['系统避让区'] = zones
    # The upper tip moves almost vertically around screen centre. A top inset
    # must shift the camera as well as block touches. Side cutouts stay local.
    top = max((b for l,t,r,b in zones if t <= 0 < b < s.h and
               l < .65*s.w and r > .35*s.w), default=0)
    if top > s.band[0]:
        if s.band[1] - top < .35*s.h:
            raise s.lost('顶部系统区域过大，请收起系统栏后全屏重试')
        # Never shrink the exclusion during one run if a system bar flickers.
        s.band = top, s.band[1]
        s.hand = max(s.hand[0], top + 8), s.hand[1]
    s.trace['地图可用纵区间'] = [round(float(v), 1) for v in s.band]


def lane(s, left, move, across=0.):
    """Choose a straight pan in the scenery. Test its whole swept rectangle including jitter."""
    padding = max(12., .014*s.h)
    boxes = s.screens()
    x0 = max(.065*s.w, s.l*s.k + padding) - min(across, 0.)
    x1 = s.w - max(.065*s.w, s.r*s.k + padding) - max(across, 0.)
    y0 = max(.058*s.h, s.hand[0]+padding) - min(move, 0.)
    y1 = min(s.hand[1]-padding, s.band[1]) - max(move, 0.)
    if y0 > y1 or x0 > x1:
        return None
    x = np.linspace(x0 if left else x1, .40*s.w if left else .60*s.w, 31)[:, None]
    y = np.linspace(y0, y1, 29)[None, :]
    x2, y2 = x + across, y + move
    l, r = np.minimum(x, x2), np.maximum(x, x2)
    t, b = np.minimum(y, y2), np.maximum(y, y2)
    safe = (l >= x0 + min(across, 0.) - .01) & (r <= x1 + max(across, 0.) + .01)
    safe = np.broadcast_to(safe, (x.size, y.size)).copy()
    for a, c, d, e in boxes:
        safe &= (r+padding < a) | (l-padding > d) | (b+padding < c) | (t-padding > e)
    # Distance to the nearest point of the diamond, in units of half a tile.
    cy = (760-s.off)*s.m
    dx = np.maximum(0, np.maximum(l-s.cx, s.cx-r))
    dy = np.maximum(0, np.maximum(t-cy, cy-b))
    outside = (dx + dy/.75)/(A*s.m) - 44
    safe &= outside > 2.5
    if not safe.any():
        return None
    margin = np.minimum(np.minimum(l, s.w-r), np.minimum(t, s.hand[1]-b))
    score = np.where(safe, np.minimum(outside, 12) + margin/(.06*s.h), -1.)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    return float(x[i, 0]), float(y[0, j])


def route(s, move, across=0., shorten=False):
    if s.mode != 'closed' or not s.shut(s.eye):
        raise s.lost('滑图前未确认扳手已收起，请检查弹窗或遮挡')
    system_areas(s)
    for ratio in ((1., .8, .6, .4) if shorten and not across else (1.,)):
        for left in (False, True):
            point = lane(s, left, move*ratio, across)
            if point is not None:
                return point, move*ratio
    raise s.lost('两侧都没有完整的滑图路径，请收起悬浮窗并检查系统手势区')


def record_pan(s, path):
    row = {'阶段': s.trace.get('阶段', '地图校准'),
           '轨迹': [round(float(v), 1) for point in path for v in point]}
    history = s.trace.setdefault('滑图', [])
    history.append(row)
    del history[:-40]
    print('  滑图', row['阶段'], row['轨迹'], flush=True)
    return row


def unblocked(s, pts, lo, hi, below, hint_top=None):
    """Subtract camera positions placing a target or finger beneath a fixed control."""
    options = [(lo, hi)]
    boxes = s.screens(hint_top) if hint_top is not None else s.screens()
    for x, y, start in pts:
        X = (x-1400)*s.m + s.cx
        finger = X if start else X - (s.lean or 0)
        for l, t, r, b in boxes:
            if max(X, finger) < l-8 or min(X, finger) > r+8:
                continue
            low, high = y-(b+8)/s.m, y-(t-8)/s.m
            options = [(a, c) for left, right in options
                       for a, c in ((left, min(low, right)), (max(high, left), right)) if a <= c]
            if not options:
                return 1., 0.
    # The two variants in Split.need and Split.side test opposite sides of an obstruction.
    return options[0] if below else options[-1]


def gaps(s):
    """Grid coordinates still behind a control or outside all registered views."""
    u, v = np.indices((44, 44))
    x = (1400 + (u-v)*A)/2
    y = (TOP + (u+v+1)*.75*A)/2
    return np.argwhere(np.asarray(s.murk)[y.astype(int), x.astype(int)] != 0)


def covered(s):
    return 44*44 - len(gaps(s))


def scan_windows(s):
    """Return both measured views, or request a new pair if a larger inset appeared."""
    import view
    system_areas(s)
    start = s.band[0]
    top, bottom = s.ends()
    # Leave room for the lowest two-cell preview and the drag correction below it.
    bottom += 24
    # Prefer two tile rows above the top tip and the full drop allowance
    # above both the hint and tray. A measured lower stop is checked below.
    high = TOP - max(s.hand[0] + 12, s.band[0] + 1.5*A*s.m) / s.m
    low = NEED[1] + 3 - min(s.hand[1], s.tip_box()[1] - 8) / s.m
    windows = []
    for label, dest, limits in (('识别上半图', top, (top-10, high)),
                                ('识别下半图', bottom, (low, bottom+10))):
        phase(s, label)
        limited = False
        try:
            s.check(s.go(dest, first=True, ok=limits))
        except view.PanLimit:
            if dest != bottom or s.off >= low:
                raise
            limited = True
        system_areas(s)
        if s.band[0] > start:
            s.trace['顶边变化'] = [round(float(start), 1), round(float(s.band[0]), 1)]
            return None
        if not s.within() or not s.shut(s.eye):
            raise s.lost(label + '时地图偏移或菜单未收起')
        if dest == bottom:
            tip = (LOW-s.off)*s.m
            s.trace['地图下尖角纵坐标'] = round(float(tip), 1)
            if limited:
                # The game clamps the camera before the preferred preview margin
                # on some zoom levels. Use the real stop only for a visible tip.
                edge = min(s.band[1], s.hand[1], s.tip_box()[1])
                # Allow half an isometric row plus raster rounding, and retain
                # the ordinary eight-pixel guard around UI controls.
                guard = max(8., .375*A*s.m + .5)
                s.trace['下沿实测'] = {k: round(float(v), 2) for k,v in (
                    ('期望偏移', dest), ('实测偏移', s.off),
                    ('尖角净空像素', edge-tip), ('最小净空像素', guard))}
                if tip > edge - guard:
                    raise s.lost('已滑到下沿，地图尖角仍靠近底栏，请调整缩放后重试')
                # A hard stop isn't friction. Do not overcompensate on the return pan.
                s.eaten = 0.
                print(f'  到达地图下沿，按实测位置核对，尖角净空 {edge-tip:.1f} 像素', flush=True)
        if not limited and not limits[0] <= s.off <= limits[1]:
            raise s.lost(label + '时地图边缘仍被遮挡')
        # Record actual measured positions, not commanded displacements.
        windows.append((s.off, *s.rows(s.band)))
        s.trace[label] = [round(float(q), 2) for q in windows[-1]]
    return windows


def scan(s):
    """Take two registered views around the map centre, retaining the centre as a bridge."""
    s.trace['中心与半格宽'] = [round(float(q), 2) for q in (s.cx, (760-s.off)*s.m, A*s.m)]
    s.trace['手指横偏'] = round(float(s.lean or 0), 2)
    # Preserve the measured centre. Later views fill holes and extend its two tips.
    centre = s.world[2].copy()
    visible = s.murk.point(lambda value: 255-value)
    windows = scan_windows(s)
    if windows is None:
        phase(s, '顶部手势区变化，重新定位')
        windows = scan_windows(s)
        if windows is None:
            raise s.lost('顶部系统区域反复变化，请收起系统栏并保持横屏')
    s.ceil, s.floor = windows[0][0], windows[1][0]
    s.trace['地图上尖角纵坐标'] = round(float((TOP-s.ceil)*s.m), 1)
    missing = gaps(s)
    observed = 44*44 - len(missing)
    overlap = windows[0][2] - windows[1][1]
    s.trace['覆盖格数'] = observed
    s.trace['两屏直接重叠像素'] = round(max(0., float(overlap*s.m)), 1)
    s.trace['中心衔接像素'] = round(max(0., -float(overlap*s.m)), 1)
    print(f'  上下分区已核对 {observed}/1936 格，直接重叠 {max(0.,overlap*s.m):.1f} 像素', flush=True)
    if not s.ceil < s.floor or observed != 44*44:
        s.trace['缺格坐标'] = missing[:32].tolist()
        raise s.lost(f'上下画面未接全（可见 {observed}/1936 格），未开始摆放')
    s.world[2].paste(centre, mask=visible)
    phase(s, '上下图已对齐，准备摆放')
