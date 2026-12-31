"""Optional placement from the live editor tray after the main layout is reconciled."""
import json
import time
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import audit
import pad
import place
import tray
import view
from coc_vision.schema import GRID_SIZE, building_size
from fill import cells_at


TESLA = "hidden_tesla"
# Long decoration collections can fill more than ten swipes after the last trap.
MAX_TRAY_SCROLLS = 40
LABEL = {
    TESLA: "特斯拉电磁塔", "giant": "巨型炸弹", "bomb": "炸弹", "spring": "弹簧陷阱",
    "air": "空中炸弹", "mine": "搜空地雷", "skeleton": "骷髅陷阱", "tornado": "飓风陷阱",
    "giga": "红桶陷阱",
}
# Fixed slots of the original icons.npz, never the user's reordered, learned library.
TYPES = {12: TESLA, 13: TESLA, 63: "bomb", 64: "spring", 65: "spring", 66: "spring",
         67: "giant", 68: "air", 69: "air", 70: "mine", 71: "skeleton", 72: "skeleton", 73: "tornado"}


class Card(NamedTuple):
    x: float
    kind: str
    count: int
    icon: int = -1


def item_size(kind):
    return 2 if kind in (TESLA, "giant", "giga") else 1


# The original 74-icon library has no Giga Bomb. These are quantized colour
# means from 6x6 regions of a supplied level-4 card, not a trainable slot.
GIGA = np.array([
    [36,49,51, 56,30,20, 58,31,24, 50,32,23, 50,36,26, 43,48,46],
    [35,46,46, 57,31,22, 58,32,24, 57,32,24, 52,31,23, 42,46,41],
    [26,46,50, 36,18,9, 52,28,17, 55,29,19, 50,26,16, 40,40,33],
    [34,31,22, 23,13,5, 34,28,22, 43,32,25, 47,24,18, 46,39,29],
    [36,22,5, 20,8,4, 38,30,26, 46,34,31, 39,17,8, 45,31,16],
    [16,16,20, 20,12,12, 34,14,7, 44,18,8, 40,23,20, 24,28,32],
], dtype=np.float32).reshape(6, 6, 3)*4


def giga_distance(icon):
    # The original tray can shift horizontally during UI scaling.
    strip = icon.reshape(6, 12, 106, 3).mean(1)
    sums = np.pad(strip.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    x = np.arange(1, 34, 2)[:, None] + 12*np.arange(6)
    blocks = (sums[:, x+12] - sums[:, x]) / 12
    return float(np.abs(blocks-GIGA[:, None]).mean((0, 2, 3)).min())


def occupied(s, buildings, walls):
    used = set(getattr(s, "taken", ()))
    used.update(tuple(w[:2]) for w in walls)
    for b in buildings:
        used.update(cells_at(building_size(b["type"]), b["tx"], b["ty"]))
    for kind, x, y in s.added:
        used.update(cells_at(1 if kind == "wall" else building_size(kind), x, y))
    return used


@lru_cache(maxsize=2)
def positions(n):
    # For each concentric square, visit corners then bisect all four sides in turn.
    points = []
    for lo in range((GRID_SIZE - n) // 2 + 1):
        hi = GRID_SIZE - n - lo
        if lo == hi:
            points.append((lo, lo))
            break
        points.extend(((lo, lo), (hi, hi), (hi, lo), (lo, hi)))
        spans = deque([(lo, hi)])
        while spans:
            a, b = spans.popleft()
            if b - a < 2:
                continue
            mid = (a + b) // 2
            mirror = hi + lo - mid
            points.extend(((mid, lo), (mirror, hi), (lo, mirror), (hi, mid)))
            spans.extend(((a, mid), (mid, b)))
    return tuple(points)


def on_rim(n, x, y):
    return x in (0, GRID_SIZE - n) or y in (0, GRID_SIZE - n)


def free_sites(s, n, used):
    """Project both sizes once. Only the actual outer row counts as perimeter."""
    clear = getattr(s, "clear_ground", None)
    rim, inside = deque(), deque()
    tablet = getattr(s.p, "resume_tablet", False) is True
    offscreen = set()
    for x, y in positions(n):
        area = cells_at(n, x, y)
        if not used.isdisjoint(area) or (clear is not None and not all(clear[c] for c in area)):
            continue
        point = place.stock_target(s.p, s.px, n, x, y)
        if point is None:
            continue
        if tablet:
            b = s.p.b.at
            lo, hi = place.stock_window(b, *point)
            if not lo <= b.off <= hi:
                offscreen.add((x, y))
        (rim if on_rim(n, x, y) else inside).append((x, y))
    if clear is not None and inside:
        # Prefer open ground over a narrow hole under a roof. Small isolated
        # gaps still remain usable once the larger clear regions are filled.
        free = np.asarray(clear, dtype=bool).copy()
        for x, y in used:
            if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
                free[x, y] = False
        def neighbors(spot):
            x, y = spot
            return int(free[x-1:x+n+1, y-1:y+n+1].sum())
        inside = deque(sorted(inside, key=neighbors, reverse=True))
    if offscreen:
        # Keep perimeter first, then interior. Within each tier use the
        # current view first instead of paging past already verified ground.
        rim, inside = (deque(sorted(q, key=offscreen.__contains__)) for q in (rim, inside))
    return rim, inside


def vacancy(s, n, used, blocked, sites=None, prefer_inside=False):
    rim, inside = sites if sites is not None else free_sites(s, n, used)
    for queue in ((inside, rim) if prefer_inside else (rim, inside)):
        while queue:
            x, y = queue[0]
            if (n, x, y) not in blocked and used.isdisjoint(cells_at(n, x, y)):
                return x, y
            queue.popleft()
    return None


def icon_index(library, icon, sample=None):
    scores = library.compare(icon)
    k = int(scores.argmin())
    name = TYPES.get(k)
    if not name:
        result = "非补摆图标"
    elif scores[k] >= 18:
        result = "差异过大"
    elif any(d < scores[k] + 2 and TYPES.get(i) != name for i, d in enumerate(scores)):
        result = "类别接近"
    else:
        result = name
    if sample is not None:
        sample.update(index=k, distance=round(float(scores[k]), 2), result=result)
    return k if result == name else None


def identify(library, icon):
    return TYPES.get(icon_index(library, icon))


def tray_frame(library, im):
    """Align the crop only. Touch and map coordinates still use the original frame."""
    a = np.asarray(im.crop((0, 752, 1400, 794)), dtype=np.int16)
    red, green, blue = a.transpose(2, 0, 1)
    widths = ((blue > 150) & (blue > red + 17) & (green > 120)).sum(axis=1)
    edges = np.flatnonzero(widths > max(50, widths.max() * .55))
    if not len(edges):
        return im
    dy = 752 + int(edges[0]) - 772
    if not -14 <= dy <= 14:
        return im
    def shifted(offset):
        return im if not offset else im.crop((0, offset, 1400, 920 + offset))
    face = shifted(dy)
    xs = tray.cells(face)[:3]
    if not xs:
        return im
    # The rounded edge can fall between two rows on a scaled capture.
    def score(frame):
        return sum(min(35., float(library.compare(tray.icon(frame, x)).min())) for x in xs)
    return min([face, shifted(dy + 1)], key=score)


def visible_stock(s):
    """Read the current tray without scrolling, tapping the map or opening a menu."""
    last = None
    for _ in range(6):
        s.p.check()
        frame = s.p.half()
        if s.p.state_of(frame) != "closed" or getattr(s.p, "only", False) is not False:
            last = None
            time.sleep(.12)
            continue
        face = tray_frame(s.t, frame)
        row = []
        for x, _, name, _ in s.t.read(face):
            if not 56 <= x <= 1344:
                continue
            row.append((round(x), name, s.num.read(face, x)))
            if name == "其他":
                break
        if last == row:
            s.p.check()
            return row
        last = row
        time.sleep(.12)
    raise pad.Unsafe("主阵已停止操作，未确认正常编辑画面与仓库，请核对后再保存")


def check_main(s, buildings, walls):
    """Compare sent targets and the live tray. Never use the wall-only classifier here."""
    s.p.tell("主阵摆放结束，核对剩余仓库")
    row = visible_stock(s)
    visible = Counter()
    for _, name, q in row:
        if name not in ("?", "其他") and q:
            visible[name] += q
    complete = (row and abs(row[0][0] - tray.FIRST) < 4 and row[-1][1] == "其他"
                and all(name != "?" and q for _, name, q in row[:-1]))
    # A partially visible page gives lower bounds only. The fast path has a
    # full ledger, while the steady path may have scrolled past some cards.
    s.rest = dict(visible if complete else Counter(s.rest) | visible)
    sent = Counter((kind, b["tx"], b["ty"]) for kind, group in s.placed.items() for b in group)
    left = []
    for b in buildings:
        key = (b["type"], b["tx"], b["ty"])
        if sent[key]:
            sent[key] -= 1
        else:
            left.append((*key, "没放上" if s.rest.get(key[0]) else "号里没有了"))
    if any(sent.values()):
        raise pad.Unsafe("摆放记录与目标位置不一致，请核对主阵")

    initial = Counter()
    for kind, q in s.first.values():
        initial[kind] += q
    need = Counter(b["type"] for b in buildings)
    need.subtract(item[0] for item in left)
    s.kinds = {}
    for name, n in need.items():
        if n <= 0 or name not in initial:
            continue
        delta = s.rest.get(name, 0) - (initial[name] - n)
        if delta > 0 or (complete and delta < 0):
            s.kinds[name] = delta
    spare = max(0, s.wall_have - len(walls))
    extra = sum(q for name, q in s.rest.items() if name.startswith("wall")) - spare
    s.wall_short = extra if complete else max(0, extra)
    s.unread = any(name in need and q is None for _, name, q in row)
    s.taken = occupied(s, buildings, walls)
    s.taken.update(c for c in positions(1) if audit.hidden(s.G, c))
    if not (left or s.kinds or s.wall_short or s.unread):
        view.remember()
    return left


def read_tray(s, library, frame):
    if s.p.state_of(frame) != "closed" or getattr(s.p, "only", False) is not False:
        raise pad.Unsafe("编辑画面或仓库已变化")
    im = tray_frame(library, frame)
    result = []
    trace = getattr(s, "stock_trace", None)
    if trace is not None:
        samples = []
        trace.setdefault("图标判读", []).append({"时间毫秒": int(time.time() * 1000), "卡片": samples})
    for x in tray.cells(im):
        if not 56 <= x <= 1344:
            continue
        sample = {}
        if trace is not None:
            sample["x"] = round(float(x), 1)
            samples.append(sample)
        icon = tray.icon(im, x)
        index = icon_index(library, icon, sample)
        if index is not None:
            result.append(Card(float(x), TYPES[index], s.num.read(im, x), index))
        elif getattr(s, "stock_record", None) and sample["distance"] > 32:
            distance = giga_distance(icon)
            if distance < 12 and s.num.read(im, x) == 1:
                sample.update(result="giga", index=74, distance=round(distance, 2))
                result.append(Card(float(x), "giga", 1, 74))
    return im, result


def cards(s, library, im):
    return read_tray(s, library, im)[1]


def same_card(a, b, first=None, last=None):
    if a.kind != b.kind or not a.count or a.count != b.count:
        return False
    if a.kind != "air" or first is None or last is None:
        return a.icon == b.icon
    # The same balloon may match sample 68 or 69 after the tray slides.
    # Compare the actual two icons, including when two levels match the same sample.
    left, right = tray.icon(first, a.x)[1:-1], tray.icon(last, b.x)
    return any(tray.differ(left, right[j:j + len(left)]) <= 4. for j in (1, 0, 2))


def same_stock(prior, found, first=None, last=None):
    """Only accept a small coherent shift of the same ordered, counted icons."""
    if not prior or len(prior) != len(found):
        return False
    shift = found[0].x - prior[0].x
    return abs(shift) <= 24 and all(
        abs(b.x - a.x - shift) < 3 and same_card(a, b, first, last)
        for a, b in zip(prior, found)
    )


def row(cards):
    return [[round(c.x, 1), c.kind, c.count, c.icon] for c in cards]


def stable(s, library, before=None, prior=()):
    prev = None
    if before is not None:
        # Keep the order of stacks: two different levels may share a template and count.
        expected = [c for c in prior if c.kind == before.kind]
        if before not in expected or not before.count:
            raise pad.Unsafe("抓取前的仓库记录不完整，请核对最后一件")
        index = expected.index(before)
        if before.count > 1:
            expected[index] = before._replace(count=before.count - 1)
        else:
            expected.pop(index)
    for _ in range(6):
        s.p.check()
        im, found = read_tray(s, library, s.p.half())
        key = [(round(c.x / 4), c.kind, c.count, c.icon) for c in found]
        trace = getattr(s, "stock_trace", None)
        if trace is not None:
            trace.setdefault("复读", []).append(row(found))
            s.stock_after = im
        if key == prev:
            if before is None:
                return im, found
            observed = [c for c in found if c.kind == before.kind]
            first = getattr(s, "stock_before", None)
            if len(expected) == len(observed) and all(
                same_card(a, b, first, im) for a, b in zip(expected, observed)
            ):
                return im, found
        prev = key
        time.sleep(.10)
    raise pad.Unsafe("仓库数量未稳定或没有减少，请核对最后一件")


def after_return(s, library, prior, card):
    # Two identical animation frames may still show the held item as missing.
    for attempt in range(3):
        s.p.check()
        if attempt:
            time.sleep(.22)
        im, found = stable(s, library)
        if same_stock(prior, found, getattr(s, "stock_before", None), im):
            return im, found
    # A returned trap may be floating below the tray with one item still on hold.
    # Deselect once on verified scenery. Never count that transient loss as a drop.
    trace = getattr(s, "stock_trace", None)
    held = [c._replace(count=c.count - 1) if c == card else c for c in prior]
    short = (same_stock(held, found, getattr(s, "stock_before", None), im) if card.count > 1
             else not any(c.kind == card.kind and c.icon == card.icon for c in found))
    if (short and getattr(s, "stock_record", None) and trace and trace.get("已发撤回")
            and s.holding is None and getattr(s.p, "at", None) is None):
        p = s.p
        p.check()
        frame = p.half()
        if p.state_of(frame) != "closed" or not p.stayed(frame, s.G):
            raise pad.Unsafe("撤回后画面改变，请核对最后一件")
        p.check()
        place.deselect(p)
        trace["撤回后取消选中"] = True
        im, found = stable(s, library)
        if same_stock(prior, found, s.stock_before, im):
            return im, found
    counts = [c.count for c in found if c.icon == card.icon and c.kind == card.kind]
    if not counts:
        why = f"未再认出原卡，原有 {card.count} 件"
    elif len(counts) != 1 or not counts[0]:
        why = "原卡数量没读清"
    elif counts[0] != card.count:
        why = f"原卡从 {card.count} 件变为 {counts[0]} 件"
    else:
        why = "原卡数量相同，但整排图标、位置或数量有变化"
    raise pad.Unsafe(f"撤回{LABEL[card.kind]}后库存未核实，{why}，请核对最后一件")


def save_attempt(s, stopped):
    folder = getattr(s.p, "log_dir", None)
    if not isinstance(folder, str) or not folder:
        return
    try:
        with (Path(folder) / "stock.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(s.stock_trace, ensure_ascii=False, allow_nan=False), file=f)
        if stopped:
            for tag, im in (("before", s.stock_before), ("after", s.stock_after)):
                if im is not None and tray.cells(im):
                    im.crop((0, 772, 1400, 906)).save(Path(folder) / f"tray-{tag}.png")
    except (OSError, ValueError, TypeError):
        print("补摆明细未能完整写入", flush=True)


def arrange(s, buildings, walls, report):
    library = tray.Tray(saved=False)
    if library.seal != 2379941281:
        raise pad.Unsafe("仓库图标库版本不匹配")
    used = occupied(s, buildings, walls)
    teslas = sum(b["type"] == TESLA for b in buildings) + sum(k == TESLA for k, _, _ in s.added)
    limit = library.have[TESLA] - teslas
    placed = report["已放"]
    blocked, skipped = set(), set()
    record = getattr(s, "stock_record", None)
    if record:
        import resume_stock
        data = record[1]
        blocked.update((item_size(k), x, y) for k, x, y in data["rejected"])
        if report.get("续摆"):
            # Main targets are reserved, but a missing target is not a consumed Tesla.
            # The live tray, not a planned tile or a town-hall count, supplies every drag.
            limit = library.have[TESLA] - sum(k == TESLA for k, _, _ in data["confirmed"])
    scrolls = still = card_misses = 0
    rim_misses = Counter()
    inner_misses = Counter()
    p = s.p
    p.check()
    if p.state() != "closed" or getattr(p, "only", False) is not False:
        raise pad.Unsafe("请保持编辑画面，收起菜单并显示全部建筑")
    if hasattr(s, "base"):
        # Let the top confirmation overlay settle. Never re-enter the layout on failure.
        for _ in range(3):
            p.check()
            frame = p.half()
            if p.state_of(frame) != "closed":
                raise pad.Unsafe("编辑画面已变化，请核对主阵")
            stationary = p.stayed(frame, s.G)
            if stationary is not None:
                if not stationary:
                    raise pad.Unsafe("地图已移动，请核对主阵")
                break
            time.sleep(.15)
        else:
            raise pad.Unsafe("地图定位不清，请核对主阵")
        s.clear_ground, _ = audit.untouched(frame, s.base, s.G, s.Gb, stock=True,
                                            resumed=bool(record and report.get("续摆")))
    p.tell("计算四周与内部空地")
    sites = {n: free_sites(s, n, used) for n in (1, 2)}
    report["候选空位"] = {f"{n}×{n}": {"四周": len(a), "内部": len(b)}
                       for n, (a, b) in sites.items()}
    p.check()
    if not any(edge or inside for edge, inside in sites.values()):
        raise pad.Unsafe("地图上未找到能确认的空地，未拖动仓库物品")
    p.tell("核对剩余陷阱与电磁塔")
    if not getattr(s, "at_start", False):
        tray.home(p)
    im, found = stable(s, library)
    for turn in range(128):
        p.check()
        options = sorted(found, key=lambda c: (c.kind != TESLA, item_size(c.kind) != 2, c.x))
        for card in options:
            kind = card.kind
            if kind in skipped or kind == TESLA and limit <= 0:
                continue
            if not card.count:
                report["未核实"] = True
                unread = report.setdefault("数量不清", [])
                if LABEL[kind] not in unread:
                    unread.append(LABEL[kind])
                continue
            n = item_size(kind)
            # If both corners and sides are rejected, try inside instead of
            # spending the entire retry budget on the perimeter.
            spot = vacancy(s, n, used, blocked, sites[n], rim_misses[n] >= 8)
            if spot:
                break
            skipped.add(kind)
            report["放不下"].append(LABEL[kind])
        else:
            # Process the page just read before testing the bound. One missed
            # swipe is not proof of the end, especially on a busy emulator.
            if len(tray.cells(im)) < 8 or still >= 2:
                report["仓库末端"] = "短栏" if still < 2 else "连续两次不动"
                if scrolls:
                    p.check()
                    p.tell("仓库复核结束，返回开头")
                    tray.home(p)
                return
            if scrolls >= MAX_TRAY_SCROLLS:
                report["未核实"] = True
                report["仓库末端"] = "翻页上限"
                return
            p.tell(f"复核仓库 · 第 {scrolls + 1} 次翻页 · 本轮已放 {len(placed)} 件")
            strip = (0, 775, 1400, 900)
            old = np.asarray(im.crop(strip), dtype=np.int16)
            tray.scroll(p, -1480)
            im, found = stable(s, library)
            scrolls += 1
            report["仓库翻页"] = scrolls
            still = still + 1 if np.abs(old - np.asarray(im.crop(strip))).mean() < 1.5 else 0
            continue

        def source(frame):
            p.check()
            face, current = read_tray(s, library, frame)
            trace["抓取复核"] = row(current)
            if not any(abs(c.x - card.x) < 4 and same_card(card, c, im, face) for c in current):
                return None
            stationary = p.stayed(frame, s.G)
            if stationary is None:
                return None
            if not stationary:
                raise pad.Unsafe("地图已移动，请核对落点")
            s.stock_before = face
            return card.x * 2

        x, y = spot
        edge = on_rim(n, x, y)
        zone = "四周" if edge else "内部"
        p.tell(f"补摆{LABEL[kind]} · {zone}空地，已放 {len(placed)} 件")
        trace = report["最后尝试"] = {
            "序号": turn + 1, "物品": LABEL[kind], "图标": card.icon, "卡位": round(card.x, 1),
            "数量": card.count, "区域": zone, "目标": [x, y], "抓取前": row(found),
            "开始毫秒": int(time.time() * 1000),
        }
        s.stock_trace, s.stock_before, s.stock_after = trace, im, None
        try:
            if record:
                resume_stock.progress(s, (kind, x, y), "prepare")
            status = s.put(kind, n, x, y, source=source)
            trace["动作"] = status
            if status == "ok":
                place.deselect(p)
                im, found = stable(s, library, card, found)
                trace["核对"] = "已减少一件"
            elif status in ("栏已变", "落点不可达", "空地被挡"):
                im, found = stable(s, library)
                trace["核对"] = "未抓取"
            else:
                im, found = after_return(s, library, found, card)
                trace["核对"] = "撤回后库存一致"
            if record:
                resume_stock.progress(s, (kind, x, y), status)
        except Exception as error:
            trace["中断"] = str(error) or type(error).__name__
            raise
        finally:
            trace["结束毫秒"] = int(time.time() * 1000)
            save_attempt(s, "中断" in trace)
            s.stock_trace = s.stock_before = s.stock_after = None
        if status == "栏已变":
            card_misses += 1
            if card_misses >= 4:
                raise pad.Unsafe("无法确认仓库卡片或镜头，请核对当前画面")
            continue
        if status != "ok":
            blocked.add((n, x, y))
            report.setdefault("落点重试", []).append((kind, x, y, status))
            if status == "空地被挡" or (status == "落点不可达" and getattr(p, 'resume_tablet', False) is True):
                # A newly visible roof is not a failed drag. Retire that tile and
                # keep the retry budget for actual preview or gesture failures.
                continue
            if edge:
                rim_misses[n] += 1
            else:
                inner_misses[n] += 1
            if inner_misses[n] >= 8 or (rim_misses[n] >= 12 and not sites[n][1]):
                raise pad.Unsafe(f"{LABEL[kind]}连续未能确认{zone}落点（{status}），请核对地图")
            continue
        still = card_misses = 0
        inner_misses[n] = 0
        if edge:
            rim_misses[n] = 0
        used.update(cells_at(n, x, y))
        placed.append((kind, x, y))
        report[zone] = report.get(zone, 0) + 1
        if kind == TESLA:
            limit -= 1
    raise pad.Unsafe("补摆达到操作上限，请检查仓库")


def offer(bridge, s, buildings, walls, report, *, manual=False):
    """The explicit response is never taken from a previous dialog or a debug default."""
    state = report["补摆"] = {"已放": [], "放不下": []}
    try:
        s.p.check()
        answer = bridge.confirmResume() if manual else bridge.confirmRemaining()
        if answer != 2:
            state["结果"] = "跳过" if answer == 1 else "取消"
            return "未补摆，请自行核对陷阱和电磁塔。"
    except (pad.Touched, pad.Stopped, pad.Unsafe) as error:
        state.update(结果="已停止", 原因=str(error) or "操作已中断")
        return "补摆已停止，未完成勿保存。"
    return execute(s, buildings, walls, report, manual=manual)


def execute(s, buildings, walls, report, *, manual):
    """Both entry points have already obtained fresh, explicit consent."""
    state = report["补摆"] = {"已放": [], "放不下": [], "结果": "已确认", "续摆": manual}
    try:
        s.p.check()
        if manual and report.get("续摆入口") == "主阵差额人工确认":
            import resume_stock
            resume_stock.compare(s, s.stock_record[1], report)
        arrange(s, buildings, walls, state)
        state["结果"] = ("部分" if state["放不下"] or state.get("未核实")
                       else "完成" if state["已放"] else "未发现")
    except (pad.Touched, pad.Stopped, pad.Unsafe, place.Miss, view.Lost) as error:
        state["结果"] = "已停止"
        state["原因"] = str(error) or "屏幕被触碰或已停止"
    counts = Counter(kind for kind, x, y in state["已放"])
    total = len(state["已放"])
    notes = [f"已补摆陷阱 {total - counts[TESLA]} 件、电磁塔 {counts[TESLA]} 座。"]
    if total:
        notes.append(f"四周 {state.get('四周', 0)} 件，内部 {state.get('内部', 0)} 件。")
    if state.get("原因"):
        notes.append("补摆停止，" + state["原因"] + "。")
    elif state["放不下"]:
        notes.append("未找到合适空地，剩余" + "、".join(state["放不下"]) + "请手动摆放。")
    elif not total and not state.get("未核实"):
        notes = ["本轮未找到可补摆的陷阱或电塔，未放置新物品。"]
    if state.get("数量不清"):
        notes.append("数量不清，已跳过" + "、".join(state["数量不清"]) + "。")
    if state.get("仓库末端") == "翻页上限":
        notes.append(f"仓库翻了 {state['仓库翻页']} 次仍未到末尾，请检查后面的卡片。")
    state["明细"] = {LABEL[k]: v for k, v in counts.items()}
    if state.get("原因"):
        return "".join(notes) + "未完成勿保存，可在阵眼首页导出日志。"
    if state["结果"] == "部分":
        return "".join(notes) + "请核对仓库，未完成勿保存。"
    return "".join(notes) + "请核对仓库和落点后自行保存。"
