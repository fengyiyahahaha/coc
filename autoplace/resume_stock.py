"""Resume only the warehouse pass. No slot selection, clearing or main placement."""
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

import audit
import droid
import pad
import remaining
import screen
import view
from fill import cells_at
from quick import Quick

NAME = "stock-resume.json"
MISSING = "没有可用的主阵记录，请保留当前编辑进度并手动核对"
CHANGED = "与上次主阵不符，请回到同一编辑位，显示所有建筑并恢复原缩放"


def reset(folder):
    # Called only by a newly confirmed main job, before any clear can be issued.
    path = Path(folder) / NAME
    path.unlink(missing_ok=True)
    return str(path)


def save(record):
    path, data = record
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf8")
    os.replace(tmp, path)


def load(folder, game):
    path = Path(folder) / NAME
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        if data["version"] != 1 or not data["anchors"] or not data["reserved"]:
            raise ValueError()
        if data["game"] != game:
            raise pad.Unsafe("服务器与上次摆阵不同，请切回原游戏")
        return path, data
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise pad.Unsafe(MISSING) from e


def colors(im, grid, cells):
    """A small per-tile signature. Ignore the UI, labels and the pixels between buildings."""
    u, v = np.asarray(cells).T
    x, y = grid.tile_to_pixel(u + .5, v + .5)
    x, y = np.rint(np.asarray([x, y]) / 2).astype(int)
    i, j = np.mgrid[-3:4, -3:4]
    rgb = np.asarray(im)
    tiles = rgb[(y[:, None]+i.ravel()).clip(0, 919), (x[:, None]+j.ravel()).clip(0, 1399)]
    return np.rint(tiles.mean(axis=1)).astype(np.int16)


def visible(s, cell):
    if audit.hidden(s.G, cell):
        return False
    if not s.p.halved:
        return True
    b = s.p.b
    x, y = b.map_at(*s.px(cell[0] + .5, cell[1] + .5))
    return b.band[0] + 12 < y < b.band[1] - 12 and b.free(x, y, 15)


def camera(s):
    b = s.p.b
    if not s.p.halved:
        return None
    return dict(m=float(b.m), cx=float(b.cx), off=float(b.off), lean=float(b.lean or 0),
                ceil=float(b.ceil), floor=float(b.floor), band=list(map(float, b.band)),
                hand=list(map(float, b.hand)), ui=[float(v) for v in (b.z, b.l, b.r, b.t, b.d, b.c)],
                known=[[float(x), float(y)] for x, y in b.known])


def checkpoint(s, buildings, walls, out, missing=""):
    """Keep the main plan reserved even when the account is missing a building."""
    p = s.p
    try:
        frame = p.last[1]
        if (frame is None or p.state_of(frame) != "closed" or getattr(p, "only", False) is not False
                or (p.halved and not p.b.sure) or not buildings):
            out["续摆记录"] = "未确认普通编辑画面"
            return
        used = remaining.occupied(s, buildings, walls)
        used.update(c for c in remaining.positions(1) if audit.hidden(s.G, c))
        # Save only building colors that differ from the empty board. A different
        # village, an empty slot and wall-only mode must fail on the same scenery.
        building_cells = {c for b in buildings for c in cells_at(
            remaining.building_size(b["type"]), b["tx"], b["ty"])}
        cells = [c for c in sorted(building_cells) if visible(s, c)]
        if not cells:
            raise ValueError("未看到主阵建筑")
        live, empty = colors(frame, s.G, cells), colors(s.base, s.Gb, cells)
        anchors = [[int(x), int(y), *rgb.tolist()] for (x, y), rgb, base in zip(cells, live, empty)
                   if np.abs(rgb-base).mean() >= 24]
        if len(anchors) < 12:
            raise ValueError("可复核的主阵特征不足")
        base = s.base.convert("RGB")
        if base.size != (1400, 920):
            raise ValueError("底图尺寸异常")
        data = dict(version=1, game=p.game, size=[p.b.w, p.b.h], time=int(time.time()),
                    grid=list(map(float, view.to_fixed_view(s.G))),
                    empty_grid=list(map(float, view.to_fixed_view(s.Gb))),
                    crc=zlib.crc32(base.tobytes()), camera=camera(s),
                    cover=[list(map(float, q)) for q in audit.COVER],
                    reserved=[[int(x), int(y)] for x, y in sorted(used)], anchors=anchors,
                    confirmed=[], pending=None, rejected=[], missing=missing)
        path = Path(p.stock_path)
        # Both original placement engines already write this empty field in app-private storage.
        # Never depend on the lifetime of the current activity, imported screenshot or exported log.
        base_path = path.with_name("base.png")
        # The editor inspector may have imported pad before COC_RUN was set.
        # Never pair a new checkpoint with a stale image from another job.
        try:
            with Image.open(base_path) as prev:
                valid = prev.size == base.size and zlib.crc32(prev.convert("RGB").tobytes()) == data["crc"]
        except OSError:
            valid = False
        if not valid:
            tmp = base_path.with_suffix(".tmp")
            base.save(tmp, "PNG", compress_level=1)
            os.replace(tmp, base_path)
        save((path, data))
        s.stock_record = path, data
        out["可续摆"] = True
        out["续摆记录"] = {"建筑特征": len(anchors), "预留格": len(used)}
    except Exception as e:
        # A failure to record must never trigger the main engine's retry/clear path.
        out["续摆记录"] = "未写入：" + str(e)
        print("续摆记录不可用", e, flush=True)


def progress(s, item, status):
    """Reserve before grabbing. A process death after release never frees that tile."""
    record = getattr(s, "stock_record", None)
    if not record:
        return
    _, data = record
    if status == "prepare":
        if data["pending"]:
            kind, x, y = data["pending"]
            data["reserved"].extend(cells_at(remaining.item_size(kind), x, y))
        data["pending"] = item
    else:
        data["pending"] = None
        if status == "ok":
            data["confirmed"].append(item)
        elif status not in ("栏已变", "落点不可达", "空地被挡"):
            data["rejected"].append(item)
    if s.p.halved and s.p.b.sure:
        data["camera"] = camera(s)
    try:
        save(record)
    except OSError as e:
        raise pad.Unsafe("续摆进度未能写入，请核对最后一件和可用存储空间") from e


def align(p, b):
    # find_again returns False for a *successful* correction which still
    # needs a second frame to prove that the camera has settled.
    for _ in range(3):
        p.check()
        im = b.take()
        if not b.shut(im):
            raise pad.Unsafe("请先关闭弹窗，收起扳手并显示所有建筑")
        if b.stay() is True or b.find_again(im):
            return True
        if b.sure:
            break
    return False


def refit_scale(p, b, cfg, out):
    """Re-register the stationary scenery on both sides after the game resets its zoom."""
    from cam import shift
    # Out-of-band pixels do not constrain the fit. Only match patches from the
    # empty field, far apart on opposite sides, away from buildings and the UI.
    b.m, b.cx = cfg["m"], cfg["cx"]
    b.off = 760 - b.mid() / b.m
    for radius in (110, 18):
        p.check()
        im = b.take()
        if not b.shut(im):
            raise pad.Unsafe("请收起扳手并关闭弹窗，再核对镜头")
        boxes = b.spots(b.off, most=24)
        if len(boxes) < 5:
            return False
        current = b.edges(b.piece(im, b.map_at, (0, 0, 2800, 1840), 2))
        hits = [(x0+x1-1400, y0+y1-760, dx, dy)
                for (x0, y0, x1, y1), (dx, dy, score) in zip(boxes, shift(b.ref, current, radius, boxes))
                if score >= .70 and abs(x0+x1-1400) > 350]
        slopes = [(a[2]-c[2])/(a[0]-c[0]) for a in hits for c in hits
                  if a[0] > 0 > c[0] and a[0]-c[0] > 900]
        if len(slopes) < 4:
            return False
        change = float(np.median(slopes))
        if abs(change) > (.09 if radius == 110 else .003):
            return False
        x, y, dx, dy = np.asarray(hits).T
        offsets = np.column_stack((dx - change*x, dy - change*y))
        good = np.abs(offsets - np.median(offsets, axis=0)).max(1) < 2.6
        if good.sum() < max(5, len(hits)*.65) or min(sum(x[good] < 0), sum(x[good] > 0)) < 2:
            return False
        u, v = np.median(offsets[good], axis=0)
        centre = (760 - b.off + float(v)) * b.m
        b.cx += float(u) * b.m
        b.m *= 1 + change
        b.off = 760 - centre / b.m
    # On a tablet the game may keep the same screen centre while slightly
    # changing the map scale after app switching. Reproject the previous limits
    # for the comparison. Never extend the travel beyond an observed position.
    low, high = b.ceil, b.floor
    if not p.far:
        factor = cfg["m"] / b.m
        low = min(low, 760 - (760 - low) * factor)
        high = max(high, 760 - (760 - high) * factor)
    b.sure = b.within() and low - 6 <= b.off <= high + 6
    if not b.sure or b.stay() is not True:
        return False
    if not p.far:
        b.ceil, b.floor = min(b.ceil, b.off), max(b.floor, b.off)
    out["续摆镜头"] = {"倍率": round(b.m / cfg["m"], 5), "背景匹配": int(good.sum())}
    return True


def restore_camera(s, cfg, out, *, retry=True):
    """Try passive registration first. Only an explicit second confirmation permits one pinch."""
    p, b = s.p, s.p.b
    if p.far:
        import dual
        for _ in range(5):
            p.check()
            p.half()
            if b.tuned:
                break
        if not b.tuned or not cfg:
            raise pad.Unsafe("请恢复上次的手机全屏编辑画面")
        z, l, r, t, d, c = cfg["ui"]
        if (abs(b.z-z) > .025 or abs(b.r-r) > 12 or abs(b.l-l) > 16
                or abs(b.d-d) > 14 or abs(b.c-c) > 12):
            raise pad.Unsafe("屏幕边距或仓库位置变化，请恢复全屏和原导航方式")
        b.scale(z)
        b.l, b.r, b.t, b.d, b.c = l, r, t, d, c
    elif cfg:
        b.at = screen.Small(b.raw, b.w, b.h)
        b = b.at
    if not cfg:
        return
    b.band, b.hand = tuple(cfg["band"]), tuple(cfg["hand"])
    if p.far:
        dual.system_areas(b)
        b.trace["阶段"] = "续摆位置复核"
    b.m, b.cx, b.off, b.lean = (cfg[k] for k in ("m", "cx", "off", "lean"))
    b.ceil, b.floor = cfg["ceil"], cfg["floor"]
    b.known = cfg["known"]
    b.world = {2: s.base.copy()}
    b.base, b.ref = s.base, b.edges(s.base)
    b.murk = Image.fromarray(np.all(np.asarray(s.base) == 90, axis=2).astype("uint8") * 255)
    b.on = b.sure = True
    if align(p, b) or refit_scale(p, b, cfg, out):
        return
    if not retry:
        raise pad.Unsafe("镜头或缩放已变，请缩到最小并回到停止时的视角再续摆")
    # The game reopens a recovered draft at its default zoom. Never run the
    # initial editor preparation (it clears the slot), even in this case.
    if p.far:
        b.join()
    else:
        # A restored tablet draft can also reopen zoomed in. Never transform
        # pinch coordinates through the stale, currently unregistered camera.
        p.b.at = p.b.plain

    def check_editor():
        p.check()
        if p.state_of(p.half()) != "closed" or (p.far and b.mode != "closed"):
            raise pad.Unsafe("请回原编辑画面，收起扳手并关闭弹窗")

    check_editor()
    if not p.b.ask("镜头变了。请核对原编辑位，是否缩到最小再核对？不会清空", "缩小复核"):
        raise pad.Unsafe("已取消缩小复核")
    check_editor()
    p.tell("恢复最小缩放，重新核对主阵")
    p.pinch(1400, 760, 600, 140, why="续摆缩小复核")
    time.sleep(.55)
    out["缩小复核"] = True
    restore_camera(s, cfg, out, retry=False)


def verify(s, data, out):
    p = s.p
    if data["size"] != [p.b.w, p.b.h]:
        raise pad.Unsafe("分辨率与上次不同，请恢复原来的横屏分辨率")
    if not p.far:
        # Screen sharing starts on the first capture. The first frame may be
        # black even though the game is already visible on the physical display.
        # Use the tablet's read-only two-frame gate before restoring a split view.
        import place
        place.ready(p, "续摆前")
        if p.opened:
            raise pad.Unsafe("请收起右侧扳手并显示所有建筑，再点续摆")
        out["续摆画面"] = "平板扳手已连续确认"
    view.begin()
    s.Gb = view.adopt(s.base, *data["empty_grid"])
    s.G = view.fixed_view(*data["grid"])
    restore_camera(s, data["camera"], out)
    audit.COVER[:] = data["cover"]
    compare(s, data, out)


def compare(s, data, out):
    p = s.p
    anchors = [a for a in data["anchors"] if visible(s, a[:2])]
    if len(anchors) < 12:
        raise pad.Unsafe("当前镜头与上次主阵重叠不足，请回到停止时的视角")
    for _ in range(2):
        p.check()
        frame = p.half()
        if p.state_of(frame) != "closed" or getattr(p.b, "mode", "") == "box":
            raise pad.Unsafe("请关闭弹窗，收起扳手并显示所有建筑")
        if not p.stayed(frame, s.G):
            raise pad.Unsafe("地图定位不同，请恢复上次的编辑视角")
        sample = colors(frame, s.G, [a[:2] for a in anchors])
        diff = np.abs(sample - np.asarray(anchors)[:, 2:]).mean(axis=1)
        match = int((diff < 24).sum())
        out.setdefault("续摆复核", []).append([match, len(diff)])
        if match < .66 * len(diff) or np.median(diff) > 17:
            raise pad.Unsafe(CHANGED)
    p.check()


def run(bridge, record, out, log_dir):
    path, data = record
    p = out["手"] = droid.Droid(bridge)
    p.log_dir = log_dir
    p.slower()
    p.tell("只读核对原阵型、镜头与仓库")
    s = Quick(resume=None, p=p)
    try:
        with Image.open(path.with_name("base.png")) as im:
            s.base = im.convert("RGB")
        if s.base.size != (1400, 920) or zlib.crc32(s.base.tobytes()) != data["crc"]:
            raise pad.Unsafe("空场底图已变，不能安全续摆")
        verify(s, data, out)
        p.resume_tablet = p.halved and not p.far
        s.taken = {tuple(c) for c in data["reserved"]}
        extra = data["confirmed"] + ([data["pending"]] if data["pending"] else [])
        for kind, x, y in extra:
            s.taken.update(cells_at(remaining.item_size(kind), x, y))
        s.stock_record = record
        s.at_start = False
        out["续摆入口"] = "首页"
        out["此前确认"] = len(data["confirmed"])
        out["待用户核对"] = data["pending"]
    except (KeyError, IndexError, TypeError, ValueError, OSError) as e:
        raise pad.Unsafe(MISSING) from e
    text = remaining.execute(s, [], [], out, manual=True)
    done = out["补摆"]["结果"] in ("完成", "未发现")
    missing = data.get("missing")
    out["ok"] = done and not missing
    out["text"] = ("续摆结束。" if done else "续摆未完成。") + text
    if out["此前确认"]:
        out["累计确认"] = out["此前确认"] + len(out["补摆"]["已放"])
        out["text"] += f"含之前进度共确认 {out['累计确认']} 件。"
    if missing:
        out["原主阵待核对"] = missing
        out["text"] += "原主阵待核对：" + missing + "。"
    if out["待用户核对"]:
        out["text"] += "上一次最后一件未确认，已避开原落点，请手动核对。"
    if not done:
        out["text"] += "可回首页再次续摆。"
