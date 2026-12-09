"""造り付け家具と玄関収納（make_plan.py から分けた。11/23）"""
import json
import sys

from pathlib import Path

import cv2
import numpy as np

sys.path[0:0] = [str(p) for p in Path(__file__).resolve().parent.parent.glob("[345]_*")]  # -I drops the script dir
from shapely.geometry import LineString  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from plan_base import BOXES, ENT_RUNS, EXPORT, FURN, Wall  # noqa: E402,F401


def _rect(pt, t0, t1, d0, d1):
    """pt(t, d) で決まる 2 点の外接の四角 [x0, y0, x1, y1]（mm）"""
    p, q = pt(t0, d0), pt(t1, d1)
    return [round(min(p[0], q[0]), 1), round(min(p[1], q[1]), 1), round(max(p[0], q[0]), 1), round(max(p[1], q[1]), 1)]


def furniture_runs(walls, det, img_path, base_path, cfg):
    """Furniture read as a wall: a stretch of an interior wall (300 mm or more) with no gray band
    and no fitting on it. The user's answers of 11/5 (質問4): a narrow strip beside it (冷蔵庫・
    カップボード・玄関収納, プラン4 1F・プラン5 1F) is furniture, so the stretch is taken out of the
    wall; a line with the same room on both sides (プラン5 1F, in the LDK) is a 腰壁; a stretch
    between two ordinary rooms, e.g. the entrance of a UB (a closed room), stays as it is.
    Takes the stretches out of walls in place and returns the 腰壁 entries to add."""
    from opening_detect import Mapper
    fc = cfg["furniture_runs"]
    regions_path, ops_path = base_path + "_区画.json", base_path + "_openings.json"
    if not (Path(regions_path).exists() and Path(ops_path).exists()):
        return []
    regions = json.load(open(regions_path, encoding="utf-8"))
    ops = json.load(open(ops_path, encoding="utf-8"))
    ops = ops["openings"] if isinstance(ops, dict) else ops
    M = Mapper(det, cfg["input"]["grid_mm"])
    lo, hi = det["gray_range"]
    g = cv2.cvtColor(cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    gray = (g >= lo) & (g <= hi)

    def region_at(X, Y):
        best = None
        for r in regions:
            x0, y0, x1, y1 = r["bbox_px"]
            if x0 <= X <= x1 and y0 <= Y <= y1 and (best is None or (x1 - x0) * (y1 - y0) < best[0]):
                best = ((x1 - x0) * (y1 - y0), r)
        return best[1] if best else None

    kos, cuts = [], []
    for w in walls:
        if w.ext:
            continue
        ts = np.arange(w.a + 60, w.b - 60, 12.5)
        if not len(ts):
            continue
        pts = [(M.x(t), M.y(w.c)) if w.h else (M.x(w.c), M.y(t)) for t in ts]
        on = [gray[max(int(round(y)) - 2, 0):int(round(y)) + 3, max(int(round(x)) - 2, 0):int(round(x)) + 3].mean() > 0.3
              for x, y in pts]
        runs, st = [], None
        for t, v in zip(list(ts) + [None], on + [True]):
            if not v and st is None:
                st = t
            elif v and st is not None:
                runs.append((st, t if t is not None else ts[-1]))
                st = None
        i0 = 0 if w.h else 1
        for a, b in runs:
            if b - a < fc["min_len_mm"]:
                continue
            fitted = False
            for o in ops:
                c = o["p1_mm"][1] if w.h else o["p1_mm"][0]
                if o.get("rejected") or o["horizontal"] != w.h or abs(c - w.c) > 100:
                    continue
                oa, ob = sorted((o["p1_mm"][i0], o["p2_mm"][i0]))
                fitted = fitted or (oa - 150 <= a and ob + 150 >= b)
            if fitted:
                continue
            mid, sides = (a + b) / 2, []
            for sg in (1, -1):
                d = fc["probe_mm"] * sg
                X, Y = (M.x(mid), M.y(w.c + d)) if w.h else (M.x(w.c + d), M.y(mid))
                sides.append(region_at(X, Y))
            same = sides[0] is not None and sides[0] is sides[1]
            narrow = any(r is None or r["area_m2"] < fc["narrow_region_m2"] for r in sides)
            what = "腰壁" if same else ("家具" if narrow else None)
            if what is None:
                continue
            cuts.append((w, a, b))
            if what == "家具":
                FURN.append((w.h, w.c, a, b))
            if what == "腰壁":
                kos.append({"horizontal": w.h, "line_mm": w.c, "a_mm": a, "b_mm": b, "len_px": 40,
                            "source": "家具の列"})
            print(f"{what}の線を壁から外す（灰色の帯なし・建具なし）: {'横' if w.h else '縦'} {w.c} {round(a)}〜{round(b)}")
    for w, a, b in cuts:
        if w not in walls:
            continue
        walls.remove(w)
        # (the stretch is cut from the nearest end of the sampled run out to the wall faces)
        for s, e in ((w.a, a - 60), (b + 60, w.b)):
            if e - s > 100:
                walls.append(Wall(w.pt(s), w.pt(e), w.ext))
    return kos


def striped_strip(g, M, h, c, sg, a, b, face, fd):
    """True when the strip beside the line (from the line to the wall face, along a..b) is filled with
    close parallel lines: a built-in shelf / cupboard top, not a 冷蔵庫 (drawn as a plain dotted box).
    A's リネン棚 (user 12/9). Same density test as interior_type.hatched."""
    t0, t1 = sorted((M.x(a + 60), M.x(b - 60))) if h else sorted((M.y(a + 60), M.y(b - 60)))
    d0, d1 = sorted((M.y(c + sg * 40), M.y(c + sg * max(80, face - 40)))) if h else sorted((M.x(c + sg * 40), M.x(c + sg * max(80, face - 40))))
    t0, t1, d0, d1 = (int(round(v)) for v in (t0, t1, d0, d1))
    win = g[d0:d1, t0:t1] if h else g[t0:t1, d0:d1]
    if win.size == 0 or min(win.shape) < 6:
        return False
    w = (win < fd.get("hatch_dark_max", 200)).astype(int)
    dens_r = np.median(np.count_nonzero(np.diff(w, axis=1) == 1, axis=1)) / w.shape[1]
    dens_c = np.median(np.count_nonzero(np.diff(w, axis=0) == 1, axis=0)) / w.shape[0]
    return max(dens_r, dens_c) >= fd.get("hatch_min_density", 0.12)


def furniture_symbols(det, img_path, base_path, cfg, walls=()):
    """Draw the furniture that was taken out of the walls (user 11/7: 記号まで; この仕様ではレイヤー6が
    家具・設備、レイヤー5が建具。レイヤー分けは会社ごとなので設定 furniture_draw)。
    The body sits against the wall's face read from the image (the line found is grid-snapped and can
    be 100 mm off the real furniture): the gray band's near edge across the stretch, and the end walls'
    faces along it. 玄関収納 (beside 玄関/ホール/土間): 800 hatched + 400 tall (diagonals) = 1200,
    depth 400. A stretch of 910 + 900 units (3000 or more): 冷蔵庫 (700 square, dotted) at the lower
    end + カップボード (depth 455, 900 units, hatched). Returns extras lines (mm)."""
    from opening_detect import Mapper
    fd = cfg.get("furniture_draw")
    rp = base_path + "_区画.json"
    if not (fd and FURN and Path(rp).exists()):
        return []
    regions = json.load(open(rp, encoding="utf-8"))
    M = Mapper(det, cfg["input"]["grid_mm"])
    lo, hi = det["gray_range"]
    g = cv2.cvtColor(cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    gray = (g >= lo) & (g <= hi)

    def region_at(X, Y):
        best = None
        for r in regions:
            x0, y0, x1, y1 = r["bbox_px"]
            if x0 <= X <= x1 and y0 <= Y <= y1 and (best is None or (x1 - x0) * (y1 - y0) < best[0]):
                best = ((x1 - x0) * (y1 - y0), r)
        return best[1] if best else None

    out, seen = [], set()
    lay, col, sty, dot = fd["layer"], fd["color"], fd["style"], fd["dot_style"]
    lay_b = fd.get("built_in_layer", lay)  # 造り付け（カップボード・玄関収納）: fixed, not 据置 furniture
    cur = [lay]
    for h, c, a, b in FURN:
        if (h, c, round(a), round(b)) in seen or b - a < 300:
            continue
        seen.add((h, c, round(a), round(b)))
        mid = (a + b) / 2
        sides = []
        for sg in (1, -1):
            d = 150 * sg
            X, Y = (M.x(mid), M.y(c + d)) if h else (M.x(c + d), M.y(mid))
            sides.append(region_at(X, Y))
        thin = [r is not None and r["area_m2"] < cfg["furniture_runs"]["narrow_region_m2"] and not r.get("names")
                for r in sides]
        if not any(thin) or b - a < 600:
            continue  # no unnamed narrow strip beside it (or too short): not furniture to draw
        sg = 1 if thin[0] else -1  # the wall of the strip lies on this side
        names = " ".join(n for r in sides if r for n in r.get("names", []))
        entrance = any(k in names for k in ("玄関", "ホール", "土間"))
        depth = fd["entrance_depth_mm"] if entrance else fd["cupboard_depth_mm"]

        def on_gray(t, d):
            X, Y = (M.x(t), M.y(c + sg * d)) if h else (M.x(c + sg * d), M.y(t))
            X, Y = int(round(X)), int(round(Y))
            if not (1 <= Y < gray.shape[0] - 1 and 1 <= X < gray.shape[1] - 1):
                return False
            return gray[Y - 1:Y + 2, X - 1:X + 2].mean() > 0.5

        # the wall's near face: along the stretch, the farthest start of a gray run (>= 100 mm thick)
        # within reach (the appliance grays on the way are nearer)
        hits = []
        for t in np.arange(a + 150, b - 150, 100):
            best = None
            for d in np.arange(0, depth + 250, 12.5):
                if on_gray(t, d) and not on_gray(t, d - 12.5) and all(on_gray(t, d + k * 12.5) for k in range(1, 8)):
                    best = d
            if best is not None:
                hits.append(best)
        face = float(np.median(hits)) if len(hits) >= 3 else float(depth)
        dm = face - depth / 2  # mid-depth of the body

        def end_face(t0, step):  # end of the first gray run (>= 4 samples) met walking in from outside
            t, run, miss = t0, 0, 0
            for _ in range(80):
                if on_gray(t, dm):
                    run, miss = run + 1, 0
                elif run >= 4:
                    miss += 1
                    if miss >= 4:  # (thin dark outline lines split a band: only a real gap ends it)
                        return t - step * miss
                else:
                    run = 0
                t += step
            return None

        a_end = end_face(a - 100, 12.5)
        b_end = end_face(b + 100, -12.5)
        a0 = a_end if a_end is not None and abs(a_end - a) < 250 else a
        b0 = b_end if b_end is not None and abs(b_end - b) < 250 else b
        # snap to the model: the faces are exactly 65 from the wall centre lines (the image measure was
        # 10-30 mm off, the furniture sank into a wall or stood off it; user 11/8)
        board = cfg["offsets_mm"]["board_face_inside"]
        back = [w_ for w_ in walls if w_.h == h and abs(w_.c - (c + sg * face)) < 150 and w_.a - 150 <= a and b <= w_.b + 150]
        if back:
            w_ = min(back, key=lambda q: abs(q.c - (c + sg * face)))
            face = sg * (w_.c - c) - board
            dm = face - depth / 2
        across_ok = lambda w_, t: w_.h != h and w_.a - 200 <= c <= w_.b + 200 and abs(w_.c - t) < 200
        lo_w = [w_ for w_ in walls if across_ok(w_, a)]
        hi_w = [w_ for w_ in walls if across_ok(w_, b)]
        if lo_w:
            a0 = min(lo_w, key=lambda q: abs(q.c - a)).c + board
        if hi_w:
            b0 = min(hi_w, key=lambda q: abs(q.c - b)).c - board

        def pt(t, d):  # d: distance from the wall face, away from the wall
            return (t, c + sg * (face - d)) if h else (c + sg * (face - d), t)

        def box(t0, t1, dep, style, d0=0):  # dep = far depth; d0 = near depth (0 = on the wall face)
            for p, q in (((t0, d0), (t1, d0)), ((t0, dep), (t1, dep)), ((t0, d0), (t0, dep)), ((t1, d0), (t1, dep))):
                out.append(((pt(*p), pt(*q)), cur[0], col, style, "furniture"))

        def hatch(t0, t1, dep):  # the top's hatching: lines along the long side, 50 mm apart (user 11/7)
            d = fd["hatch_mm"]
            while d < dep - 1:
                out.append(((pt(t0, d), pt(t1, d)), cur[0], col, sty, "hatch"))
                d += fd["hatch_mm"]

        if entrance:
            cur[0] = lay_b
            low, tall = fd["entrance_low_mm"], fd["entrance_tall_mm"]
            xs = [pt(a0, 0)[0], pt(a0 + low + tall, depth)[0]]
            ys = [pt(a0, 0)[1], pt(a0 + low + tall, depth)[1]]
            BOXES.append((min(xs), min(ys), max(xs), max(ys)))
            bk_ = [0, sg] if h else [sg, 0]  # 壁の側
            EXPORT.append({"kind": "genkan_low", "rect": _rect(pt, a0, a0 + low, 0, depth), "back": bk_})
            EXPORT.append({"kind": "genkan_tall", "rect": _rect(pt, a0 + low, a0 + low + tall, 0, depth), "back": bk_})
            box(a0, a0 + low, depth, sty)
            hatch(a0, a0 + low, depth)
            box(a0 + low, a0 + low + tall, depth, sty)
            out.append(((pt(a0 + low, 0), pt(a0 + low + tall, depth)), cur[0], col, sty, "furniture"))  # one diagonal only (user 11/7)
            print(f"家具を描く: 玄関収納 {'横' if h else '縦'} {c} {round(a0)}〜{round(a0 + low + tall)}"
                  f"（{low}ハッチ＋{tall}対角線、奥行き{depth}、壁の面から）")
            continue
        n_units = (b0 - a - 910) / fd["unit_mm"]
        if b - a >= 3000 and abs(n_units - round(n_units)) < 0.12:
            cur[0] = lay
            g0 = fd["fridge_gap_mm"]  # 50 mm clear of the walls on every side
            bk_ = [0, sg] if h else [sg, 0]
            EXPORT.append({"kind": "fridge", "rect": _rect(pt, a0 + g0, a0 + g0 + fd["fridge_mm"], g0, g0 + fd["fridge_mm"]), "back": bk_})
            box(a0 + g0, a0 + g0 + fd["fridge_mm"], g0 + fd["fridge_mm"], dot, g0)
            c0 = a + 910
            cur[0] = lay_b
            box(c0, b0, depth, sty)
            n = max(1, round((b0 - c0) / fd["unit_mm"]))
            EXPORT.append({"kind": "cupboard", "rect": _rect(pt, c0, b0, 0, depth), "back": bk_, "units": n})
            for k in range(1, n):
                t = c0 + (b0 - c0) * k / n
                out.append(((pt(t, 0), pt(t, depth)), cur[0], col, sty, "furniture"))
            hatch(c0, b0, depth)
            print(f"家具を描く: 冷蔵庫 {'横' if h else '縦'} {c} {round(a0 + g0)}〜{round(a0 + g0 + fd['fridge_mm'])}（{fd['fridge_mm']}角、壁から{g0}）"
                  f"＋カップボード {round(c0)}〜{round(b0)}（奥行き{depth}、壁の面から）")
        elif b - a < 1000 and not (fd.get("fridge_not_hatched") and striped_strip(g, M, h, c, sg, a, b, face, fd)):
            cur[0] = lay
            g0 = fd["fridge_gap_mm"]
            EXPORT.append({"kind": "fridge", "rect": _rect(pt, a0 + g0, a0 + g0 + fd["fridge_mm"], g0, g0 + fd["fridge_mm"]), "back": [0, sg] if h else [sg, 0]})
            box(a0 + g0, a0 + g0 + fd["fridge_mm"], g0 + fd["fridge_mm"], dot, g0)
            print(f"家具を描く: 冷蔵庫 {'横' if h else '縦'} {c} {round(a0 + g0)}〜{round(a0 + g0 + fd['fridge_mm'])}")
        else:
            cur[0] = lay_b
            EXPORT.append({"kind": "cupboard", "rect": _rect(pt, a0, b0, 0, depth), "back": [0, sg] if h else [sg, 0], "units": 1})
            box(a0, b0, depth, sty)
            hatch(a0, b0, depth)
            print(f"家具を描く: カップボード {'横' if h else '縦'} {c} {round(a0)}〜{round(b0)}（奥行き{depth}、壁の面から）")
    return out


def furniture_from_plan(path, cfg):
    """編集画面で直した家具・造り付け（plan_to_jww.py が <階>_家具.json に書く）を、画像から見つけた時と同じ線で描く。
    項目：{kind, rect [x0,y0,x1,y1], back [壁の側の向き。なければ短い辺の側], units}。
    fridge は点線の四角、cupboard は四角＋ハッチング（units 個に区切る）、genkan_low は四角＋ハッチング、
    genkan_tall は四角＋対角線 1 本（壁の側の角から反対の角へ）。Returns extras lines (mm)."""
    fd = cfg.get("furniture_draw")
    if not (fd and Path(path).exists()):
        return []
    items = json.load(open(path, encoding="utf-8"))
    lay, col, sty, dot = fd["layer"], fd["color"], fd["style"], fd["dot_style"]
    lay_b = fd.get("built_in_layer", lay)
    out = []
    for it in items:
        x0, y0, x1, y1 = it["rect"]
        bk = it.get("back") or ([0, 1] if (x1 - x0) >= (y1 - y0) else [1, 0])  # なければ、長い辺を壁に沿わせる
        h = bk[1] != 0  # 壁が横（壁の線の y が決まる）
        sg = bk[1] if h else bk[0]
        t0, t1 = (x0, x1) if h else (y0, y1)
        face = (y1 if sg > 0 else y0) if h else (x1 if sg > 0 else x0)
        depth = abs(((y1 - y0) if h else (x1 - x0)))
        pt = (lambda t, d: (t, face - sg * d)) if h else (lambda t, d: (face - sg * d, t))
        kind = it["kind"]
        layer = lay if kind == "fridge" else lay_b
        style = dot if kind == "fridge" else sty

        def edge(p, q, st=None, k="furniture"):
            out.append(((pt(*p), pt(*q)), layer, col, st or style, k))
        for p, q in (((t0, 0), (t1, 0)), ((t0, depth), (t1, depth)), ((t0, 0), (t0, depth)), ((t1, 0), (t1, depth))):
            edge(p, q)
        if kind in ("cupboard", "genkan_low"):
            d = fd["hatch_mm"]
            while d < depth - 1:
                edge((t0, d), (t1, d), sty, "hatch")
                d += fd["hatch_mm"]
            n = int(it.get("units") or 1)
            for k in range(1, n):
                t = t0 + (t1 - t0) * k / n
                edge((t, 0), (t, depth), sty)
        elif kind == "genkan_tall":
            edge((t0, 0), (t1, depth), sty)  # 対角線は 1 本だけ（user 11/7）
    return out


def find_entrance_runs(det, img_path, base_path, cfg):
    """The drawing's 玄関収納 (found once; the door shift and the drawing both use it)."""
    key = (img_path, base_path)
    if ENT_RUNS and ENT_RUNS[0] == key:
        return ENT_RUNS[1]
    names_p, ops_p = base_path + "_部屋名.json", base_path + "_openings.json"
    runs = []
    if cfg.get("furniture_draw") and Path(names_p).exists() and Path(ops_p).exists():
        import entrance_storage as ES
        names = json.load(open(names_p, encoding="utf-8"))
        ops = json.load(open(ops_p, encoding="utf-8"))
        ops = ops["openings"] if isinstance(ops, dict) else ops
        runs = ES.detect(img_path, det, names, ops, cfg)
    ENT_RUNS[:] = [key, runs]
    return runs


def entrance_storage_symbols(det, img_path, base_path, cfg, walls=()):
    """玄関収納を、図面の絵から見つけて描く（user 11/8〜: 壁を外した所だけでなく、図面にあるものを全部）。
    見つけ方は scripts/4_読み取り・作図/entrance_storage.py（400の倍数のユニット、低＝ハッチング、トール＝対角線1本）。
    場所は壁の面（壁芯から65）に合わせ、奥行き400。すでに furniture_symbols が描いた所（BOXES）は飛ばす。
    Returns extras lines (mm)."""
    fd = cfg.get("furniture_draw")
    names_p, ops_p = base_path + "_部屋名.json", base_path + "_openings.json"
    if not (fd and Path(names_p).exists() and Path(ops_p).exists()):
        return []
    import entrance_storage as ES
    runs = find_entrance_runs(det, img_path, base_path, cfg)
    board = cfg["offsets_mm"]["board_face_inside"]
    depth, unit = fd["entrance_depth_mm"], ES.UNIT
    lay_b, col, sty = fd.get("built_in_layer", fd["layer"]), fd["color"], fd["style"]
    out = []
    for r in runs:
        h, c = bool(r["horizontal"]), r["c_mm"]
        # the wall the body leans on: parallel, its face (65 from the centre) about 400 from the body's far side
        cand = [w for w in walls if w.h == h and w.a - 300 <= (r["a_mm"] + r["b_mm"]) / 2 <= w.b + 300
                and 150 <= abs(w.c - c) <= 400]
        if cand:
            w = min(cand, key=lambda q: abs(abs(q.c - c) - (board + depth / 2)))
            sg = 1 if w.c > c else -1  # the wall lies on this side
            face = w.c - sg * board  # the wall's board face (model)
        else:
            # no wall in the model there (it was taken out, e.g. under a stair): the drawing's gray band is the wall
            w = None
            sg = r["wall_side"]
            face = round((c + sg * depth / 2) / 25.0) * 25.0
        far = face - sg * depth
        # along the wall: a unit end meets a wall across it (centre +- 65) when one is near
        a0 = r["a_mm"]
        for q in walls:
            if q.h != h and q.a - 200 <= c <= q.b + 200 and abs(q.c - a0) < 250:
                a0 = q.c + board if q.c < a0 + 125 and abs(q.c + board - a0) < 250 else a0
        if a0 == r["a_mm"]:
            a0 = round(a0 / 25.0) * 25.0
        spans, t = [], a0
        for kind, t0, t1 in r["units"]:
            ln = max(unit, round((t1 - t0) / unit) * unit)
            spans.append((kind, t, t + ln))
            t += ln
        x0, x1 = a0, t
        pt = (lambda along, across: (along, across)) if h else (lambda along, across: (across, along))
        bx = [pt(x0, face), pt(x1, far)]
        box_ = (min(bx[0][0], bx[1][0]), min(bx[0][1], bx[1][1]), max(bx[0][0], bx[1][0]), max(bx[0][1], bx[1][1]))
        if any(min(box_[2], b[2]) - max(box_[0], b[0]) > 50 and min(box_[3], b[3]) - max(box_[1], b[1]) > 50 for b in BOXES):
            continue  # (already drawn from the stretch taken out of the wall)
        BOXES.append(box_)
        for kind, t0, t1 in spans:
            bx_ = [pt(t0, face), pt(t1, far)]
            EXPORT.append({"kind": "genkan_low" if kind == "低" else "genkan_tall",
                           "rect": [round(min(bx_[0][0], bx_[1][0]), 1), round(min(bx_[0][1], bx_[1][1]), 1), round(max(bx_[0][0], bx_[1][0]), 1), round(max(bx_[0][1], bx_[1][1]), 1)],
                           "back": [0, sg] if h else [sg, 0]})
        for kind, t0, t1 in spans:
            for p, q in (((t0, face), (t1, face)), ((t0, far), (t1, far)), ((t0, face), (t0, far)), ((t1, face), (t1, far))):
                out.append(((pt(*p), pt(*q)), lay_b, col, sty, "furniture"))
            if kind == "低":
                d = fd["hatch_mm"]
                while d < depth - 1:
                    across = face - sg * d
                    out.append(((pt(t0, across), pt(t1, across)), lay_b, col, sty, "hatch"))
                    d += fd["hatch_mm"]
            else:
                out.append(((pt(t0, face), pt(t1, far)), lay_b, col, sty, "furniture"))  # one diagonal only (user 11/7)
        print(f"玄関収納を描く（図面から）: {'横' if h else '縦'} 壁{('%g' % w.c) if w else 'なし（図面の灰色の帯）'} 面{face:g} {x0:g}〜{x1:g} "
              + "＋".join(f"{'ハッチ' if k == '低' else '対角線'}{b - a:g}" for k, a, b in spans))
    return out


def _kind(lines, kind):
    """足す線に線の種類（line_styles のキー）を付ける。すでに付いている線はそのまま"""
    return [ex if len(ex) > 4 else (*ex, kind) for ex in lines]


def dot_under_boxes(extras, cfg):
    """The 框 shows through a 玄関収納 on the plan, but Jw_cad does not draw it through: only the part
    overlapping the storage is dotted (user 11/7). Splits the 框 lines at the boxes."""
    pc, fd = cfg["placement"], cfg.get("furniture_draw")
    if not (BOXES and fd):
        return extras
    from shapely.geometry import box as sbox
    out = []
    for ex in extras:
        (p, q), layer, color, style = ex[:4]
        kind = ex[4:]  # 線の種類（line_styles）。あればそのまま付けて返す
        if (layer, color, style) != (pc["kamachi_layer"], pc["kamachi_color"], pc["kamachi_style"]):
            out.append(ex)
            continue
        seg = LineString([p, q])
        inside = unary_union([sbox(*b) for b in BOXES])
        for part, dotted in ((seg.difference(inside), False), (seg.intersection(inside), True)):
            for g in getattr(part, "geoms", [part]):
                if g.length > 1 and g.geom_type == "LineString":
                    out.append(((g.coords[0], g.coords[-1]), layer, color, fd["dot_style"] if dotted else style, *kind))
    return out
