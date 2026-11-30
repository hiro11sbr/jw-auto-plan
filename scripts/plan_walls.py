"""壁を読み込んで整える（家具の線を除く・下がり壁・すき間を埋める・外周を閉じる・節点と外形）（make_plan.py から分けた。11/23）"""
import json, os
import math
import sys
from collections import defaultdict

from pathlib import Path

import cv2
import ezjww
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import jp_text  # noqa: E402
from place_fittings import WINDOWS as pf_WINDOWS  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import polygonize, unary_union  # noqa: E402
from plan_base import CLOSE_GRIDS, CLOSE_RATIO, EPS, FURN, Wall, cfg_spur_max_mm, merge_collinear  # noqa: E402,F401


def bare_lines(data, img_path, ops_path, cfg):
    """Interior walls with no gray fill along their centre and no fitting on them: a thin line
    between two walls taken for a fitting (プラン4 1F: the line between the shelves of a 物入 and
    the edge of a kitchen counter; プラン5 1F: the edges of a 玄関収納's hatching; 10/27). A real
    wall is a gray band; a fitting's gap is white but has a fitting. Returns the indices to drop."""
    from opening_detect import Mapper
    c = cfg["grid_detection"]
    lo, hi = data["gray_range"]
    img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR).astype(int)
    H, W, _ = img.shape
    M = Mapper(data, cfg["input"]["grid_mm"])
    ops = []
    if Path(ops_path).exists():
        ops = json.load(open(ops_path, encoding="utf-8"))
        ops = [o for o in (ops["openings"] if isinstance(ops, dict) else ops) if not o.get("rejected")]
    out = set()
    for i, w in enumerate(data["walls"]):
        if w["type"] != "interior":
            continue
        (x1, y1), (x2, y2) = w["p1"], w["p2"]
        h = abs(y1 - y2) < EPS
        a, b = sorted((x1, x2) if h else (y1, y2))
        line = y1 if h else x1
        if any(o["horizontal"] == h and abs((o["p1_mm"][1] if h else o["p1_mm"][0]) - line) < 50
               and a - 50 <= min(o["p1_mm"][0 if h else 1], o["p2_mm"][0 if h else 1])
               and max(o["p1_mm"][0 if h else 1], o["p2_mm"][0 if h else 1]) <= b + 50 for o in ops):
            continue
        ok = n = 0
        for t in np.arange(a + 80, b - 80, 15):
            X, Y = (M.x(t), M.y(line)) if h else (M.x(line), M.y(t))
            X, Y = int(round(X)), int(round(Y))
            if not (1 <= X < W - 1 and 1 <= Y < H - 1):
                continue
            n += 1
            win = img[Y - 1:Y + 2, X - 1:X + 2].reshape(-1, 3)
            ok += sum(lo <= p.mean() <= hi and p.max() - p.min() <= 20 for p in win) >= 5
        if n and ok / n < c["bare_line_max_gray"]:
            out.add(i)
            FURN.append((h, line, a, b))
            print(f"灰色の帯のない線（建具もない）: 壁を外す {'横' if h else '縦'} {line} {a}〜{b}（灰{ok / n:.2f}）")
    return out


def load_walls(path, grid, drop=()):
    data = json.load(open(path, encoding="utf-8"))
    walls = []
    for i, w in enumerate(data["walls"]):
        if i in drop:
            continue
        # (walls fixed by the dimensions (dim_walls.py) keep their exact position: 間崩れ)
        snap = (lambda v: v) if w.get("exact") else (lambda v: round(v / grid) * grid)
        p1 = tuple(snap(v) for v in w["p1"])
        p2 = tuple(snap(v) for v in w["p2"])
        if p1 != p2 and (abs(p1[0] - p2[0]) < EPS or abs(p1[1] - p2[1]) < EPS):
            walls.append(Wall(p1, p2, w["type"] == "exterior"))
    return merge_collinear(walls), data


def drop_furniture_lines(walls, ops_path, cfg):
    """A UB door wider than any UB door is a furniture line read as a fitting (プラン3 1F x=5005:
    a counter's edge with a diagonal, 1688 wide, between two wall stubs; the user's correction
    has no wall there, 10/27). The wall between the crossing walls on either side is taken out
    (in place in walls). Returns the numbers of those openings."""
    if not Path(ops_path).exists():
        return set()
    max_w = cfg["placement"]["ub_door_max_mm"]
    out = set()
    data = json.load(open(ops_path, encoding="utf-8"))
    for o in (data["openings"] if isinstance(data, dict) else data):
        if o.get("rejected") or o["kind"] != "ub_door" or o["wall_type"] != "interior" or o["width_mm"] <= max_w:
            continue
        h = o["horizontal"]
        line = o["p1_mm"][1] if h else o["p1_mm"][0]
        a, b = sorted((o["p1_mm"][0], o["p2_mm"][0]) if h else (o["p1_mm"][1], o["p2_mm"][1]))
        cross = [w.c for w in walls if w.h != h and w.a - EPS <= line <= w.b + EPS]
        lo = max((c for c in cross if c <= a + 10), default=None)
        hi = min((c for c in cross if c >= b - 10), default=None)
        if lo is None or hi is None:
            continue
        for w in [w for w in walls if w.h == h and abs(w.c - line) < 1 and w.a < hi and w.b > lo]:
            walls.remove(w)
            for s, e in ((w.a, lo), (hi, w.b)):
                if e - s > EPS:
                    walls.append(Wall(w.pt(s), w.pt(e), w.ext))
        out.add(o["no"])
        print(f"家具の線（UBドアには広すぎる 幅{o['width_mm']}）: 壁を外す {'横' if h else '縦'} {line} {lo}〜{hi}")
    return out


def sagari_walls(walls, path, cfg):
    """下がり壁（<階>_下がり壁.json、sagari_detect.py）：そこに壁と読んだ所があれば外す（下がり壁は床まで無い）。
    返す：下がり壁のリスト（描くのは sagari_lines）。user 11/18 の 97"""
    if not Path(path).exists() or not cfg.get("sagari_kabe", {}).get("use", False):
        return []
    sk = json.load(open(path, encoding="utf-8"))
    for s_ in sk:
        h, line, lo, hi = s_["horizontal"], s_["line_mm"], s_["a_mm"], s_["b_mm"]
        for w in [w for w in walls if w.h == h and abs(w.c - line) < 1 and w.a < hi - 1 and w.b > lo + 1]:
            walls.remove(w)
            for a_, b_ in ((w.a, lo), (hi, w.b)):
                if b_ - a_ > EPS:
                    walls.append(Wall(w.pt(a_), w.pt(b_), w.ext))
            print(f"下がり壁の所の壁を外す: {'横' if h else '縦'} {line} {max(w.a, lo):.0f}〜{min(w.b, hi):.0f}")
    return sk


def sagari_lines(sk, walls, cfg):
    """下がり壁の線：芯から ±offset_mm（幅130）の点線。両端は、ぶつかる壁の石膏ボードの面で止める。柱は置かない"""
    sc = cfg["sagari_kabe"]
    off, face = sc["offset_mm"], cfg["offsets_mm"]["board_face_inside"]
    rects = unary_union([w.rect(face) for w in walls]) if walls else None
    out = []
    for s_ in sk:
        h, line, lo, hi = s_["horizontal"], s_["line_mm"], s_["a_mm"], s_["b_mm"]
        # 端は、読み取りで壁の芯に合わせてある（sagari_detect.py）。描く線は、壁の面で切る
        lo2, hi2 = lo, hi
        for d in (-off, off):
            c = line + d
            seg = LineString([(lo2, c), (hi2, c)] if h else [(c, lo2), (c, hi2)])
            if rects is not None:
                seg = seg.difference(rects)
            for part in getattr(seg, "geoms", [seg]):
                if part.length > 1:
                    out.append(((part.coords[0], part.coords[-1]), sc["layer"], sc["color"], sc["style"]))
        print(f"下がり壁を描く: {'横' if h else '縦'} {line} {lo2:.0f}〜{hi2:.0f}（幅{2 * off:g}・点線）")
    return out


def fill_wall_gaps(walls, ops_path, cfg):
    """壁の小さなすき間をうめる (user 11/11, プラン3 2F: トイレの上の壁に455のすき間が残り、外周が
    閉じていなかった。そこは天井点検口の記号が壁の線に重なっていて、壁が読めなかった所)。
    同じ線上にある内壁と内壁のすき間が max_mm 以下で、そこに建具（見つかったもの）がなければ、壁でつなぐ。
    戸のない出入口は910なので、455以下なら壁として扱う。"""
    mx = cfg.get("wall_gap_fill", {}).get("max_mm")
    if not mx:
        return 0
    ops = []
    if Path(ops_path).exists():
        data = json.load(open(ops_path, encoding="utf-8"))
        ops = [o for o in (data["openings"] if isinstance(data, dict) else data) if not o.get("rejected")]
    n = 0
    for w in list(walls):
        if w.ext:
            continue
        for v in walls:
            if v is w or v.ext or v.h != w.h or abs(v.c - w.c) > 1 or v.a < w.b - EPS:
                continue
            gap = v.a - w.b
            if gap < EPS or gap > mx + EPS:
                continue
            hit = False
            for o in ops:
                if (o["p1_mm"][1] if w.h else o["p1_mm"][0]) is None:
                    continue
                oc = o["p1_mm"][1] if w.h else o["p1_mm"][0]
                oa, ob = sorted((o["p1_mm"][0], o["p2_mm"][0]) if w.h else (o["p1_mm"][1], o["p2_mm"][1]))
                if abs(oc - w.c) < 1 and oa < v.a and ob > w.b:
                    hit = True
            if hit:
                continue
            walls.append(Wall(w.pt(w.b), w.pt(v.a), False))
            n += 1
            print(f"壁のすき間をうめる（{gap:g}）: {'横' if w.h else '縦'} {w.c:g}  {w.b:g}〜{v.a:g}")
            break
    if n:
        walls[:] = merge_collinear(walls)
    return n


def close_exterior(walls, cfg):
    """外壁は必ず外周を閉じる (user 11/7: プラン3 2F, the WIC's underside on the balcony side was
    open). An exterior wall's end that touches no other exterior wall is a loose end; two loose ends facing
    each other on one line (within max_gap_mm) are joined by an exterior wall, when the new wall
    crosses no wall. Returns the new walls: they are added after the outline is taken and the walls
    are classified (closing first would change the outline and turn the stub walls out toward a
    balcony into interior walls, プラン3 2F, user 11/7)."""
    c = cfg.get("exterior_close")
    if not c:
        return []
    added = []
    lines = [LineString([w.pt(w.a), w.pt(w.b)]) for w in walls]
    loose = []
    for i, w in enumerate(walls):
        if not w.ext:
            continue
        for t in (w.a, w.b):
            pt = Point(*w.pt(t))
            if not any(j != i and walls[j].ext and lines[j].distance(pt) < 1.0 for j in range(len(walls))):
                loose.append((w.pt(t), w))
    done = set()
    for i, (p, wp) in enumerate(loose):
        for j in range(i + 1, len(loose)):
            q, wq = loose[j]
            horizontal = abs(p[1] - q[1]) < 1.0
            if not (horizontal or abs(p[0] - q[0]) < 1.0) or wp is wq:
                continue
            if horizontal == wp.h or horizontal == wq.h:
                continue  # the closing wall runs across the two walls' ends, not along them
            gap = abs(p[0] - q[0]) if horizontal else abs(p[1] - q[1])
            if gap < 1.0 or gap > c["max_gap_mm"] or (i, j) in done:
                continue
            seg = LineString([p, q])
            if any(seg.intersection(l).length > 0 or (seg.crosses(l)) for l in lines):
                continue
            added.append(Wall(p, q, True))
            lines.append(seg)
            done.add((i, j))
            print(f"外壁を閉じる（端がつながっていない2点を結ぶ）: {p} - {q}")
    return added


def stair_foot_openings(walls, walls_path, cfg):
    """An opening beside the end of a stair's core line (the winders / the first steps) is the
    stair's open foot, not a door: the winders' diagonals fanning out from the stair wall's end
    were read as a 折戸's V (プラン5 1F x=910, UP; 10/27). Its wall part is taken out (in place
    in walls). Returns the numbers of those openings. A door under the stair stands beside the
    run of the core, not beyond its end."""
    ops_path = walls_path.replace("_walls.json", "_openings.json")
    edges_path = walls_path.replace("_walls.json", "_edges.json")
    if not (Path(ops_path).exists() and Path(edges_path).exists()):
        return set()
    det = json.load(open(walls_path, encoding="utf-8"))
    (_sx, _ix, nx0, _), (_sy, _iy, _, ny1) = det["fits"]["x"], det["fits"]["y"]
    grid, half = cfg["input"]["grid_mm"], cfg["input"]["half_grid_mm"]
    reach = cfg["placement"]["stair_foot_reach_mm"]
    cores = {}  # (h, line mm) -> [along mm of each core edge's ends]
    for e in json.load(open(edges_path, encoding="utf-8")):
        if not e.get("stair"):
            continue
        if e["h"]:
            line, t = (ny1 - e["line"]) * grid, (e["step"] - nx0) * grid
            cores.setdefault((True, line), []).extend((t, t + grid))
        else:
            line, t = (e["line"] - nx0) * grid, (ny1 - e["step"]) * grid
            cores.setdefault((False, line), []).extend((t, t - grid))
    data = json.load(open(ops_path, encoding="utf-8"))
    out = set()
    for o in (data["openings"] if isinstance(data, dict) else data):
        # (only a 折戸, the kind the winders' fan is taken for: a sliding door beside the top of a
        # stair is real, プラン3 2F)
        if o.get("rejected") or o["kind"] not in cfg["placement"]["stair_foot_kinds"] or o["wall_type"] != "interior":
            continue
        h = o["horizontal"]
        line = o["p1_mm"][1] if h else o["p1_mm"][0]
        a, b = sorted((o["p1_mm"][0], o["p2_mm"][0]) if h else (o["p1_mm"][1], o["p2_mm"][1]))
        for (ch, cl), ts in cores.items():
            c0, c1 = min(ts), max(ts)
            # parallel, within reach of the core line, and running past one end of the core
            # (プラン5: the core ends at about 5020, the opening runs 4674〜5430)
            if ch != h or not 0 < abs(cl - line) <= reach:
                continue
            if not (a < c0 - 100 < b or a < c1 + 100 < b):
                continue
            lo = math.floor((a + 10) / half) * half
            hi = math.ceil((b - 10) / half) * half
            for w in [w for w in walls if w.h == h and abs(w.c - line) < 1 and w.a < hi and w.b > lo]:
                walls.remove(w)
                for s, e in ((w.a, lo), (hi, w.b)):
                    if e - s > EPS:
                        walls.append(Wall(w.pt(s), w.pt(e), w.ext))
            out.add(o["no"])
            print(f"階段の上り口（建具なし・壁を開ける）: {'横' if h else '縦'} {line} {lo}〜{hi}（{o['kind']}）")
            break
    return out


def nodes_of(walls):
    """Every endpoint and crossing, with its arms (directions of wall leaving the point)."""
    pts = set()
    for w in walls:
        pts.add(w.pt(w.a))
        pts.add(w.pt(w.b))
    hs = [w for w in walls if w.h]
    vs = [w for w in walls if not w.h]
    for h in hs:
        for v in vs:
            if h.a - EPS <= v.c <= h.b + EPS and v.a - EPS <= h.c <= v.b + EPS:
                pts.add((v.c, h.c))
    nodes = {}
    for p in pts:
        arms = set()
        for w in walls:
            if not w.contains(p):
                continue
            t = p[0] if w.h else p[1]
            if t > w.a + EPS:
                arms.add("W" if w.h else "S")
            if t < w.b - EPS:
                arms.add("E" if w.h else "N")
        nodes[p] = arms
    return nodes


# ---------------------------------------------------------------- footprint / offsets
def footprint_of(walls):
    # outline of all enclosed areas, so an exterior wall misread as interior still closes the outline
    lines = [LineString([w.pt(w.a), w.pt(w.b)]) for w in walls]
    polys = list(polygonize(unary_union(lines)))
    if not polys:
        raise SystemExit("exterior walls do not form a closed outline")
    fp = unary_union(polys)
    if fp.geom_type == "MultiPolygon":
        fp = max(fp.geoms, key=lambda g: g.area)
    fp = Polygon(fp.exterior)
    # an outline that does not close all round (プラン4 1F 玄関/porch, プラン3 2F) leaves only
    # one block as the footprint: close gaps up to CLOSE_GRIDS x 455 and take that shape when it
    # is clearly larger (same rule as grid_detect.settle_outline)
    R = CLOSE_GRIDS * 455 / 2
    closed = unary_union(lines).buffer(R, join_style=2)
    if closed.geom_type == "MultiPolygon":
        closed = max(closed.geoms, key=lambda g: g.area)
    closed = Polygon(closed.exterior).buffer(-R, join_style=2)
    if closed.geom_type == "MultiPolygon":
        closed = max(closed.geoms, key=lambda g: g.area)
    if not closed.is_empty and fp.area < CLOSE_RATIO * closed.area:
        snap = lambda v: round(v / 227.5) * 227.5  # noqa: E731  back on the grid
        fp = Polygon([(snap(x), snap(y)) for x, y in closed.exterior.coords]).buffer(0)
    return fp


def classify_boundary(walls, fp):
    ring = fp.exterior
    for w in walls:
        seg = LineString([w.pt(w.a), w.pt(w.b)])
        w.ext = ring.buffer(1).contains(seg)
    # an exterior wall that lies along the outline but sticks out past it for one short stretch (a
    # stub toward a balcony, at most spur_max long) is exterior as a whole: the 910 stub under the
    # ホール's balcony side of プラン3 2F was drawn as an interior wall (user 11/7). Walls that run
    # inside the outline, or lie wholly off it, keep the old reading.
    if cfg_spur_max_mm():
        inside = fp.buffer(-1)
        band = ring.buffer(1)
        for w in walls:
            if w.ext or not w.ext_in:
                continue
            seg = LineString([w.pt(w.a), w.pt(w.b)])
            if inside.intersects(seg) and seg.intersection(inside).length >= 1.0:
                continue
            on = seg.intersection(band)
            if on.is_empty or on.length < 1.0:
                continue  # wholly off the outline: old reading
            off = seg.length - on.length
            if 800.0 <= off <= cfg_spur_max_mm() + 1.0:  # (one 910 module: a stub, not a short return)
                w.ext = True
                print(f"外壁の短い突き出し（{off:.0f}mm）も外壁にする: {w.pt(w.a)} - {w.pt(w.b)}")
