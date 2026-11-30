"""壁の面の線（オフセット）・ポーチ・柱・間柱・ふかし（make_plan.py から分けた。11/23）"""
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
from plan_base import ENTRANCE_WORDS, EPS, FURN, INTERIOR_DOORS, covered, node_kind, rings_to_edges, simplify_edges  # noqa: E402,F401


def stud_lines(walls, cols, fits, cfg, placements=()):
    """間柱 (user 11/7): 105 x 45 inside the walls, on the 455 grid, where no 柱 stands, with one
    diagonal. 105 runs across the wall, 45 along it. Not inside an opening (a door's / window's
    span) and not beside a column.
    Beside a door: where the bay holds room for a stud beyond the frame (bay - 130 - frame width
    >= 45), a stud stands against the frame's free end: 735 in 910, 1190 in 1365, 1645 in 1820
    fit exactly with a stud at one column (1820 - 130 - 45 = 1645); a door with a few mm clearance
    (1644) or much room is drawn with the stud pushed to the door side (user 11/7).
    Returns extras lines (mm)."""
    sc = cfg.get("stud")
    if not sc:
        return []
    grid = cfg["input"]["grid_mm"]
    lay = cfg["layers"]["wall"]
    out = []
    la, dp = sc["along_mm"] / 2, sc["depth_mm"] / 2
    near = cfg["column"]["size_mm"] / 2 + la + sc["column_gap_mm"]
    board = cfg["offsets_mm"]["board_face_inside"]
    placed = []  # (wall id, t)

    def draw(w, t):
        if w.h:
            r = [(t - la, w.c - dp), (t + la, w.c - dp), (t + la, w.c + dp), (t - la, w.c + dp)]
        else:
            r = [(w.c - dp, t - la), (w.c + dp, t - la), (w.c + dp, t + la), (w.c - dp, t + la)]
        for i in range(4):
            out.append(((r[i], r[(i + 1) % 4]), lay["layer"], lay["structure_color"], lay["style"]))
        out.append(((r[0], r[2]), lay["layer"], lay["structure_color"], lay["style"]))  # one diagonal
        placed.append((id(w), t))

    seen = set()
    for w in walls:
        # a wall whose start sits on a 227.5 line (a 間崩し): the studs follow the wall's own grid
        phase = w.a % grid
        phase = phase if abs(phase - cfg["input"]["half_grid_mm"]) < 1.0 else 0.0
        t = math.ceil((w.a - phase - 1e-6) / grid) * grid + phase
        while t <= w.b + 1e-6:
            x, y = w.pt(t)
            key = (round(x), round(y))
            ok = key not in seen
            seen.add(key)
            if ok and any(math.hypot(x - cx, y - cy) < near for cx, cy in cols):
                ok = False
            if ok and any(f[0] == w.h and abs(f[1] - w.c) < 100 and f[2] - sc["opening_gap_mm"] <= t <= f[3] + sc["opening_gap_mm"]
                          for f in fits):
                ok = False
            if ok and (t - w.a < near or w.b - t < near):
                ok = False  # (a wall end carries a column)
            if ok:
                draw(w, t)
            t += grid
    # beside the doors
    for pl in placements:
        if pl["word"] not in INTERIOR_DOORS:
            continue
        h, L = pl["horizontal"], pl["line"]
        lo, hi = pl["span"]
        w = next((w for w in walls if w.h == h and abs(w.c - L) < EPS and w.a - 1 <= lo and hi <= w.b + 1), None)
        if w is None:
            continue
        along = [(c[0] if h else c[1]) for c in cols if abs((c[1] if h else c[0]) - L) < 1]
        left = [t for t in along if t <= lo + 1]
        right = [t for t in along if t >= hi - 1]
        if not left or not right:
            continue
        gl, gr = lo - (max(left) + board), (min(right) - board) - hi
        # beside a 両開き the stud stands 12.5 off the frame: the 石膏ボード goes between (user 11/12, プラン4)
        off_ = sc.get("double_door_gap_mm", 12.5) if pl["word"] == "両開き" else 0
        for gap, t_c in ((gl, lo - la - off_), (gr, hi + la + off_)):
            # (the stud may touch the column face: the 12.5 board beside the column is not in its way, user 11/12)
            if gap + (12.5 if off_ else 0) >= sc["along_mm"] + off_ - sc["door_gap_tol_mm"]:
                if any(pid == id(w) and abs(t - t_c) < sc["along_mm"] for pid, t in placed):
                    continue
                draw(w, t_c)
    return out


def furring_offsets(offsets, placements, cols, cfg):
    """壁のふかし (user 11/8): a frame deeper than 155 (the 192 of the 3枚連動片引戸) is set with its
    slide side's face 12.5 proud of the board face; the other side (the 中方立 side) stands out further
    and the wall is built out there. The wall lies on both sides of the door (never across it): the
    board-face line on the 中方立 side moves out to where the frame stands 12.5 proud of it, from each
    frame end to the next column line, with returns back to the board face at the column lines. The
    column-face line (52.5) is not moved, so the board face and the 52.5 line are drawn apart."""
    fc = cfg.get("furring")
    if not fc or not placements:
        return offsets
    board = cfg["offsets_mm"]["board_face_inside"]
    proud = fc["proud_mm"]
    lay = cfg["layers"]["wall"]
    out = list(offsets)
    for pl in placements:
        wc = fc["words"].get(pl["word"])
        if not wc:
            continue
        depth = wc["depth_mm"]
        h, L = pl["horizontal"], pl["line"]
        lo, hi = pl["span"]
        d_plus = pl["sy"] if h else -pl["sy"]  # model direction of the block's local +y (the 中方立 side)
        new_face = -(board + proud) + depth - proud
        c_old, c_new = L + d_plus * board, L + d_plus * new_face
        along = [(c[0] if h else c[1]) for c in cols if abs((c[1] if h else c[0]) - L) < 1]
        left = [t for t in along if t <= lo + 1]
        right = [t for t in along if t >= hi - 1]
        # the 中方立 stands post_mm from the frame's left end (the block's local left: the model's low end when
        # the block runs along +, else the high end); the built-out wall runs from the 中方立 to the column line
        pw_ = wc.get("post_w_mm", 24.0)
        post = (lo + wc["post_mm"] + pw_) if pl["sx"] == 1 else (hi - wc["post_mm"] - pw_)  # (stop before the post: its far face)
        zones = [(max(left) if left else lo, lo), (post, min(right) if right else hi)] if pl["sx"] == 1 else                 [(max(left) if left else lo, post), (hi, min(right) if right else hi)]
        kept = []
        for (p, q), c, lb in out:
            on_old = lb == "石膏ボード面" and abs((p[1] if h else p[0]) - c_old) < 0.5 and abs((q[1] if h else q[0]) - c_old) < 0.5
            if not on_old:
                kept.append(((p, q), c, lb))
                continue
            a_, b_ = sorted((p[0], q[0]) if h else (p[1], q[1]))
            cuts = [(a_, b_)]
            for za, zb in zones:  # the part of this line inside a zone beside the door is replaced
                nxt = []
                for s_, e_ in cuts:
                    if e_ <= za or s_ >= zb:
                        nxt.append((s_, e_))
                        continue
                    if s_ < za:
                        nxt.append((s_, za))
                    if e_ > zb:
                        nxt.append((zb, e_))
                cuts = nxt
            for s_, e_ in cuts:
                if e_ - s_ > 0.5:
                    kept.append((((s_, c_old), (e_, c_old)) if h else ((c_old, s_), (c_old, e_)), c, lb))
            for za, zb in zones:
                s_, e_ = max(za, a_), min(zb, b_)
                if e_ - s_ > 0.5:
                    kept.append((((s_, c_new), (e_, c_new)) if h else ((c_new, s_), (c_new, e_)), c, lb))
        out = kept
        # the board surface between the 中方立 and the frame's far end: a plain line; and the board thickness
        # (12.5) behind each built-out line (user 11/8)
        d_end = (post, hi) if pl["sx"] == 1 else (lo, post)
        if d_end[1] - d_end[0] > 0.5:
            out.append((((d_end[0], c_old), (d_end[1], c_old)) if h else ((c_old, d_end[0]), (c_old, d_end[1])), lay["finish_color"], "石膏ボード面"))
        c_thick = c_new - d_plus * 12.5  # the board's thickness lies behind its surface, toward the wall centre
        for za, zb in zones:
            if zb - za > 0.5:
                out.append((((za, c_thick), (zb, c_thick)) if h else ((c_thick, za), (c_thick, zb)), lay["structure_color"], "ボード厚み"))
    return out


def drop_end_caps(edges, walls, nodes, d):
    """Remove the short cap edge across a free wall end (材料の小口線は描かない)."""
    caps = []
    for w in walls:
        for t in (w.a, w.b):
            p = w.pt(t)
            if node_kind(nodes.get(p, set())) == "end":
                caps.append((w.h, p))
    keep = []
    for e in edges:
        (x1, y1), (x2, y2) = e
        drop = False
        for h, (px, py) in caps:
            if h and abs(x1 - px) < EPS and abs(x2 - px) < EPS and \
                    min(y1, y2) >= py - d - EPS and max(y1, y2) <= py + d + EPS:
                drop = True
            if not h and abs(y1 - py) < EPS and abs(y2 - py) < EPS and \
                    min(x1, x2) >= px - d - EPS and max(x1, x2) <= px + d + EPS:
                drop = True
        if not drop:
            keep.append(e)
    return keep


def ring_faces(walls, fp, min_len=400):
    """{(horizontal, line, side)}: the outdoor faces of the exterior walls along the outline (a
    wall counts by its part on the outline: one wall can run on past it, プラン3 1F x=3185)."""
    ring = fp.exterior.buffer(1)
    out = set()
    for w in walls:
        part = LineString([w.pt(w.a), w.pt(w.b)]).intersection(ring)
        for seg in getattr(part, "geoms", [part]):
            if seg.is_empty or seg.length < min_len:
                continue
            m = seg.centroid
            for s in (1, -1):
                if not fp.contains(Point(m.x, m.y + s * 200) if w.h else Point(m.x + s * 200, m.y)):
                    out.add((w.h, round(w.c, 1), s))
    return out


def offset_lines(walls, fp, nodes, cfg, spaces=(), space_walls=None):
    """fp: the interior outline (the building outline less outside spaces). spaces: [(polygon,
    name)] outside spaces inside the building outline; space_walls: {wall: side of the outside
    space (+1/-1)} for walls between an outside space and the outdoors."""
    off = cfg["offsets_mm"]
    lay = cfg["layers"]["wall"]
    space_walls = space_walls or {}
    inner = [w for w in walls if not w.ext and w not in space_walls]
    result = []  # (edge, color, label)
    # room side: column face (52.5) and board face (65) for exterior inside + interior walls
    # Ends are extended by d (square cap): an outside corner closes cleanly instead of notching
    # at the wall center. At a free end the board face (65) wraps the end (reference drawing corrections
    # 2026-10-22); the column face (52.5) stops at the end, where the end column covers it.
    for d, color, label, cap_free in ((off["column_face"], lay["structure_color"], "柱面", False),
                                      (off["board_face_inside"], lay["finish_color"], "石膏ボード面", True)):
        rooms = fp.buffer(-d, join_style="mitre")
        if inner:
            rects = []
            for w in inner:
                caps = []
                for t in (w.a, w.b):
                    free = node_kind(nodes.get(w.pt(t), set())) == "end"
                    caps.append(d if (cap_free or not free) else 0.0)
                rects.append(w.rect(d, *caps))
            rooms = rooms.difference(unary_union(rects))
        edges = simplify_edges(rings_to_edges(rooms))
        if not cap_free:
            edges = drop_end_caps(edges, inner, nodes, d)
        result += [(e, color, label) for e in edges]
    # outside of exterior walls
    ext = off["exterior_side"]
    porch = off["porch_side"]
    outside = [(off["column_face"], porch["column_face"], lay["structure_color"], "柱面(外)"),
               (ext["sheathing"], porch["sheathing"], lay["structure_color"], "面材"),
               (ext["added_insulation"], porch["sheathing"], lay["structure_color"], "付加断熱"),
               (ext["ventilation"], porch["ventilation"], lay["structure_color"], "通気層"),
               (ext["exterior_face"], porch["exterior_face"], lay["finish_color"], "外壁面")]
    pieces = porch_walls(walls, fp)
    # outside-space walls (garage / porch / balcony perimeter inside the building outline)
    space_ws = [w for w in walls if w in space_walls]
    garages = unary_union([p for p, k in spaces if k == "ガレージ"]) if spaces else None
    faces = ring_faces(walls, fp)
    gb = off["exterior_side"]["ventilation"] + cfg["outside_space"]["garage_board_mm"]

    def face_d(h, c, mid, s, d, dp, label):
        # 付加断熱 rule (user 10/24): an outside-space wall in line with an exterior wall of the
        # outline keeps the added insulation on the face that carries on that wall's outdoor face
        # (no step in the finished face); otherwise none (60 thinner). Per face: プラン3 1F, the
        # garage face of the garage/porch wall carries on the 玄関 wall's garage face, the porch
        # face is thin (user's correction 10/27). In a garage the finish is the board (gb).
        full = (h, round(c, 1), s) in faces
        if label == "外壁面" and garages is not None and not garages.is_empty:
            pt = Point(mid, c + s * 200) if h else Point(c + s * 200, mid)
            if garages.contains(pt):  # (no added insulation: 79.5 + 12.5 = 92, プラン3 1F x=0)
                return gb if full else porch["ventilation"] + cfg["outside_space"]["garage_board_mm"]
        return d if full else dp

    done = []  # edges already drawn: a porch face with no insulation coincides with the sheathing
    for d, dp, color, label in outside:
        g = fp.buffer(d, join_style="mitre")
        if label == "外壁面" and garages is not None and not garages.is_empty:
            # inside a garage the last finish is 12.5 gypsum board, not the 15 mm siding
            g = g.difference(garages).union(fp.buffer(gb, join_style="mitre"))
        for h, c, a, b, s_porch in pieces:
            d_out = face_d(h, c, (a + b) / 2, -s_porch, d, dp, label)
            # a wall across the far end: stop on its outer face
            sgn = 1 if b > a else -1
            meet = next((w2 for w2 in walls if w2.h != h and abs(w2.c - b) < 1 and w2.a - 1 <= c <= w2.b + 1), None)
            d_end = face_d(meet.h, meet.c, c, sgn, d, dp, label) if meet is not None else None
            g = g.union(porch_rect(h, c, a, b, s_porch, d_out, dp, cap=label != "柱面(外)", d_end=d_end))
        for w in space_ws:
            mid = (w.a + w.b) / 2
            d_lo = face_d(w.h, w.c, mid, -1, d, dp, label)
            d_hi = face_d(w.h, w.c, mid, 1, d, dp, label)
            d_out = max(d_lo, d_hi)
            lo, hi = w.c - d_lo, w.c + d_hi
            t0, t1 = w.a - d_out, w.b + d_out
            g = g.union(box(t0, lo, t1, hi) if w.h else box(lo, t0, hi, t1))
        # the outer ring, plus the rings round outside spaces closed in by the building (a
        # garage's inside faces)
        keep = Polygon(g.exterior) if g.geom_type == "Polygon" else unary_union([Polygon(p.exterior) for p in g.geoms])
        edges = simplify_edges(rings_to_edges(keep) + (rings_to_edges(g) if spaces else []))
        if label == "柱面(外)":
            edges = [e for e in edges if not any(on_free_end(e, p) for p in pieces)]
        edges = [e for e in edges if not covered(e, done)]
        done += edges
        result += [(e, color, label) for e in edges]
    return result


def outside_spaces(walls, fp, names_path, det, cfg):
    """[(polygon, name)]: closed areas inside the building outline holding a label of an outside
    space (ガレージ・ポーチ・バルコニー)."""
    from opening_detect import Mapper
    kinds = cfg["outside_space"]["names"]
    M = Mapper(det, cfg["input"]["grid_mm"])
    pts = [(Point(M.xmm(n["x"]), M.ymm(n["y"])), n["name"])
           for n in json.load(open(names_path, encoding="utf-8")) if n.get("name") in kinds]
    lines = [LineString([w.pt(w.a), w.pt(w.b)]) for w in walls]
    faces = list(polygonize(unary_union(lines)))
    # a garage open on its shutter side (no wall there) closes on the building's extent read from
    # the dimension lines, which take the garage in (プラン3 1F: a 2730 shutter left the garage out
    # of the outline, so its windows faced the garage and its 窓台 rule did not apply, 10/27)
    ext_faces = []
    dims_path = names_path.replace("_部屋名.json", "_寸法.json")
    if Path(dims_path).exists():
        ex = json.load(open(dims_path, encoding="utf-8")).get("extent_px")
        if ex:
            (xa, xb), (ya, yb) = sorted((M.xmm(ex[0]), M.xmm(ex[2]))), sorted((M.ymm(ex[1]), M.ymm(ex[3])))
            g = cfg["input"]["half_grid_mm"]  # (the ticks read 40 mm off: back on the grid)
            rect = box(*(round(v / g) * g for v in (xa, ya, xb, yb)))
            ext_faces = list(polygonize(unary_union(lines + [rect.exterior])))
    out = []
    for pt, name in pts:
        if fp.contains(pt):
            face = next((f for f in faces if f.contains(pt)), None)
        elif name in cfg["outside_space"]["garage_names"]:
            # (only a face against the building: a garage, not an open yard inside the extent)
            face = next((f for f in ext_faces if f.contains(pt) and f.buffer(1).intersects(fp)), None)
        else:
            continue
        if face is not None and not any(face.equals(f) for f, _n in out):
            out.append((face, name))
    return out


def porch_walls(walls, fp):
    """Walls that run on outside the building outline, e.g. the porch side wall (ポーチ壁):
    [(horizontal, centre, attach t, free end t, porch side +1/-1)]. The porch is the side that
    faces another part of the building."""
    ring = fp.buffer(1)
    out = []
    for w in walls:
        rest = LineString([w.pt(w.a), w.pt(w.b)]).difference(ring)
        for seg in getattr(rest, "geoms", [rest]):
            if seg.is_empty or seg.length < 400:
                continue
            (x1, y1), (x2, y2) = seg.coords[0], seg.coords[-1]
            t1, t2 = (x1, x2) if w.h else (y1, y2)
            p1, p2 = Point(x1, y1), Point(x2, y2)
            if p1.distance(fp) < 5:
                attach, free = t1, t2
            elif p2.distance(fp) < 5:
                attach, free = t2, t1
            else:
                continue
            attach = round(attach / 227.5) * 227.5  # back to the wall-centre crossing
            mid = (attach + free) / 2

            def faces_building(s, t=None, w=w, mid=mid):
                t = mid if t is None else t
                ray = (LineString([(t, w.c + s * 200), (t, w.c + s * 6000)]) if w.h else
                       LineString([(w.c + s * 200, t), (w.c + s * 6000, t)]))
                return ray.intersects(fp)

            side = None
            # the porch side is the side that faces the building: ask at the wall's middle, and when that
            # lies past the building's edge (プラン6 1F: the 玄関 porch wall runs on beyond the top
            # of the building, so neither side's ray reached it) just inside the attached end
            for t_ in (mid, attach + (-100 if free > attach else 100)):
                a_, b_ = faces_building(1, t_), faces_building(-1, t_)
                if a_ != b_:
                    side = 1 if a_ else -1
                    break
            out.append((w.h, w.c, attach, free, side if side is not None else (1 if faces_building(1) else -1)))
    return out


def porch_rect(h, c, a, b, s_porch, d_out, d_porch, cap=True, d_end=None):
    """Layer band of a porch wall: full exterior layers (d_out) on the outer face, the thinner
    porch build-up (d_porch, no added insulation) on the porch face, and the free end wrapped by
    the outer layers (user's correction, 2026-10-22). d_end: an end that meets another wall stops
    on that wall's face instead (プラン3 1F, user's correction 10/27)."""
    lo_c, hi_c = (c - d_porch, c + d_out) if s_porch < 0 else (c - d_out, c + d_porch)
    step = (d_out if d_end is None else d_end) if cap else 0.0
    t0, t1 = (b - step, a) if b < a else (a, b + step)
    return box(t0, lo_c, t1, hi_c) if h else box(lo_c, t0, hi_c, t1)


def on_free_end(e, piece):
    """Is edge e the line across the free end of a porch wall (the end column covers it)?"""
    h, c, a, b, _s = piece
    (x1, y1), (x2, y2) = e
    if h:
        return abs(x1 - b) < EPS and abs(x2 - b) < EPS
    return abs(y1 - b) < EPS and abs(y2 - b) < EPS


# ---------------------------------------------------------------- columns
def upper_positions(upper_walls, line_h, c):
    """Positions along a lower wall line where the upper floor has a wall crossing or ending."""
    if not upper_walls:
        return None
    pos = set()
    for u in upper_walls:
        if u.h != line_h:
            # perpendicular upper wall: its center crosses this line if c lies in its span
            if u.a - EPS <= c <= u.b + EPS:
                pos.add(u.c)
        elif abs(u.c - c) < EPS:
            pos.update((u.a, u.b))
    return pos


def shift_entrance_doors(placements, walls, cfg, runs=()):
    """玄関ドアは、1820の間（壁の長さがちょうど1820）にある時、吊り元側へ200ずらす。吊り元側に玄関収納が
    あれば戸先側へ200ずらす。開き勝手（吊り元の向き）は変えない（user 11/10, プラン5 1F）。
    玄関収納 = 取り除いた家具のうち、玄関まわりで壁に直角に付くもの（FURN の run）。"""
    sh = cfg["placement"].get("entrance_shift_mm")
    if not sh:
        return
    bay = cfg["placement"].get("entrance_bay_mm", 1820)
    for pl in placements:
        if pl["word"] not in ENTRANCE_WORDS or not pl.get("hinge_known"):
            continue
        h, line = pl["horizontal"], pl["line"]
        lo, hi = pl["span"]
        w = next((w for w in walls if w.h == h and abs(w.c - line) < 1 and w.a - 1 <= lo and hi <= w.b + 1), None)
        if w is None or abs((w.b - w.a) - bay) > 5:
            continue
        hinge_dir = 1 if pl["sx"] == -1 else -1  # the hinge end lies toward +along when the block runs toward -along
        hinge_end = w.b if hinge_dir == 1 else w.a
        stor = list(FURN) + [(r["horizontal"], r["c_mm"], r["a_mm"], r["b_mm"]) for r in runs]
        storage = any(fh != h and abs(c - hinge_end) <= 500 and min(fa, fb) - 600 <= line <= max(fa, fb) + 600
                      for fh, c, fa, fb in stor)
        d = -hinge_dir if storage else hinge_dir
        hc = cfg["column"]["size_mm"] / 2
        # 寄せる側（収納なし＝吊り元側、吊り元側に玄関収納あり＝戸先側）の枠の端を、壁端の柱の面から 150 離す
        # （user 11/15。「200ずらす」だと、ドアの幅によっては柱に食い込んだ：プラン1 1F の W1126。
        #  収納ありの時も同じく戸先側の柱の面から 150：以前は元の位置から 200 ずらしていて、柱に付いた。
        #  プラン6 1F、user 11/17）
        gap = cfg["placement"].get("entrance_hinge_gap_mm", sh)  # 150（user 11/15。200から変更）
        target = (w.b - hc - gap) if d > 0 else (w.a + hc + gap)
        move = target - hi if d > 0 else target - lo
        x, y = pl["pos"]
        pl["pos"] = (x + move, y) if h else (x, y + move)
        pl["span"] = (lo + move, hi + move)
        if storage:
            print(f"玄関ドアの戸先側の枠を、柱の面から{gap:g}離す（{bay}の間、吊り元側に玄関収納あり）: {lo:.1f} -> {lo + move:.1f}")
        else:
            print(f"玄関ドアの吊り元側の枠を、柱の面から{gap:g}離す（{bay}の間、吊り元側に玄関収納なし）: {lo:.1f} -> {lo + move:.1f}")


def place_columns(walls, nodes, cfg, upper_walls, fittings=(), fp=None, mullions=()):
    """fittings: [(horizontal, line, lo, hi, part word)] frame spans of placed doors/windows. A column never
    overlaps a fitting; where a fitting leaves a gap over the pitch, columns go to its sides
    (the grid lines just outside the frame) and the rest is filled as usual (user, 2026-10-22)."""
    pitch = cfg["column"]["pitch_mm"]
    hc = cfg["column"]["size_mm"] / 2
    grid = cfg["input"]["grid_mm"]
    cols = {}  # point -> reason
    entrance = [(fh, line, lo, hi) for fh, line, lo, hi, word in fittings if word in ENTRANCE_WORDS]
    no_sides = set()
    for p, arms in nodes.items():
        k = node_kind(arms)
        if k in ("end", "L", "T", "X"):
            # no column on the entrance door, not even at a wall junction: the columns there stand
            # at the 1820 pitch clear of the door, the irregular rest is done by hand (user 10/23)
            if any((p[0] if fh else p[1]) + hc > lo + EPS and (p[0] if fh else p[1]) - hc < hi - EPS
                   and abs((p[1] if fh else p[0]) - line) < 1 for fh, line, lo, hi in entrance):
                continue
            # nor on a fitting's frame (プラン3 1F: the W1454's pocket runs past the stub wall at
            # 5915,8645; the user's correction has no column there, 10/27)
            hit = [i for i, (fh, line, lo, hi, _w) in enumerate(fittings)
                   if (p[0] if fh else p[1]) + hc > lo + EPS and (p[0] if fh else p[1]) - hc < hi - EPS
                   and abs((p[1] if fh else p[0]) - line) < 1]
            if hit:
                print(f"建具に被る柱を置かない: {p} ({k})")
                no_sides.update(hit)
                continue
            # 片引戸の中方立の付近（開口側の半分）にも置かない（user 11/13、プラン5 1F (2730,10920)）
            if any(abs((p[1] if fh else p[0]) - line) < 1 and lo - hc < (p[0] if fh else p[1]) < hi + hc
                   for fh, line, lo, hi in mullions):
                print(f"片引戸の中方立のそばに柱を置かない: {p} ({k})")
                continue
            cols[p] = k
    # 外壁の出隅から910の位置は必ず柱にする (user 11/12). A convex corner = the point just inside
    # the angle between its two walls lies in the footprint. Not where a fitting would be in the way.
    if fp is not None:
        DIRS = {"E": (1, 0), "W": (-1, 0), "N": (0, 1), "S": (0, -1)}
        for p, kind in list(cols.items()):
            arms = nodes.get(p)
            if kind != "L" or not arms or len(arms) != 2:
                continue
            d1, d2 = (DIRS[a] for a in arms)
            if not fp.contains(Point(p[0] + 20 * (d1[0] + d2[0]), p[1] + 20 * (d1[1] + d2[1]))):
                continue  # 入隅
            for d in (d1, d2):
                q = (p[0] + 910 * d[0], p[1] + 910 * d[1])
                h = d[1] == 0
                w = next((w for w in walls if w.ext and w.h == h and w.contains(p) and w.contains(q)), None)
                if w is None:
                    continue
                t = q[0] if h else q[1]
                if any(fh == h and abs(line - w.c) < 1 and t + hc > lo + EPS and t - hc < hi - EPS
                       for fh, line, lo, hi, _w in fittings):
                    continue
                if q not in cols:
                    cols[q] = "出隅910"
    defaults = []  # remainder placed on the default side without upper-floor evidence
    for w in walls:
        spans = [(lo, hi) for fh, line, lo, hi, _word in fittings if fh == w.h and abs(line - w.c) < 1]
        # no side columns for the entrance door, a garage shutter, or a fitting that took a
        # junction column's place (not needed there, user 10/27)
        side_spans = [(lo, hi) for i, (fh, line, lo, hi, word) in enumerate(fittings)
                      if fh == w.h and abs(line - w.c) < 1 and word not in ENTRANCE_WORDS + ("シャッター",)
                      and i not in no_sides]

        # 直交する壁の建具の枠にも柱を重ねない（プラン3 2F：片引戸の脇の柱 (2730,7280) が、
        # 交わる壁の縦すべり窓の枠に乗っていた。自動検査 [D] で発見、11/13）
        # 引戸の戸袋の壁に直交する建具の脇にも柱を置かない（user 11/18：プラン1 1F (3640,7735) の両開きの脇。
        # 前は引戸を除いていた）
        cross = [(line, lo, hi) for fh, line, lo, hi, word in fittings if fh != w.h]
        cross += [(line, lo, hi) for fh, line, lo, hi in mullions if fh != w.h]

        def clear(t, spans=spans, cross=cross, w=w):
            if not all(t + hc <= lo + EPS or t - hc >= hi - EPS for lo, hi in spans):
                return False
            return not any(abs(t - line) < hc and w.c + hc > lo + EPS and w.c - hc < hi - EPS
                           for line, lo, hi in cross)

        # 室内建具の両脇には、グリッド（455）の交点に柱を置く（間柱ではなく柱）。建具の幅が小さくても
        # 910のグリッドからずらさない：650・735・780も910の柱間に置く（user 11/13）
        for i, (fh, line, lo, hi, word) in enumerate(fittings):
            if fh != w.h or abs(line - w.c) >= 1 or word not in INTERIOR_DOORS:
                continue
            for t in (math.floor((lo - hc + EPS) / grid) * grid, math.ceil((hi + hc - EPS) / grid) * grid):
                if w.contains(w.pt(t)) and clear(t):
                    cols.setdefault(w.pt(t), "fitting")
        stops = sorted({(p[0] if w.h else p[1]) for p in cols if w.contains(p)})
        for s, e in zip(stops, stops[1:]):
            if e - s > pitch + EPS:
                for lo, hi in side_spans:
                    if s < lo and hi < e:
                        for t in (math.floor((lo - hc + EPS) / grid) * grid, math.ceil((hi + hc - EPS) / grid) * grid):
                            if s + EPS < t < e - EPS and clear(t):
                                cols.setdefault(w.pt(t), "fitting")
        stops = sorted({(p[0] if w.h else p[1]) for p in cols if w.contains(p)})
        for s, e in zip(stops, stops[1:]):
            L = e - s
            if L <= pitch + EPS:
                continue
            n = int((L + EPS) // pitch)
            r = L - n * pitch
            from_a = [t for t in (s + i * pitch for i in range(1, n + 1)) if t < e - EPS and clear(t)]
            from_b = [t for t in (e - i * pitch for i in range(1, n + 1)) if t > s + EPS and clear(t)]
            choice, marked = from_a, False
            if r > EPS:
                up = upper_positions(upper_walls, w.h, w.c)
                score_a = sum(any(abs(t - u) < EPS for u in up) for t in from_a) if up else 0
                score_b = sum(any(abs(t - u) < EPS for u in up) for t in from_b) if up else 0
                if score_b > score_a:
                    choice = from_b
                elif score_a == score_b:
                    # no upper-floor evidence: the side whose columns stand on the 910 grid
                    # (columns go on the 910 grid; user 10/27, プラン3 1F north wall 10920)
                    on910 = lambda ts: sum(abs(t / (2 * grid) - round(t / (2 * grid))) < 1e-6 for t in ts)  # noqa: E731
                    if len(from_b) == len(from_a) and on910(from_b) > on910(from_a):
                        choice = from_b
                    marked = True
                    # a leftover of 455 (e.g. 2275 = 1820 + 455) leaves 455 on one side and 1820 on
                    # the other: unbalanced. The last bay (pitch + 455) is split 910 / 1365 instead
                    # (user 11/12). 910 from the end that puts the column on the 910 grid.
                    if abs(r - grid) < EPS:
                        base_a = [s + i * pitch for i in range(1, n)]
                        cand_a = base_a + [e - (pitch + r) + 910]  # 910 from the last full column
                        cand_b = base_a + [e - 910]                # 1365 from it
                        cand = [t for t in (cand_a if on910(cand_a) >= on910(cand_b) else cand_b)
                                if s + EPS < t < e - EPS and clear(t)]
                        if len(cand) == len(choice):
                            choice = cand
            for t in choice:
                cols.setdefault(w.pt(t), "pitch")
            if marked:
                defaults.append(w.pt((s + e) / 2))
    return cols, defaults
