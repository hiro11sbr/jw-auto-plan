"""Stage 2: wall offsets + columns -> .jww and check PNG.

usage: make_plan.py <config.json> <floor_walls.json> <floor_image.png> <out_prefix> [upper_walls.json]
"""
import json, os
import math
import sys
from collections import defaultdict

from pathlib import Path


sys.path[0:0] = [str(p) for p in Path(__file__).resolve().parent.parent.glob("[345]_*")]  # -I drops the script dir
from place_fittings import WINDOWS as pf_WINDOWS  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402
from shapely.ops import polygonize, unary_union  # noqa: E402
from plan_base import EXPORT, BOXES, CLOSE_GRIDS, CLOSE_RATIO, ENTRANCE_WORDS, ENT_RUNS, EPS, FURN, INTERIOR_DOORS, SPUR_MAX, Wall, block_lines_mm, cfg_spur_max_mm, covered, merge_collinear, node_kind, rings_to_edges, simplify_edges  # noqa: E402,F401
from plan_walls import bare_lines, classify_boundary, close_exterior, drop_furniture_lines, fill_wall_gaps, footprint_of, load_walls, nodes_of, sagari_lines, sagari_walls, stair_foot_openings  # noqa: E402,F401
from plan_furniture import _kind, dot_under_boxes, entrance_storage_symbols, find_entrance_runs, furniture_runs, furniture_symbols  # noqa: E402,F401
from plan_offsets import drop_end_caps, furring_offsets, offset_lines, on_free_end, outside_spaces, place_columns, porch_rect, porch_walls, ring_faces, shift_entrance_doors, stud_lines, upper_positions  # noqa: E402,F401
from plan_fixtures import _generic_kitchen, _generic_ub, _generic_vanity, kitchen_layout, ub_layout, vanity_layout  # noqa: E402,F401
from plan_openings import cut_openings, entrance_casing, frame_crossings, garage_door_window, jamb_closures, join_kos, kamachi_lines, koshikabe_lines, open_kamachi, opening_centre_lines, slanted_kamachi, walk_in_window, window_extras  # noqa: E402,F401
from plan_output import draw_check, draw_fittings, generic_toilet, write_jww  # noqa: E402,F401

sys.stdout.reconfigure(encoding="utf-8")


def main():
    cfg_path, walls_path, img_path, prefix = sys.argv[1:5]
    upper_path = sys.argv[5] if len(sys.argv) > 5 else None
    import spec as _spec
    try:  # 汎用の部品の線が新しくなっていたら、仕様ごとの汎用の部品集を先に作り直す
        import custom_spec as _cs
        for _n in _cs.refresh_generic_libs():
            print(f"汎用の部品集を作り直した: {_n}")
    except Exception as _e:  # （作り直せなくても、今の部品集で作図は続ける）
        print(f"汎用の部品集を作り直せなかった: {_e}")
    cfg = _spec.load_cfg(cfg_path)
    grid = cfg["input"]["half_grid_mm"]  # walls may sit on 227.5 lines (closets)
    walls, det = load_walls(walls_path, grid)
    # 編集画面で直したデータ（plan-interchange → plan_to_reading.py）から描く時は、画像を見る判定をしない。
    # 壁・建具・家具は人が決めたものなので、灰色の帯などで外したり足したりしない（11/23）
    from_plan = det.get("source") == "plan-interchange"
    bare = [] if from_plan else bare_lines(det, img_path, walls_path.replace("_walls.json", "_openings.json"), cfg)
    if bare:
        walls, det = load_walls(walls_path, grid, bare)
    furniture_ops = drop_furniture_lines(walls, walls_path.replace("_walls.json", "_openings.json"), cfg)
    sagari = sagari_walls(walls, walls_path.replace("_walls.json", "_下がり壁.json"), cfg)
    furniture_ops |= stair_foot_openings(walls, walls_path, cfg)
    extra_kos = [] if from_plan else furniture_runs(walls, det, img_path, walls_path.replace("_walls.json", ""), cfg)
    fill_wall_gaps(walls, walls_path.replace("_walls.json", "_openings.json"), cfg)
    if not from_plan:
        from plan_fixtures import ub_close_walls
        if ub_close_walls(walls, walls_path.replace("_walls.json", "_UB.json"), cfg):
            walls = merge_collinear(walls)
    SPUR_MAX[0] = cfg.get("exterior_close", {}).get("spur_max_mm", 0.0)
    walls.extend(close_exterior(walls, cfg))  # (the outline must close: the closing wall is part of it)
    fp = footprint_of(walls)
    # outside spaces inside the building outline (garage, porch, balcony; user 10/24): the
    # interior outline leaves them out, their walls get the outside-space build-up.
    # (found before the stray lines are dropped: a garage open on its shutter side lies outside
    # fp, and its own walls are what close it, プラン3 1F 10/27)
    building = fp
    names_path = walls_path.replace("_walls.json", "_部屋名.json")
    spaces = outside_spaces(walls, fp, names_path, det, cfg) if Path(names_path).exists() else []
    shutters = []
    for poly, kind in spaces:
        # the garage's shutter side (no wall line, closed on the dimension extent): the wall runs
        # on across it (user 10/27, overriding the open gap of 10/24)
        if kind not in cfg["outside_space"]["garage_names"]:
            continue
        drawn = unary_union([LineString([w.pt(w.a), w.pt(w.b)]) for w in walls]).buffer(1)
        cs = list(poly.exterior.coords)
        for p, q in zip(cs, cs[1:]):
            rest = LineString([p, q]).difference(drawn)
            for seg in getattr(rest, "geoms", [rest]):
                if seg.is_empty or seg.length < cfg["input"]["grid_mm"]:
                    continue
                (x1, y1), (x2, y2) = seg.coords[0], seg.coords[-1]
                if abs(x1 - x2) > EPS and abs(y1 - y2) > EPS:
                    continue
                snap_ = lambda v: round(v / grid) * grid  # noqa: E731
                sw = Wall((snap_(x1), snap_(y1)), (snap_(x2), snap_(y2)), False)
                walls.append(sw)
                # (an opening: no column on it, user's correction 10/26)
                hc = cfg["column"]["size_mm"] / 2
                shutters.append((sw.h, sw.c, sw.a + hc + 1, sw.b - hc - 1, "シャッター"))
                print(f"シャッターの所も壁を連続: {kind} ({snap_(x1)}, {snap_(y1)})〜({snap_(x2)}, {snap_(y2)})")
    if spaces:
        walls = merge_collinear(walls)
        # (a garage closed on the dimension extent lies outside fp: the building takes it in)
        building = unary_union([fp] + [p for p, _k in spaces])
        if building.geom_type == "MultiPolygon":
            building = max(building.geoms, key=lambda g: g.area)
        building = Polygon(building.exterior)
    # stray lines outside the building (eaves, terrace edges) are not walls
    # (a wall that only runs on past the outline, like a porch side wall, is kept whole)
    inside = building.buffer(1)
    walls = [w for w in walls
             if LineString([w.pt(w.a), w.pt(w.b)]).intersection(inside).length >= 0.5 * (w.b - w.a)]
    # 画像の判定（灰色の帯・家具の線・外部空間など）で整えたあとの壁を残す（1/100 の plan-interchange 用。11/23）
    for w_ in walls:
        EXPORT.append({"kind": "wall_final", "horizontal": bool(w_.h), "c": w_.c, "a": w_.a, "b": w_.b, "ext": bool(w_.ext)})
    if spaces:
        rest = fp.difference(unary_union([p for p, _k in spaces]))
        if rest.geom_type == "MultiPolygon":
            rest = max(rest.geoms, key=lambda g: g.area)
        if rest.geom_type == "Polygon" and not rest.is_empty:
            fp = Polygon(rest.exterior)
        print("外部空間:", [(k, round(p.area / 1e6, 1)) for p, k in spaces])
    classify_boundary(walls, fp)
    space_walls = {}
    for w in walls:
        if w.ext:
            continue
        mid = (w.a + w.b) / 2
        sides = {}
        for s in (1, -1):
            pt = Point(mid, w.c + s * 200) if w.h else Point(w.c + s * 200, mid)
            sides[s] = "in" if fp.contains(pt) else ("space" if any(p.contains(pt) for p, _k in spaces) else "out")
        if "in" not in sides.values() and "space" in sides.values():
            space_walls[w] = 1 if sides[1] == "space" else -1
    nodes = nodes_of(walls)
    offsets = offset_lines(walls, fp, nodes, cfg, spaces, space_walls)
    upper = load_walls(upper_path, grid)[0] if upper_path else None
    minx, miny, maxx, maxy = building.bounds
    center = ((minx + maxx) / 2, (miny + maxy) / 2)

    # fittings from the parts library, placed at the detected openings (before the columns:
    # a column never overlaps a fitting)
    placements, skipped, lib, extras = [], [], {}, []
    ubs, ub_cuts = [], []
    ops_path = walls_path.replace("_walls.json", "_openings.json")
    root = Path(__file__).resolve().parent.parent.parent
    libs_ = cfg["placement"]["library"]
    lib_paths = sorted({p for g in ([libs_] if isinstance(libs_, str) else libs_)
                        for p in root.glob(g.replace("\\", "/"))})  # 文字列でも、リストでもよい
    if Path(ops_path).exists() and lib_paths:
        import place_fittings as pf
        from opening_detect import Mapper
        lib = pf.load_library([str(p) for p in lib_paths])
        # a 引違い戸's frame must not be thinner than the wall (board face to board face, 130):
        # the frame faces move out to the board faces (user 11/12, プラン4 1F 洋室の入口 W1644, 115 deep)
        bf = cfg["placement"].get("door_frame_half_mm", 77.5)  # 建具枠は155（壁130＋12.5×2、user 11/12）
        S_ = cfg["layers"]["scale"]
        for key, v in lib.items():
            if v[3] != "引違い戸":
                continue
            ents = [e for e in v[1] if e["type"] == "LINE"]
            ys = [y * S_ for e in ents for y in (e["start_y"], e["end_y"])]
            half = max(abs(y) for y in ys)
            if half < bf - 0.5:
                d_ = (bf - half) / S_
                for e in ents:
                    for k in ("start_y", "end_y"):
                        if abs(abs(e[k] * S_) - half) < 0.5:
                            e[k] += d_ if e[k] > 0 else -d_
        ops = json.load(open(ops_path, encoding="utf-8"))
        for o in (ops["openings"] if isinstance(ops, dict) else ops):
            if o.get("no") in furniture_ops:
                o["rejected"] = "家具の線"
                EXPORT.append({"kind": "op_rejected", "no": o["no"]})  # 1/100 の plan-interchange では建具にしない
        def outside(h, line, mid):
            probe = Point(mid, line + 300) if h else Point(line + 300, mid)
            return -1 if building.contains(probe) else 1

        rooms = list(polygonize(unary_union([LineString([w.pt(w.a), w.pt(w.b)]) for w in walls])))

        def larger_side(h, line, mid):
            def area(pt):
                return next((r.area for r in rooms if r.contains(pt)), float("inf"))
            plus = Point(mid, line + 300) if h else Point(line + 300, mid)
            minus = Point(mid, line - 300) if h else Point(line - 300, mid)
            return 1 if area(plus) >= area(minus) else -1

        wall_segs = [(w.pt(w.a), w.pt(w.b)) for w in walls]

        def perp_at(h, line, pos, dirn, tol=150):
            """Is there a wall meeting the wall line near where a W1644's 中方立 would stand (845 from
            the wall at `pos`, the end away from the pocket, toward the pocket)? The frame on the side
            without the pocket is over 780, so such a wall leaves no room for the W1644 (user 10/28-29:
            a wall there -> W1454, none -> W1644)."""
            m = pos + dirn * 845
            for (x1, y1), (x2, y2) in wall_segs:
                if h and abs(x1 - x2) < 1 and abs(x1 - m) <= tol and min(y1, y2) - 1 <= line <= max(y1, y2) + 1:
                    return True
                if not h and abs(y1 - y2) < 1 and abs(y1 - m) <= tol and min(x1, x2) - 1 <= line <= max(x1, x2) + 1:
                    return True
            return False

        placements, skipped = pf.plan(ops, lib, cfg, Mapper(det, cfg["input"]["grid_mm"]), outside, larger_side, perp_at)
        if from_plan:  # 編集画面のデータから：読み取りで見つけた収納の線（plan_to_jww.py が <階>_収納の線.json に書く）を渡す
            _sl = walls_path.replace("_walls.json", "_収納の線.json")
            ent_runs_ = json.load(open(_sl, encoding="utf-8")) if Path(_sl).exists() else []
        else:
            ent_runs_ = find_entrance_runs(det, img_path, walls_path.replace("_walls.json", ""), cfg)
            # 玄関ドアの位置決めに使う収納の線（家具の線から外した所と、玄関収納）を残す（1/100 の plan-interchange 用）
            for h_, c_, a_, b_ in FURN:
                EXPORT.append({"kind": "stor", "horizontal": bool(h_), "c_mm": c_, "a_mm": a_, "b_mm": b_})
            for r_ in ent_runs_:
                EXPORT.append({"kind": "stor", "horizontal": bool(r_["horizontal"]), "c_mm": r_["c_mm"], "a_mm": r_["a_mm"], "b_mm": r_["b_mm"]})
        shift_entrance_doors(placements, walls, cfg, ent_runs_)
        # バルコニーの手すり壁の開口は窓ではない（窓の室内側がバルコニーなら置かない。開口は人が描く。
        # プラン2 2F x=-120 と y=0 の3つ、user 11/15）
        balc = [poly for poly, k in spaces if "バルコニー" in k]
        if balc:
            kept_ = []
            for pl in placements:
                if pl["word"] in pf_WINDOWS:
                    mid_ = (pl["span"][0] + pl["span"][1]) / 2
                    L_, s_ = pl["line"], pl["outward"]
                    probe_ = Point(mid_, L_ - s_ * 300) if pl["horizontal"] else Point(L_ - s_ * 300, mid_)
                    if any(b.contains(probe_) for b in balc):
                        print(f"バルコニーの手すり壁の開口なので窓を置かない: {pl['block']} 線{L_:g}")
                        continue
                kept_.append(pl)
            placements = kept_
        for pl in placements:
            if pl["word"] in ENTRANCE_WORDS:
                print(f"玄関ドア: {'横' if pl['horizontal'] else '縦'} 線{pl['line']:g} 枠{pl['span'][0]:.1f}〜{pl['span'][1]:.1f} 幅{pl['width']:g} 吊り元{'小' if pl['sx'] == 1 else '大'}側")
        # a window in an outside-space wall with no added insulation (a garage's outer wall not in
        # line with the house's exterior walls): its reference is the sheathing's outer face, 60
        # in from where the added insulation's would be (プラン3 1F ガレージ FIX, user 10/27)
        on_ring = ring_faces(walls, fp)
        ext_side = cfg["offsets_mm"]["exterior_side"]
        thin = ext_side["added_insulation"] - ext_side["sheathing"]
        for pl in placements:
            if pl["word"] not in pf.OUTWARD or (pl["horizontal"], round(pl["line"], 1), pl["outward"]) in on_ring:
                continue
            mid = (pl["span"][0] + pl["span"][1]) / 2
            if not any(w.h == pl["horizontal"] and abs(w.c - pl["line"]) < 1 and w.a - 1 <= mid <= w.b + 1
                       for w in space_walls):
                continue
            x, y = pl["pos"]
            pl["pos"] = (x, y - pl["outward"] * thin) if pl["horizontal"] else (x - pl["outward"] * thin, y)
            pl["inner_mm"] -= thin
            print(f"付加断熱なしの壁の窓（基準を{thin}内へ）: {pl['block']}")
        # a window end close to an outside corner of the exterior walls (入隅): the frame end
        # (the window's reference mark) keeps 50 off the other wall's exterior face (user's note on
        # プラン3 1F, 10/26: W1540 moved 8330 -> 8394.5 = face 8344.5 + 50)
        gap = cfg["placement"]["window_corner_gap_mm"]

        def shift(q, mv):
            x, y = q["pos"]
            q["pos"] = (x + mv, y) if q["horizontal"] else (x, y + mv)
            q["span"] = (q["span"][0] + mv, q["span"][1] + mv)

        def trim_margins(q):
            """枠の端（span）から部品の一番外の線までの出（lo側, hi側）"""
            if not (lib and q["block"] in lib):
                return 0.0, 0.0
            ents_ = [e for e in lib[q["block"]][1] if e["type"] == "LINE"]
            ts_ = [t for (a_, b_) in block_lines_mm(ents_, q, cfg["layers"]["scale"])
                   for t in ((a_[0], b_[0]) if q["horizontal"] else (a_[1], b_[1]))]
            if not ts_:
                return 0.0, 0.0
            return max(0.0, q["span"][0] - min(ts_)), max(0.0, max(ts_) - q["span"][1])
        # 並んだ窓（連窓：枠どうしが100未満）はひとまとめにして動かす（プラン5 2F の W300×2 が重なった）
        groups = []
        for pl in sorted((p for p in placements if p["word"] in pf_WINDOWS),
                         key=lambda p: (p["horizontal"], round(p["line"], 1), p["span"][0])):
            g = groups[-1] if groups else None
            if g and g[0]["horizontal"] == pl["horizontal"] and abs(g[0]["line"] - pl["line"]) < 1 \
                    and pl["span"][0] - max(q["span"][1] for q in g) < 100:
                g.append(pl)
            else:
                groups.append([pl])
        # 連窓の窓と窓の間（枠と枠）は105（柱1本分）。全体の中心は動かさない（user 11/14）
        mull = cfg["column"]["size_mm"]
        for grp in groups:
            if len(grp) < 2:
                continue
            c0 = (grp[0]["span"][0] + grp[-1]["span"][1]) / 2
            total = sum(q["span"][1] - q["span"][0] for q in grp) + mull * (len(grp) - 1)
            t = c0 - total / 2
            for q in grp:
                mv = t - q["span"][0]
                if abs(mv) > 0.05:
                    shift(q, mv)
                    print(f"連窓の窓と窓の間を{mull:g}に（{mv:+.1f}）: {q['block']}")
                t = q["span"][1] + mull
        for grp in groups:
            pl = grp[0]
            h, L, s = pl["horizontal"], pl["line"], pl["outward"]
            lo, hi = grp[0]["span"][0], grp[-1]["span"][1]
            move = 0.0
            # the gap is kept from the part's outermost line (the frame's trim stands 25 past the
            # span), to the outermost line of the other exterior wall (user 11/12, プラン4 1F)
            m_lo, m_hi = trim_margins(grp[0])[0], trim_margins(grp[-1])[1]
            # (inside a garage the last finish is the 12.5 board, 152 from the centre, not the siding)
            mid = (lo + hi) / 2
            probe = Point(mid, L + s * 300) if h else Point(L + s * 300, mid)
            face_d = ext_side["exterior_face"]
            if any(k in cfg["outside_space"]["garage_names"] and p.contains(probe) for p, k in spaces):
                face_d = ext_side["ventilation"] + cfg["outside_space"]["garage_board_mm"]
            for w in walls:
                if not w.ext or w.h == h or not (w.a - 1 <= L + s * 200 <= w.b + 1):
                    continue  # (a perpendicular exterior wall running on outside the window's wall)
                if lo - 400 < w.c <= lo and lo < w.c + face_d + gap + m_lo:
                    move = max(move, w.c + face_d + gap + m_lo - lo)
                if hi <= w.c < hi + 400 and hi > w.c - face_d - gap - m_hi:
                    move = min(move, w.c - face_d - gap - m_hi - hi)
            if move:
                for q in grp:
                    shift(q, move)
                    print(f"入隅に近い窓を外壁面から{gap}離す（{move:+.1f}）: {q['block']}")
        # 入隅の外壁と取り合う窓で、反対の端に間仕切りが直交している（柱が要る）とき：入隅からは
        # なるべく離すが、優先は「入隅と反対の柱に寄せる」。枠の端＝柱の面から12.5（柱芯から65）
        # （user 11/13、プラン3 2F の縦すべり窓W640：間仕切りの柱 (2730,7280) に枠が食い込んでいた）
        # この納めができるのは窓幅640まで（特注を除く。user 11/14）
        hc_ = cfg["column"]["size_mm"] / 2
        edge_ = hc_ + 12.5
        for grp in groups:
            pl = grp[0]
            h, L, s = pl["horizontal"], pl["line"], pl["outward"]
            lo, hi = grp[0]["span"][0], grp[-1]["span"][1]
            if hi - lo > 640 + 1:
                continue
            # （窓の外がバルコニーなど外部の区画なら、その区画に面した壁も入隅の外壁として扱う。バルコニーに
            # 出る窓は、外壁側でなく反対の柱に付ける。プラン2 2F の縦すべり窓W640、user 12/9）
            mid_ = (lo + hi) / 2
            to_space = any(p.contains(Point(mid_, L + s * 300) if h else Point(L + s * 300, mid_)) for p, _k in spaces)
            corner_w = [w for w in walls if (w.ext or to_space) and w.h != h
                        and w.a - 1 <= L + s * 200 <= w.b + 1]
            corner_lo = any(lo - 600 < w.c <= lo for w in corner_w)
            corner_hi = any(hi <= w.c < hi + 600 for w in corner_w)
            if corner_lo == corner_hi:
                continue
            # 入隅と反対の端のそばで、室内側から直交してくる間仕切り（外壁には付く）
            inner = [w.c for w in walls if not w.ext and w.h != h and w.a - 1 <= L <= w.b + 1
                     and w.a - 1 <= L - s * 200 <= w.b + 1
                     and ((hi - 455 < w.c < hi + 455) if corner_lo else (lo - 455 < w.c < lo + 455))]
            if not inner:
                continue
            t = min(inner, key=lambda c: abs(c - (hi if corner_lo else lo)))
            move = (t - edge_ - hi) if corner_lo else (t + edge_ - lo)
            if abs(move) < 0.5:
                continue
            for q in grp:
                x, y = q["pos"]
                q["pos"] = (x + move, y) if h else (x, y + move)
                q["span"] = (q["span"][0] + move, q["span"][1] + move)
                print(f"入隅の窓を反対の間仕切りの柱に寄せる（柱面から12.5、{move:+.1f}）: {q['block']}")
        # 室内の開き戸は910グリッドの柱間の内側に置く：枠が、間仕切りの取り合う910の線（柱の位置）に
        # かかっていたら、柱面から12.5の所まで柱間の内側へずらす（user 11/13、プラン5 1F 片開きW650）
        g910 = 2 * cfg["input"]["grid_mm"]
        for pl in placements:
            if pl["word"] not in ("片開き", "両開き", "折戸"):
                continue
            h, L = pl["horizontal"], pl["line"]
            lo, hi = pl["span"]
            if hi - lo + 2 * edge_ > g910 + 4:
                continue
            k = math.floor(((lo + hi) / 2) / g910)
            g0, g1 = k * g910, (k + 1) * g910

            def meets(g):
                return any(w.h != h and abs(w.c - g) < 1 and w.a - 1 <= L <= w.b + 1 for w in walls)
            move = 0.0
            if lo < g0 + edge_ - 0.5 and meets(g0):
                move = g0 + edge_ - lo
            elif hi > g1 - edge_ + 0.5 and meets(g1):
                move = g1 - edge_ - hi
            if move:
                x, y = pl["pos"]
                pl["pos"] = (x + move, y) if h else (x, y + move)
                pl["span"] = (lo + move, hi + move)
                print(f"開き戸を910の柱間の内側へ（{move:+.1f}）: {pl['block']}")
        if os.environ.get("WIN_DEBUG"):
            for pl in placements:
                if pl["word"] not in pf_WINDOWS or pl["block"] not in lib:
                    continue
                h_ = pl["horizontal"]
                ents_ = [e for e in lib[pl["block"]][1] if e["type"] == "LINE"]
                ts = [t for (a_, b_) in block_lines_mm(ents_, pl, cfg["layers"]["scale"]) for t in ((a_[0], b_[0]) if h_ else (a_[1], b_[1]))]
                print("WINDBG", pl["block"], "span", [round(v, 1) for v in pl["span"]], "extent", round(min(ts), 1), round(max(ts), 1), "line", pl["line"])
        offsets = cut_openings(offsets, placements, cfg, lib=lib)
        # UB のドアの所は壁を切る（UB の部品のドアの枠の幅、user 11/16）
        ubs, ub_cuts = ub_layout(walls_path.replace("_walls.json", "_UB.json"), cfg)
        if ub_cuts:
            offsets = cut_openings(offsets, ub_cuts, cfg)
        offsets, casing = entrance_casing(offsets, placements, cfg, lib=lib)
        # 線の種類（line_styles）：窓の戻り線・窓台・玄関ドアの額縁（壁を閉じる線と額縁の紫線）は壁線の仲間
        extras = window_extras(placements, cfg, spaces, lib=lib) + casing
        names_path = walls_path.replace("_walls.json", "_部屋名.json")
        if Path(names_path).exists():
            names = json.load(open(names_path, encoding="utf-8"))
            M = Mapper(det, cfg["input"]["grid_mm"])
            open_k = [] if from_plan else open_kamachi(img_path, walls, names, M, cfg)
            for o_ in open_k:  # 壁のない所の框（1/100 の plan-interchange 用に残す）
                EXPORT.append({"kind": "kamachi_open", "horizontal": o_["horizontal"], "exact": o_["exact"],
                               "c": o_["p1_mm"][1] if o_["horizontal"] else o_["p1_mm"][0]})
            extras += _kind(kamachi_lines(list(ops) + open_k, names, M, cfg, walls), "visible")
            if not from_plan:
                sk_ = slanted_kamachi(img_path, walls, names, M, cfg)
                for ln_ in sk_:  # 斜めの框の線
                    EXPORT.append({"kind": "kamachi_line", "line": [[round(v, 1) for v in ln_[0][0]], [round(v, 1) for v in ln_[0][1]]]})
                extras += _kind(sk_, "visible")
            else:  # 編集画面のデータから：斜めの框は <階>_斜め框.json（plan_to_jww.py）の線をそのまま
                _sp = walls_path.replace("_walls.json", "_斜め框.json")
                if Path(_sp).exists():
                    _pc = cfg["placement"]; _sk = _pc.get("slanted_kamachi", {})
                    extras += _kind([((tuple(e_["line"][0]), tuple(e_["line"][1])), _pc["kamachi_layer"], _sk.get("color", _pc["kamachi_color"]),
                                      _sk.get("centre_style", 5) if e_["role"] == "centre" else _pc["kamachi_style"])
                                     for e_ in json.load(open(_sp, encoding="utf-8"))], "visible")
    kos_path = walls_path.replace("_walls.json", "_腰壁.json")
    kos = []
    open_k = locals().get("open_k", [])  # 壁のない所の框（上で探した時だけ）
    if Path(kos_path).exists() or extra_kos:
        voids = []
        npath = walls_path.replace("_walls.json", "_部屋名.json")
        # (1階の「上部吹抜」は上の階のこと。2階以上は自分の階の吹抜。3階建てでは2階にも上の階がある：11/15)
        if not Path(walls_path).name.startswith("1F") and Path(npath).exists():
            from opening_detect import Mapper
            Mv = Mapper(det, cfg["input"]["grid_mm"])
            voids = [(Mv.xmm(n["x"]), Mv.ymm(n["y"])) for n in json.load(open(npath, encoding="utf-8"))
                     if n.get("name") == "吹抜"]
        kos_raw = json.load(open(kos_path, encoding="utf-8")) if Path(kos_path).exists() else []
        # 框と同じ線の上の腰壁は、框の2本線（A's は框も腰壁も 150 幅の2本線。user 12/9）
        on_k = lambda k: any(o_["horizontal"] == k["horizontal"] and abs((o_["p1_mm"][1] if o_["horizontal"] else o_["p1_mm"][0]) - k["line_mm"]) < 1
                             and min(k["b_mm"], o_["exact"][1]) - max(k["a_mm"], o_["exact"][0]) > 0 for o_ in open_k)
        kos_raw = [k for k in kos_raw if not on_k(k)]
        k_lines, kos = koshikabe_lines(join_kos(kos_raw, extra_kos), walls, fp, cfg, voids)
        extras += k_lines
    if sagari:
        extras += sagari_lines(sagari, walls, cfg)  # 下がり壁は壁線（wall）の仲間として扱う
    # 通り芯 added by hand-made data: 上がり框 (a stair's last step) has a beam, so a 芯 line is drawn
    # across the stair, which also divides it (user 11/12, プラン3 2F; file <階>_通り芯.json,
    # [{"horizontal": false, "line_mm": 6370, "a_mm": 6370, "b_mm": 7280}])
    tr_path = walls_path.replace("_walls.json", "_通り芯.json")
    if Path(tr_path).exists():
        cl = cfg["layers"]["center"]
        for t in json.load(open(tr_path, encoding="utf-8")):
            c, a, b = t["line_mm"], t["a_mm"], t["b_mm"]
            extras.append((((a, c), (b, c)) if t["horizontal"] else ((c, a), (c, b)),
                           cl["layer"], cl["color"], cl["style"], "center"))
            print(f"通り芯（{t.get('label', '上がり框')}）: {'横' if t['horizontal'] else '縦'} {c} {a}〜{b}")
    fits =[(pl["horizontal"], pl["line"], *pl["span"], pl["word"]) for pl in placements] + shutters
    fits += [(c["horizontal"], c["line"], *c["span"], c["word"]) for c in ub_cuts]
    # 片引戸の開口側の半分（中方立まで＋150）：直交する壁の柱はここに置かない（中方立の付近に柱は置けない。
    # 戸袋側の半分には置ける：プラン1 1F の正解図 (3640,7735)。user 11/13）
    mullions = []
    for pl in placements:
        if pl["word"] != "片引戸" or not lib or pl["block"] not in lib:
            continue
        off_, W_ = lib[pl["block"]][5], lib[pl["block"]][4]
        base = pl["pos"][0] if pl["horizontal"] else pl["pos"][1]
        e1, e2 = base + pl["sx"] * off_, base + pl["sx"] * (off_ + W_ / 2 + 150)
        mullions.append((pl["horizontal"], pl["line"], min(e1, e2), max(e1, e2)))
    cols, defaults = place_columns(walls, nodes, cfg, upper, fits, fp, mullions)
    extras += _kind(stud_lines(walls, cols, fits, cfg, placements), "stud")
    if placements:
        offsets = jamb_closures(offsets, placements, cols, walls, cfg)
        offsets = furring_offsets(offsets, placements, cols, cfg)
    if not from_plan:
        extras += furniture_symbols(det, img_path, walls_path.replace("_walls.json", ""), cfg, walls)
        extras += entrance_storage_symbols(det, img_path, walls_path.replace("_walls.json", ""), cfg, walls)
    else:  # 編集画面のデータから：人が決めた家具・造り付けをそのまま描く（plan_to_jww.py が書く <階>_家具.json）
        from plan_furniture import furniture_from_plan
        extras += furniture_from_plan(walls_path.replace("_walls.json", "_家具.json"), cfg)
        from plan_stairs import stairs_from_plan  # 階段：1/100 の編集画面と同じ描き方（plan_to_jww.py が書く <階>_階段.json。11/25）
        extras += stairs_from_plan(walls_path.replace("_walls.json", "_階段.json"), cfg)
    # 玄関収納の縁（二重の線）を腰壁と見誤った線は描かない：読み取った腰壁の芯が収納の四角の辺の上
    # （30 以内）にあり、長さの半分以上が重なるなら、その腰壁の線（笠木・芯）を外す（プラン3 1F 玄関収納の
    # 右の縁 x=3640、user 12/9）。本物の腰壁に収納の背中が付く時は、芯は収納の外 65（user 12/9）なので残す
    _kl = {id(x) for x in locals().get("k_lines", [])}
    _false = []
    for k_ in (locals().get("kos_raw") or []):
        for bx in BOXES:
            h_ = k_["horizontal"]
            e0, e1, s0, s1 = (bx[1], bx[3], bx[0], bx[2]) if h_ else (bx[0], bx[2], bx[1], bx[3])
            a_, b_ = k_["a_mm"], k_["b_mm"]
            if min(abs(k_["line_mm"] - e0), abs(k_["line_mm"] - e1)) <= 30 and min(b_, s1) - max(a_, s0) >= 0.5 * (b_ - a_):
                _false.append((h_, k_["line_mm"], min(a_, s0) - 100, max(b_, s1) + 100))
    if _kl and _false:
        def _on_box_edge(x):
            (p, q) = x[0]
            h_ = abs(p[1] - q[1]) < 0.5
            if not h_ and abs(p[0] - q[0]) >= 0.5:
                return False
            c_, a_, b_ = (p[1], min(p[0], q[0]), max(p[0], q[0])) if h_ else (p[0], min(p[1], q[1]), max(p[1], q[1]))
            # 笠木・芯（平行）と、両端を閉じる短い線（直交、笠木の幅の中）
            return any((fh == h_ and abs(c_ - fl) <= 100 and fa <= a_ and b_ <= fb)
                       or (fh != h_ and fl - 100 <= a_ and b_ <= fl + 100 and fa <= c_ <= fb) for fh, fl, fa, fb in _false)
        _drop = [x for x in extras if id(x) in _kl and _on_box_edge(x)]
        if _drop:
            print(f"玄関収納の縁に重なる腰壁の線を外す: {len(_drop)} 本")
            extras = [x for x in extras if not any(x is d_ for d_ in _drop)]
    if from_plan:  # 框が玄関収納を透けて見える点線（dot_under_boxes）は、人が決めた収納の四角で
        for _e in extras:
            pass
        BOXES.extend(tuple(it["rect"]) for it in (json.load(open(walls_path.replace("_walls.json", "_家具.json"), encoding="utf-8"))
                                                  if Path(walls_path.replace("_walls.json", "_家具.json")).exists() else [])
                     if it["kind"].startswith("genkan"))
    extras = dot_under_boxes(extras, cfg)
    toilet_path = walls_path.replace("_walls.json", "_便器.json")
    toilets = json.load(open(toilet_path, encoding="utf-8")) if Path(toilet_path).exists() else []
    # キッチン：読み取った位置・向きに部品を置く（家具・設備のレイヤー。UB と同じ描き方、user 11/16）
    kitchens = kitchen_layout(walls_path.replace("_walls.json", "_キッチン.json"), cfg, walls)
    vanities = vanity_layout(walls_path.replace("_walls.json", "_洗面.json"), cfg)
    write_jww(prefix + ".jww", walls, offsets, cols, cfg, center, placements, lib, extras, toilets, list(ubs) + kitchens + vanities)
    # model mm = paper mm * scale + center; score_walls.py needs this to read corrected drawings back
    json.dump({"center_mm": center, "scale": cfg["layers"]["scale"],
               "placements": [{**{k: pl[k] for k in ("block", "word", "kind", "pos", "rot", "sx", "sy", "width", "horizontal", "line")}, "label": pl.get("label")}
                              for pl in placements],  # 建具の置き方（部品の差し替え用）
               "ub": [{k: u[k] for k in ("block", "kind", "pos", "rot", "sx", "sy")} for u in ubs],
               "ub_openings": [{k: c[k] for k in ("horizontal", "line", "span")} for c in ub_cuts],
               "kitchen": [{k: u[k] for k in ("block", "pos", "rot", "sx", "sy")} for u in kitchens],
               "vanity": [{k: u[k] for k in ("block", "pos", "rot", "sx", "sy")} for u in vanities],
               "furniture_export": list(EXPORT)},  # 画像から見つけた家具・造り付け・玄関収納（1/100 の plan-interchange 用）
              open(prefix + "_meta.json", "w", encoding="utf-8"))
    # 建具の枠に入り込んだ紫線・壁の線を切る（検査 C・D と同じ箱で。入隅すぐ脇の窓の枠に外壁の面が当たる等、11/13）
    import fix_fittings
    fix_fittings.fix(prefix + ".jww", prefix + "_meta.json")
    name = prefix.replace("\\", "/").split("/")[-1]
    draw_check(img_path, det, walls, offsets, cols, defaults, prefix + "_壁と柱.png", f"{name}　壁と柱")
    draw_fittings(img_path, det, offsets, placements, skipped, lib, cfg, prefix + "_建具の配置.png",
                  f"{name}　建具の配置", extras, cols)
    print(f"{name}: fittings placed={len(placements)} no part yet={len(skipped)}")
    off_end = [pl for pl in placements if pl.get("end_gap_mm", 0) > cfg["placement"]["end_gap_max_mm"]]
    for pl in off_end:
        print(f"  要確認：建具の端が図面の開口の端から {pl['end_gap_mm']}mm ずれている {pl['block']} 位置{pl['pos']}")
    kinds = defaultdict(int)
    for why in cols.values():
        kinds[why] += 1
    print(f"{name}: walls={len(walls)} (exterior {sum(w.ext for w in walls)}) footprint={fp.bounds} "
          f"offset lines={len(offsets)} columns={len(cols)} {dict(kinds)} remainder-default={len(defaults)}")


if __name__ == "__main__":
    main()
