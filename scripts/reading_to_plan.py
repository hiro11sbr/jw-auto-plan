"""プラン図の読み取りの結果（<階>_walls.json など）を、plan-interchange（stage "detected"）に変える。

usage: reading_to_plan.py <読み取りの結果のフォルダ> <出力 .plan.json> [--title 名前] [--floors 1F,2F]
  例：reading_to_plan.py work/中間データ work/plans/読み取り_プラン1.plan.json --title プラン1

読むもの（あるものだけ）：<階>_walls.json・_openings.json・_腰壁.json・_下がり壁.json・_部屋名.json・
_UB.json・_キッチン.json・_洗面.json・_便器.json。形式は docs/plan-interchange.md。
分からない値は null（推測で埋めない）。吊り元・開く向きは読み取りにないので null（編集画面で R・F で決める）。
住設の部品の形は work/editor_parts.json（export_fixture_parts.py）の本体の大きさを使う。
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
END = 1.0  # mm：同じ点とみなす

WINDOW = {"引違い窓": "window_sliding", "FIX窓": "window_fix", "縦すべり窓": "window_vertical",
          "横すべり窓": "window_horizontal", "縦すべり+FIX": "window_vertical_fix", "横すべり+FIX": "window_horizontal_fix"}
FOLD = [(1000, "folding_2"), (2200, "folding_4"), (1e9, "folding_6")]


def load(p):
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def opening_type(o):
    k = o["kind"]
    if k == "window":
        return WINDOW.get(o.get("window_type") or "", "window_fix" if o.get("window_type") is None else None)
    if k == "entrance_door":
        return "entrance"
    if k in ("swing",):
        return "swing"
    if k == "storage":  # 収納の建具：読み取りが両開き（両端に半分の幅の円弧）と判定した物だけ kind storage（opening_detect・interior_type）。
        return "double_swing"  # 収納でも片開きで描かれていれば kind は swing で、下の swing のまま片開きになる（幅では決めない）
    if k == "sliding_pocket":
        return "sliding_outset" if o.get("outset") else "sliding_in_wall"
    if k == "sliding":  # 引違い戸（壁の中）
        return "sliding_double"
    if k == "folding":
        return next(t for w, t in FOLD if o["width_mm"] < w)
    return None  # ub_door（UB の部品に入っている）・joinery など


def merge_walls(raw, spans):
    """同じ線の上の、同じ種類の壁をつなぐ（重なる・接する・建具の開口ではさまれたすき間）"""
    lines = {}
    for w in raw:
        (x1, y1), (x2, y2) = w["p1"], w["p2"]
        h = abs(y1 - y2) < END
        if not h and abs(x1 - x2) > END:
            continue  # 斜めは読み取りに出ない
        c = y1 if h else x1
        a, b = sorted((x1, x2) if h else (y1, y2))
        lines.setdefault((h, round(c, 1), w["kind"]), []).append([a, b])
    out = []
    for (h, c, kind), segs in lines.items():
        gaps = spans.get((h, c), [])
        segs.sort()
        cur = segs[0][:]
        for a, b in segs[1:]:
            bridged = any(g0 <= cur[1] + END and g1 >= a - END for g0, g1 in gaps)
            if a <= cur[1] + END or bridged:
                cur[1] = max(cur[1], b)
            else:
                out.append((h, c, kind, cur)); cur = [a, b]
        out.append((h, c, kind, cur))
    return out


def outside_of(walls):
    """外壁の外側の向き（p1→p2 に向かって left / right）。外壁の芯で囲まれた形の外が外側"""
    try:
        from shapely.geometry import LineString, Point
        from shapely.ops import polygonize, unary_union
    except ImportError:
        return {}
    ex = [w for w in walls if w["kind"] == "exterior"]
    polys = list(polygonize(unary_union([LineString([w["p1"], w["p2"]]) for w in ex])))
    if not polys:
        return {}
    fp = unary_union(polys)
    out = {}
    for w in ex:
        (x1, y1), (x2, y2) = w["p1"], w["p2"]
        L = math.hypot(x2 - x1, y2 - y1) or 1
        mx, my, nx, ny = (x1 + x2) / 2, (y1 + y2) / 2, -(y2 - y1) / L, (x2 - x1) / L
        left_in = fp.contains(Point(mx + nx * 200, my + ny * 200))
        out[w["id"]] = "right" if left_in else "left"
    return out


def footprint_zones(walls):
    """外壁の芯で囲まれた形を、断熱区画（多角形）として返す。外壁の内側・外側は区画で決める（11/24）。閉じた形がなければ空"""
    try:
        from shapely.geometry import LineString
        from shapely.ops import polygonize, unary_union
    except ImportError:
        return []
    ex = [w for w in walls if w["kind"] == "exterior"]
    polys = list(polygonize(unary_union([LineString([w["p1"], w["p2"]]) for w in ex]))) if ex else []
    zones = []
    for i, pg in enumerate(sorted(polys, key=lambda g: -g.area), 1):
        pts = [[round(x, 1), round(y, 1)] for x, y in list(pg.exterior.coords)[:-1]]
        if len(pts) >= 3:
            zones.append({"id": f"z{i}", "kind": "insulated", "points": pts})
    return zones


def orient(canon, want):
    """部品の中の向き（canon：{名前: [dx,dy]}）を、読み取った向き（want）に合わせる回転・反転"""
    for mirror in (False, True):
        for rot in (0, 90, 180, 270):
            ok = True
            for k, v in canon.items():
                if want.get(k) is None:
                    continue
                x, y = (-v[0] if mirror else v[0]), v[1]
                c, s = round(math.cos(math.radians(rot))), round(math.sin(math.radians(rot)))
                if [x * c - y * s, x * s + y * c] != [round(want[k][0]), round(want[k][1])]:
                    ok = False; break
            if ok:
                return rot, mirror
    return 0, False


def floor_of(d, fl, parts):
    walls_d = load(d / f"{fl}_walls.json")
    ops = load(d / f"{fl}_openings.json") or []
    ops = ops["openings"] if isinstance(ops, dict) else ops
    kamachi_ops = [o for o in ops if o.get("kind") == "kamachi"]  # 框：建具でも壁でもない（rejected 付きで入っている）
    meta_ = load(d / f"{fl}_meta.json") or {}
    exp_ = meta_.get("furniture_export", [])
    rej_ = {e["no"] for e in exp_ if e.get("kind") == "op_rejected"}  # make_plan が家具の線として除いた建具
    ops = [o for o in ops if not o.get("rejected") and o.get("no") not in rej_]
    # 建具の開口（壁のすき間をつなぐのに使う）
    spans = {}
    for o in ops:
        h = o["horizontal"]
        c = round(o["p1_mm"][1] if h else o["p1_mm"][0], 1)
        a, b = sorted((o["p1_mm"][0], o["p2_mm"][0]) if h else (o["p1_mm"][1], o["p2_mm"][1]))
        spans.setdefault((h, c), []).append((a - 5, b + 5))
    wf_ = [e for e in exp_ if e.get("kind") == "wall_final"]
    if wf_:  # make_plan が画像の判定で整えたあとの壁（灰色の帯のない線・家具の線を除き、外壁を閉じたもの）
        raw = [{"p1": [e["a"], e["c"]] if e["horizontal"] else [e["c"], e["a"]], "p2": [e["b"], e["c"]] if e["horizontal"] else [e["c"], e["b"]],
                "kind": "exterior" if e["ext"] else "interior"} for e in wf_]
    else:
        raw = [{"p1": w["p1"], "p2": w["p2"], "kind": w["type"]} for w in walls_d["walls"]]
    meta_ = load(d / f"{fl}_meta.json") or {}
    exp_ = meta_.get("furniture_export", [])
    for o in kamachi_ops:  # 框の壁の端は、柱間の芯（make_plan の kamachi_lines と同じ：開口の外へ jamb だけ探して 227.5 に丸める）
        h = o["horizontal"]; c = o["p1_mm"][1] if h else o["p1_mm"][0]
        a, b = sorted((o["p1_mm"][0], o["p2_mm"][0]) if h else (o["p1_mm"][1], o["p2_mm"][1]))
        ga, gb = round((a - 60) / 227.5) * 227.5, round((b + 60) / 227.5) * 227.5
        raw.append({"p1": [ga, c] if h else [c, ga], "p2": [gb, c] if h else [c, gb], "kind": "kamachi"})
    for it in exp_:  # 壁のない所の框（画像から見つけたもの）：線は壁の面の間（芯の端から 65 引っ込む）
        if it["kind"] == "kamachi_open":
            h, c = it["horizontal"], it["c"]; e0, e1 = it["exact"]
            raw.append({"p1": [e0 - 65, c] if h else [c, e0 - 65], "p2": [e1 + 65, c] if h else [c, e1 + 65], "kind": "kamachi"})

    for w in load(d / f"{fl}_腰壁.json") or []:
        c = w["line_mm"]
        raw.append({"p1": [w["a_mm"], c] if w["horizontal"] else [c, w["a_mm"]],
                    "p2": [w["b_mm"], c] if w["horizontal"] else [c, w["b_mm"]], "kind": "koshikabe"})
    for w in load(d / f"{fl}_下がり壁.json") or []:
        if "line_mm" in w:
            c = w["line_mm"]
            raw.append({"p1": [w["a_mm"], c] if w["horizontal"] else [c, w["a_mm"]],
                        "p2": [w["b_mm"], c] if w["horizontal"] else [c, w["b_mm"]], "kind": "sagari"})
    walls = []
    for h, c, kind, (a, b) in merge_walls(raw, spans):
        if b - a < END:
            continue
        w = {"id": f"w{len(walls) + 1}", "kind": kind, "p1": [round(a, 1), c] if h else [c, round(a, 1)],
             "p2": [round(b, 1), c] if h else [c, round(b, 1)], "height_mm": None, "drop_mm": None}
        if kind == "kamachi":
            w["doma_side"] = None
        walls.append(w)
    out_side = outside_of(walls)
    for w in walls:
        if w["kind"] == "exterior":
            w["outside"] = out_side.get(w["id"], "right")
    # 建具：同じ線の上で、開口を含む壁に付ける
    openings, warn = [], []
    for o in ops:
        t = opening_type(o)
        if not t:
            continue
        h = o["horizontal"]
        c = o["p1_mm"][1] if h else o["p1_mm"][0]
        a, b = sorted((o["p1_mm"][0], o["p2_mm"][0]) if h else (o["p1_mm"][1], o["p2_mm"][1]))
        host = None
        for w in walls:
            wh = abs(w["p1"][1] - w["p2"][1]) < END
            wc = w["p1"][1] if wh else w["p1"][0]
            wa, wb = (w["p1"][0], w["p2"][0]) if wh else (w["p1"][1], w["p2"][1])
            if wh == h and abs(wc - c) < 5 and wa - 5 <= a and b <= wb + 5 and w["kind"] != "opening":
                host = w; break
        if host is None:
            warn.append(f"{fl} 建具 no.{o.get('no')}（{t}）：付く壁がない")
            continue
        wa = host["p1"][0] if h else host["p1"][1]
        hinge = None
        pocket_mm = None
        span0 = b - a  # 読み取りの位置の範囲（p1〜p2）。width_mm（部品選びに使う幅）とは少し違うことがある
        # 読み取りの向き：横の壁は画像の下が＋（＝壁の p1→p2 の右）、縦の壁は画像の右が＋（＝右）。
        # 画像の px は横の壁なら mm と同じ向き、縦の壁なら逆向き（p1 は mm の小さい側）
        side_of = lambda ss: None if ss is None else (("left" if ss == -1 else "right") if h else ("right" if ss == 1 else "left"))  # noqa: E731
        side = side_of(o.get("swing_side"))
        p0_, p1_ = o["px"][0], o["px"][1]
        low_px, high_px = (p0_, p1_) if h else (p1_, p0_)
        if o["kind"] == "sliding_pocket" and o.get("pocket") in ("before", "after"):
            # 読み取りの幅は「戸＋戸袋」（1467 など）。plan-interchange の幅は開口だけ（戸袋は描く時に足す）。
            # 戸袋の側：画像の px の小さい側が before。横の壁は px と mm が同じ向き、縦の壁は逆向き
            gp = o.get("gap_pocket_px") or [1, 1]
            gap = (b - a) * gp[0] / max(1, gp[0] + gp[1])
            pocket_mm = round((b - a) - gap, 1)  # 戸袋の長さ（読み取りのまま。1/50 に戻す時に使う）
            pocket_low = (o["pocket"] == "before") == h  # 戸袋が mm の小さい側
            a, b = (b - gap, b) if pocket_low else (a, a + gap)
            hinge = "p1" if pocket_low else "p2"  # 編集画面：戸袋の側（壁の p1 は小さい側）
            side = side_of(o.get("pocket_face"))  # 戸が走る面（読み取りになければ None）
        elif o.get("hinge_px") is not None:  # 窓にも持たせる（オートドロウは FIX 窓の向きの決めにも使う）
            hinge = "p1" if abs(o["hinge_px"] - low_px) <= abs(o["hinge_px"] - high_px) else "p2"  # 吊り元の端
        if t in ("entrance", "entrance_parent_child") and host["kind"] == "exterior":
            side = host.get("outside") or side  # 玄関ドアは外開き（外壁の外側の向き）
        openings.append({"id": f"o{len(openings) + 1}", "wall": host["id"], "type": t, "from_mm": round(a - wa, 1),
                         "width_mm": round(b - a), "height_mm": None, "sill_mm": None, "code": None,
                         "hinge": hinge, "side": "out" if t.startswith("window") else side,
                         "centre_line": not t.startswith("window") or t == "window_sliding", "maker": None, "part": None})
        if pocket_mm is not None:
            openings[-1]["pocket_mm"] = pocket_mm
        if o.get("width_mm") and abs(o["width_mm"] - span0) > 1:
            openings[-1]["read_width_mm"] = round(o["width_mm"], 1)  # 読み取りの幅（1/50 の部品選びで使う）
        if t.startswith("window") and (o.get("label") or {}).get("code"):
            openings[-1]["code"] = o["label"]["code"]  # 窓の呼称（図面の文字から読んだもの）
        if t.startswith("window") and (o.get("label") or {}).get("width_mm"):
            openings[-1]["label_width_mm"] = o["label"]["width_mm"]  # 印字の呼称から引いた枠の幅（部品選びで開口の幅より優先される）
    # 部屋名（画像の px → mm。同じ名前の切れ端は 1 つに）
    rooms = []
    k, (x0, y0) = walls_d.get("mm_per_px"), walls_d.get("origin_px") or (None, None)
    for n in load(d / f"{fl}_部屋名.json") or []:
        if not n.get("name") or k is None:
            continue
        p = [round((n["x"] - x0) * k), round((y0 - n["y"]) * k)]
        if any(r["name"] == n["name"] and math.dist(r["seed"], p) < 2730 for r in rooms):
            continue
        rooms.append({"id": f"r{len(rooms) + 1}", "name": n["name"], "seed": p, "floor_level_mm": None, "ceiling_mm": None})
    # 住設
    fixtures = []
    by_kind = {}
    for pt in parts:
        by_kind.setdefault(pt["kind"], []).append(pt)

    def body(pt):
        b = pt["body"]
        return [round(b[2] - b[0]), round(b[3] - b[1])]

    def shape_of(kind, part):  # 1/100 の単純化した形（editor.html の SHAPES と同じ名前）
        if kind == "kitchen":
            return "kitchen_pen" if "ペニンシュラ" in part else "kitchen_I"
        if kind == "ub":
            return "ub_facing" if "浴槽が正面" in part else "ub_beside"
        return kind

    def add(kind, part, pos, rot, mirror, size):
        fixtures.append({"id": f"f{len(fixtures) + 1}", "kind": kind, "shape": shape_of(kind, part), "part": part,
                         "pos": [round(pos[0], 1), round(pos[1], 1)], "rot_deg": rot, "mirror": mirror, "size_mm": size})
    # make_plan が実際に置いた位置・向き（meta.json の ub・kitchen・vanity）があれば、それをそのまま使う。
    # なければ（古い meta）、読み取りの向きと壁の面から求める
    PART_BY = {p_["name"]: p_ for p_ in parts}

    def tp(x, y, rot, sx):  # 部品の中の点を、置いた向き（反転してから回す）へ。make_plan の ub_layout と同じ
        a = math.radians(rot)
        return (x * sx * math.cos(a) - y * math.sin(a), x * sx * math.sin(a) + y * math.cos(a))

    def from_meta(key, i, n):
        ml = meta_.get(key, [])
        if len(ml) != n or i >= len(ml):
            return None
        m = ml[i]
        pt_ = PART_BY.get(m["block"])
        res = {"rot": m["rot"], "mirror": m["sx"] == -1, "pos": m["pos"], "block": m["block"], "part": pt_}
        if pt_:
            b = pt_["body"]
            t = tp((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, m["rot"], m["sx"])
            res["center"] = [m["pos"][0] + t[0], m["pos"][1] + t[1]]
        return res
    ubs_ = load(d / f"{fl}_UB.json") or []
    for i_, u in enumerate(ubs_):
        door = u.get("door")
        facing = door and u.get("tub") and door[0] == -u["tub"][0] and door[1] == -u["tub"][1]
        name = next((p["name"] for p in by_kind.get("ub", []) if ("浴槽が正面" in p["name"]) == bool(facing)), "UB")
        mt = from_meta("ub", i_, len(ubs_))
        if mt:
            rot, mir = mt["rot"], mt["mirror"]
        else:  # ドアの端（door_end）も見る（見ないと左右が逆の向きを選ぶことがある）
            canon = {"tub": [-1, 0], "door": [1, 0] if facing else [0, -1], "door_end": [0, -1] if facing else [1, 0]}
            rot, mir = orient(canon, {"tub": u.get("tub"), "door": door, "door_end": u.get("door_end")})
        iw, ih = u.get("inner_mm", [1616, 1616])
        size = [iw, ih] if rot % 180 == 0 else [ih, iw]
        add("ub", name, u["center_mm"], rot, mir, [round(v) for v in size])
    ks_ = [kc for kc in (load(d / f"{fl}_キッチン.json") or [])]
    for i_, kc in enumerate(ks_):
        if kc.get("kind") == "island":
            continue
        cand = [p for p in by_kind.get("kitchen", []) if ("ペニンシュラ" in p["name"]) == (kc.get("kind") == "peninsula")]
        if not cand:
            continue
        mt = from_meta("kitchen", i_, len([k_ for k_ in ks_ if k_.get("kind") != "island"]) if False else len(ks_))
        if mt and mt.get("part") and "center" in mt:
            pt = mt["part"]; w_, d_ = body(pt)
            add("kitchen", pt["name"], mt["center"], mt["rot"], mt["mirror"], [w_, d_])
            continue
        pt = min(cand, key=lambda p: abs(body(p)[0] - kc.get("len_mm", 2550)))
        w_, d_ = body(pt)
        rot, mir = orient({"stove": [-1, 0], "back": [0, 1]}, {"stove": kc.get("stove"), "back": kc.get("back")})
        bx = kc["box_mm"]; cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        bk, sv = kc.get("back") or [0, 0], kc.get("stove") or [0, 0]
        if kc.get("back_wall_mm") is not None:  # 背中を壁の面へ
            face = kc["back_wall_mm"] - 65 * (bk[0] or bk[1])
            if bk[0]: cx = face - bk[0] * d_ / 2
            if bk[1]: cy = face - bk[1] * d_ / 2
        if kc.get("stove_face_mm") is not None:  # コンロの端を壁の面へ
            if sv[0]: cx = kc["stove_face_mm"] - sv[0] * w_ / 2
            if sv[1]: cy = kc["stove_face_mm"] - sv[1] * w_ / 2
        add("kitchen", pt["name"], [cx, cy], rot, mir, [w_, d_])
    vs_ = load(d / f"{fl}_洗面.json") or []
    for i_, v in enumerate(vs_):
        cand = by_kind.get("vanity", [])
        mt = from_meta("vanity", i_, len(vs_))
        if mt and mt.get("part") and "center" in mt:
            pt = mt["part"]; w_, d_ = body(pt)
            add("vanity", pt["name"], mt["center"], mt["rot"], mt["mirror"], [w_, d_])
            continue
        # 部品のない間口（汎用：読み取りの間口 × 奥行き 550 の四角）は、読み取りの幅をそのまま持つ（部品の幅に丸めない）
        generic = bool(mt) and not mt.get("part") or not cand
        if not generic:
            pt = min(cand, key=lambda p: abs(body(p)[0] - v["width_mm"]))
            generic = abs(body(pt)[0] - v["width_mm"]) > 150
        if generic:
            name_, w_, d_ = "洗面台（汎用）", round(v["width_mm"]), (414 if v["width_mm"] <= 750 else 550)
        else:
            name_ = pt["name"]; w_, d_ = body(pt)
        if mt:
            rot, mir = mt["rot"], mt["mirror"]
        else:
            rot, mir = orient({"back": [0, 1]}, {"back": v.get("back")})
        cx, cy = v["centre_mm"]
        bk = v.get("back") or [0, 0]
        if v.get("back_wall_mm") is not None:
            face = v["back_wall_mm"] - 65 * (bk[0] or bk[1])
            if bk[0]: cx = face - bk[0] * d_ / 2
            if bk[1]: cy = face - bk[1] * d_ / 2
        add("vanity", name_, [cx, cy], rot, mir, [w_, d_])
    tl = load(d / f"{fl}_便器_手直し.json") or load(d / f"{fl}_便器.json") or []
    for t in tl:
        cand = by_kind.get("toilet", [])
        if not cand or "tip_mm" not in t:
            continue
        pt = cand[0]; w_, d_ = body(pt)
        rot, mir = orient({"front": [1, 0]}, {"front": t.get("front")})
        f = t.get("front") or [1, 0]
        add("toilet", pt["name"], [t["tip_mm"][0] - f[0] * w_ / 2, t["tip_mm"][1] - f[1] * w_ / 2], rot, mir, [w_, d_])
    # 斜めの框：読み取りの 3 本（芯の線・壁の面の間の 2 本）。芯の線を壁（kamachi）にし、3 本は raw_lines に残す
    # （1/50 に戻す時に、壁の端が動いていなければそのまま使う）。土間側＝2 本のうち玄関・土間の部屋名に近い方の側
    sl = [it["line"] for it in exp_ if it["kind"] == "kamachi_line"]
    gen_ = [r["seed"] for r in rooms if re.search("玄関|土間", r["name"])]
    while len(sl) >= 3:
        C, P, Q = sl.pop(0), sl.pop(0), sl.pop(0)
        dxu, dyu = C[1][0] - C[0][0], C[1][1] - C[0][1]
        Lc = math.hypot(dxu, dyu) or 1
        left = (-dyu / Lc, dxu / Lc)
        mid = lambda ln: ((ln[0][0] + ln[1][0]) / 2, (ln[0][1] + ln[1][1]) / 2)  # noqa: E731
        far = max((P, Q), key=lambda ln: (min(math.dist(mid(ln), g) for g in gen_) * -1) if gen_ else 0)  # 玄関に近い方
        m = mid(far)
        side = "left" if (m[0] - C[0][0]) * left[0] + (m[1] - C[0][1]) * left[1] > 0 else "right"
        walls.append({"id": f"w{len(walls) + 1}", "kind": "kamachi", "p1": [round(v, 1) for v in C[0]], "p2": [round(v, 1) for v in C[1]],
                      "doma_side": side, "height_mm": None, "drop_mm": None, "raw_lines": [C, P, Q]})
    # 画像から見つけた家具・造り付け・玄関収納（make_plan が meta.json の furniture_export に残す）
    furniture, storage = [], []
    NAME = {"fridge": "冷蔵庫", "cupboard": "カップボード", "genkan_low": "玄関収納（カウンター）", "genkan_tall": "玄関収納（トール）"}
    for it in exp_:
        if "rect" not in it:  # 框の項目は別（上で壁にした）
            continue
        x0, y0, x1, y1 = it["rect"]
        e = {"id": "", "kind": it["kind"], "name": NAME.get(it["kind"], it["kind"]), "pos": [round((x0 + x1) / 2, 1), round((y0 + y1) / 2, 1)],
             "rot_deg": 0, "size_mm": [round(x1 - x0, 1), round(y1 - y0, 1)], "back": it.get("back")}
        if it.get("units"):
            e["units"] = it["units"]
        lst = furniture if it["kind"] == "fridge" else storage
        e["id"] = ("k" if lst is furniture else "c") + str(len(lst) + 1)
        lst.append(e)
    stor_lines = [[e["horizontal"], e["c_mm"], e["a_mm"], e["b_mm"]] for e in exp_ if e.get("kind") == "stor"]  # 玄関ドアの位置決めに使う収納の線
    fl_d = {"id": fl, "level_mm": None, "floor_height_mm": None, "walls": walls, "openings": openings, "rooms": rooms,
            "zones": footprint_zones(walls), "fixtures": fixtures, "storage_lines": stor_lines, "dimensions": [], "storage": storage, "stairs": [], "furniture": furniture, "outdoor": [], "notes": []}
    return fl_d, warn


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = {a.split("=")[0]: a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--") and "=" in a}
    d, out = Path(args[0]), Path(args[1])
    floors = opt.get("--floors", "").split(",") if opt.get("--floors") else \
        sorted(p.name[: -len("_walls.json")] for p in d.glob("*_walls.json") if "_帯" not in p.name)
    pj = ROOT / "work" / "editor_parts.json"
    if not pj.exists():  # 住設の形（部品集から）。なければ書き出す
        import subprocess
        subprocess.run([sys.executable, "-I", str(HERE / "export_fixture_parts.py")], check=False, capture_output=True)
    parts = (load(pj) or {}).get("parts", [])
    plan = {"format": "plan-interchange", "version": "0.1.0", "stage": "detected", "units": "mm", "y_up": True,
            "meta": {"title": opt.get("--title", d.name), "grid_mm": 910, "created_by": "jw-auto-draw", "spec": None, "north_deg": None},
            "floors": [], "editor": {"guides": []}}
    for fl in floors:
        f, warn = floor_of(d, fl, parts)
        plan["floors"].append(f)
        print(f"{fl}: 壁 {len(f['walls'])}　建具 {len(f['openings'])}　部屋 {len(f['rooms'])}　住設 {len(f['fixtures'])}")
        for w in warn:
            print("  ", w)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
