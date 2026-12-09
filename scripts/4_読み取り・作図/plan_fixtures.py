"""住設（ユニットバス・キッチン・洗面台）の置き方（make_plan.py から分けた。11/23）"""
import json
import math
import sys

from pathlib import Path

import ezjww

sys.path[0:0] = [str(p) for p in Path(__file__).resolve().parent.parent.glob("[345]_*")]  # -I drops the script dir


# ---------------------------------------------------------------- output
def generic_wet(key, S=50.0):
    """汎用の水回りの部品（05_設定/汎用部品の線.json の parts[key]。メーカーの部品から痕跡を消した線、部品づくりが作る）
    を、部品集のブロックと同じ形（用紙mm、円弧はラジアン）で返す。向き・原点は元のメーカーのブロックと同じ。
    なければ None（前の簡単な形を使う）。四角だけの形では物足りない（user 12/9）"""
    try:
        from custom_spec import derived_parts
        p = derived_parts().get("parts", {}).get(key)
    except Exception:
        p = None
    if not p or not p.get("lines"):
        return None
    base = {"pen_color": 1, "pen_style": 1}
    ents = [{"type": "LINE", "start_x": a / S, "start_y": b / S, "end_x": c / S, "end_y": d / S, "base": base}
            for a, b, c, d in p["lines"]]
    for cx, cy, r, a0, sw in p.get("arcs", []):
        if abs(sw) >= 359.99:  # 円（ezjww の円弧は 360° を持てない）
            ents.append({"type": "CIRCLE", "center_x": cx / S, "center_y": cy / S, "radius": r / S, "base": base})
        else:
            ents.append({"type": "ARC", "center_x": cx / S, "center_y": cy / S, "radius": r / S, "start_angle": math.radians(a0),
                         "arc_angle": math.radians(sw), "tilt_angle": 0.0, "flatness": 1.0, "is_full_circle": False, "base": base})
    return ents


def generic_toilet_part():
    """汎用の便器（generic_wet の「便器」）を、便器の部品の json の形（便器の中心が原点、前が +x）で。なければ None"""
    try:
        from custom_spec import derived_parts
        p = derived_parts().get("parts", {}).get("便器")
    except Exception:
        p = None
    if not p or not p.get("lines"):
        return None
    ents = [{"t": "L", "p": list(l)} for l in p["lines"]]
    ents += [{"t": "A", "c": [cx, cy], "r": r, "a0": math.radians(a0), "sw": math.radians(sw)} for cx, cy, r, a0, sw in p.get("arcs", [])]
    L_, W_ = p.get("size", [736.0, 386.0])
    return {"名前": "汎用の便器", "長さ_mm": float(L_), "幅_mm": float(W_), "基準": "便器の中心", "前": "+x", "entities": ents}


def _generic_ub(kind):
    """UB の部品がない時（配布用）の簡単な形：外形・内側・浴槽・ドアの枠（用紙mm、1/50）。
    向きは部品集と同じ（浴槽が左の壁。beside はドアが下の壁の右寄り、facing は右の壁の下寄り）"""
    S = 50.0
    def rect(x0, y0, x1, y1):
        return [{"type": "LINE", "start_x": a / S, "start_y": b / S, "end_x": c / S, "end_y": d / S,
                 "base": {"pen_color": 1, "pen_style": 1}}
                for a, b, c, d in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0))]
    if kind == "beside":
        es = rect(32, 47, 1668, 1683) + rect(50, 65, 1650, 1665) + rect(90, 120, 780, 1610) + rect(900, 0, 1640, 47)
    else:
        es = rect(32, 17, 1668, 1653) + rect(50, 35, 1650, 1635) + rect(90, 90, 780, 1580) + rect(1668, 45, 1715, 790)
    return es


def ub_close_walls(walls, ub_path, cfg):
    """ユニットバスは必ず 4 方を壁で囲む。読み取りで抜けた辺（壁の帯が線からずれて描かれた等）に、内壁を足す
    （プラン4 1F 浴室の左の壁、user 12/9）。辺の線は、UB の内側の端から壁の半分ほど先の、半グリッドの線。
    返す：足した壁の数"""
    from plan_base import Wall
    if not Path(ub_path).exists():
        return 0
    ubs = json.load(open(ub_path, encoding="utf-8")) or []
    half = cfg["input"]["half_grid_mm"]
    snap = lambda v: round(v / half) * half  # noqa: E731
    n = 0
    for u in ubs:
        cx, cy = u["center_mm"]
        iw, ih = u.get("inner_mm") or [1616, 1616]
        x0, x1 = snap(cx - iw / 2 - 90), snap(cx + iw / 2 + 90)
        y0, y1 = snap(cy - ih / 2 - 90), snap(cy + ih / 2 + 90)
        if not (1400 < x1 - x0 < 2800 and 1400 < y1 - y0 < 2800):
            continue
        for h, c, a, b in ((True, y0, x0, x1), (True, y1, x0, x1), (False, x0, y0, y1), (False, x1, y0, y1)):
            cov = sorted((max(a, w.a), min(b, w.b)) for w in walls
                         if w.h == h and abs(w.c - c) < 1 and w.b > a + 1 and w.a < b - 1)
            t, gaps = a, []
            for lo, hi in cov:
                if lo > t + 1:
                    gaps.append((t, lo))
                t = max(t, hi)
            if b > t + 1:
                gaps.append((t, b))
            for lo, hi in gaps:
                if hi - lo < 200:
                    continue
                walls.append(Wall((lo, c), (hi, c), False) if h else Wall((c, lo), (c, hi), False))
                n += 1
                print(f"UB のまわりの抜けた壁を足す: {'横' if h else '縦'} 線{c:g} {lo:g}〜{hi:g}")
    return n


def ub_layout(ub_path, cfg):
    """読み取った UB（<階>_UB.json）に、UB の部品を置く（user 11/16）。部品の外形の中心を UB の壁芯の
    真ん中に置き、浴槽の壁・ドアの壁・ドアの寄りが合うように回す／裏返す。
    返す：(置き方のリスト [{block, ents, pos, rot, sx, sy}], ドアの開口 [{horizontal, line, span, word}])"""
    if not Path(ub_path).exists():
        return [], []
    ubs = json.load(open(ub_path, encoding="utf-8"))
    if not ubs:
        return [], []
    up = cfg.get("ub_part", {})
    S = cfg["layers"]["scale"]
    blocks = {}
    lib_p = Path(__file__).resolve().parent.parent.parent / up.get("library", "").replace("\\", "/") if up.get("library") else None
    if lib_p and lib_p.is_file():
        blocks = {b["name"]: b["entities"] for b in ezjww.read_document(str(lib_p))["block_defs"]}
    canon = {"beside": {"tub": [-1, 0], "door": [0, -1], "door_end": [1, 0]},
             "facing": {"tub": [-1, 0], "door": [1, 0], "door_end": [0, -1]}}
    out, cuts = [], []
    for u in ubs:
        door = u.get("door")
        kind = "facing" if door and door[0] == -u["tub"][0] and door[1] == -u["tub"][1] else "beside"
        # 大きさ：内側の長い辺が 1950 以上なら 1621（壁芯 2275×1820）、それ以外は 1616（11/16）
        size = "1621" if max(u.get("inner_mm", [0, 0])) >= 1950 else "1616"
        spec_ = {**canon[kind], **up.get(kind, {}), **up.get("sizes", {}).get(size, {}).get(kind, {})}
        name = spec_.get("block")
        ents = blocks.get(name) if name else None
        if ents is None and generic_wet(f"UB{size}_{kind}", S) is not None:
            name, ents = f"汎用_標準_UB{size}_{kind}", generic_wet(f"UB{size}_{kind}", S)
        if ents is None:
            name, ents = f"UB_{kind}", _generic_ub(kind)
        # 部品の中心：4つの角の L字ガイドの長方形の中心（user 11/18。外形の線の範囲で取ると 7.5mm ずれ、
        # ガイドが壁に埋まった）。ガイドがない部品は、外形（1000mm 以上の線の範囲）の中心（user 11/18）
        from ub_guide import guide_box
        gb = guide_box([((e["start_x"] * S, e["start_y"] * S), (e["end_x"] * S, e["end_y"] * S))
                        for e in ents if e["type"] == "LINE"])
        long_ = [e for e in ents if e["type"] == "LINE"
                 and math.hypot(e["end_x"] - e["start_x"], e["end_y"] - e["start_y"]) * S >= 1000]
        xs = [v * S for e in long_ for v in (e["start_x"], e["end_x"])]
        ys = [v * S for e in long_ for v in (e["start_y"], e["end_y"])]
        bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)  # 外形（ドアの枠を探す時に使う）
        cl = ((gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2) if gb else ((bx0 + bx1) / 2, (by0 + by1) / 2)
        if not gb and blocks.get(name) is not None:
            print(f"UB の部品 {name}：L字ガイドなし。外形の中心で置いた")
        best = None
        for rot in (0, 90, 180, 270):
            for sx in (1, -1):
                a = math.radians(rot)
                f = lambda v, a=a, sx=sx: (round(v[0] * sx * math.cos(a) - v[1] * math.sin(a)),  # noqa: E731
                                           round(v[0] * sx * math.sin(a) + v[1] * math.cos(a)))
                ok = f(spec_["tub"]) == tuple(u["tub"])
                if door:
                    ok = ok and f(spec_["door"]) == tuple(door) and f(spec_["door_end"]) == tuple(u["door_end"])
                if ok and best is None:
                    best = (rot, sx, f)
        if best is None:
            print(f"UB @{u['center_mm']}：部品の向きが合わない（浴槽{u['tub']} ドア{door}）。置かない")
            continue
        rot, sx, f = best
        a = math.radians(rot)

        def tp(x, y, a=a, sx=sx):
            return (x * sx * math.cos(a) - y * math.sin(a), x * sx * math.sin(a) + y * math.cos(a))
        c_ = tp(*cl)
        pos = (u["center_mm"][0] - c_[0], u["center_mm"][1] - c_[1])
        out.append({"block": name, "ents": ents, "pos": pos, "rot": rot, "sx": sx, "sy": 1, "kind": kind})
        print(f"UB の部品: {name} 中心{tuple(u['center_mm'])} 回転{rot} 裏返し{'あり' if sx < 0 else 'なし'}")
        if not door:
            continue
        # ドアの開口：部品の、ドアの側で外形の外に出ている線（ドアの枠）の範囲。壁はそこで切る
        dl = spec_["door"]
        outside = []
        for e in ents:
            if e["type"] != "LINE":
                continue
            pts = [(e["start_x"] * S, e["start_y"] * S), (e["end_x"] * S, e["end_y"] * S)]
            # （外形の角の印＝かぎの線は外す：外形の端から 10 以内）
            if all(((x - bx1 > 1) if dl[0] > 0 else (bx0 - x > 1) if dl[0] < 0 else (y - by1 > 1) if dl[1] > 0 else (by0 - y > 1))
                   and ((by0 + 10 < y < by1 - 10) if dl[0] else (bx0 + 10 < x < bx1 - 10)) for x, y in pts):
                outside += pts
        h = bool(u["door_horizontal"])
        if outside:
            ws = [tp(x, y) for x, y in outside]
            ts = [(pos[0] + p[0]) if h else (pos[1] + p[1]) for p in ws]
            span = (min(ts), max(ts))
        else:
            span = tuple(u["door_span_mm"])
        if u.get("door_line_mm") is None:
            # ドアの壁の芯が読めなかった時は、UB の内側の寸法から推す（内側の端＋壁の半分ほど先の、半グリッドの線）。
            # 推さずに飛ばすと、部品のドアが壁の上に描かれ、壁が切れなかった（プラン4 1F、user 12/9）
            half_ = cfg["input"]["half_grid_mm"]
            k_ = 1 if h else 0  # ドアの壁の芯は、縦の壁なら x、横の壁なら y
            dk = door[0] if h is False else door[1]
            inner_ = (u.get("inner_mm") or [1616, 1616])[k_]
            guess = u["center_mm"][k_] + dk * (inner_ / 2 + 90)
            u["door_line_mm"] = round(guess / half_) * half_
            print(f"UB のドアの壁の芯を推した: {'横' if h else '縦'} 線{u['door_line_mm']:g}")
        cuts.append({"horizontal": h, "line": u["door_line_mm"], "span": span, "word": "UB開口", "block": None,
                     "sx": 1, "sy": 1, "outward": 0})
        # 開口部の中心線（室内の建具は全部、ドア芯から200ずつ、user 11/15）
        m_, L_ = (span[0] + span[1]) / 2, u["door_line_mm"]
        out[-1]["centre"] = (((m_, L_ - 200), (m_, L_ + 200)) if h else ((L_ - 200, m_), (L_ + 200, m_)))
        print(f"UB のドアの開口: {'横' if h else '縦'} 線{u['door_line_mm']:g} {span[0]:.1f}〜{span[1]:.1f}")
    return out, cuts


def _generic_kitchen():
    """キッチンの部品がない時（配布用）の簡単な形：天板 2550×650・コンロ・シンク（用紙mm、1/50）。
    向きは部品集と同じ（コンロが左の端、背中が上）"""
    S = 50.0
    es = []
    for x0, y0, x1, y1 in ((0, 0, 2550, 650), (150, 70, 750, 600), (1500, 80, 2350, 580)):
        for a, b, c, d in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
            es.append({"type": "LINE", "start_x": a / S, "start_y": b / S, "end_x": c / S, "end_y": d / S,
                       "base": {"pen_color": 1, "pen_style": 1}})
    for cx_, cy_ in ((300, 250), (600, 250), (450, 470)):
        es.append({"type": "CIRCLE", "center_x": cx_ / S, "center_y": cy_ / S, "radius": 90 / S,
                   "base": {"pen_color": 1, "pen_style": 1}})
    return es


def kitchen_layout(k_path, cfg, walls=()):
    """読み取ったキッチン（<階>_キッチン.json）に、キッチンの部品を置く（user 11/16）。
    コンロの端を、その先の壁の面（石膏ボードの面）に付ける。作業する側の天板の端を元の図の天板の端に
    そろえる（背中に壁があれば、背中を壁の面に付ける）。返す：[{block, ents, pos, rot, sx, sy, kind}]"""
    if not Path(k_path).exists():
        return []
    ks = json.load(open(k_path, encoding="utf-8"))
    if not ks:
        return []
    kp = cfg.get("kitchen_part", {})
    S = cfg["layers"]["scale"]
    board = cfg["offsets_mm"]["board_face_inside"]
    lib_p = Path(__file__).resolve().parent.parent.parent / kp.get("library", "").replace("\\", "/") if kp.get("library") else None
    blocks = {}
    if lib_p and lib_p.is_file():
        blocks = {b["name"]: b["entities"] for b in ezjww.read_document(str(lib_p))["block_defs"]}

    def part_for(k):
        """型（I型・ペニンシュラ）に合う部品。I型の部品をペニンシュラに使ってはいけない（user 11/16）。
        返す：(name, ents, stove0, back0) か None（置かない）"""
        if k.get("kind") == "island":
            return None
        if k.get("kind") == "peninsula":
            pn = kp.get("peninsula", {})
            cand = [(abs(int(w) - k["len_mm"]), n) for w, n in pn.get("blocks", {}).items() if n in blocks]
            if not cand:
                # メーカーの部品がなければ汎用（W2435・W2585、近い方。user 12/9）
                gc = [(abs(w - k["len_mm"]), w) for w in (2435, 2585) if generic_wet(f"キッチンペニンシュラ_W{w}", S) is not None]
                if gc:
                    w = min(gc)[1]
                    return (f"汎用_標準_キッチンペニンシュラ_W{w}", generic_wet(f"キッチンペニンシュラ_W{w}", S),
                            pn.get("stove", [-1, 0]), pn.get("back", [0, 1]))
                print("キッチン（ペニンシュラ）：部品がない。I型の部品は使わないので置かない")
                return None
            n = min(cand)[1]
            return n, blocks[n], pn.get("stove", [-1, 0]), pn.get("back", [0, 1])
        n = kp.get("block")
        if n in blocks:
            return n, blocks[n], kp.get("stove", [-1, 0]), kp.get("back", [0, 1])
        g_ = generic_wet("キッチンI型_W2550", S)
        if g_ is not None:
            return "汎用_標準_キッチンI型_W2550", g_, kp.get("stove", [-1, 0]), kp.get("back", [0, 1])
        return "キッチン_I型_W2550", _generic_kitchen(), kp.get("stove", [-1, 0]), kp.get("back", [0, 1])
    out = []
    for k in ks:
        pf = part_for(k)
        if pf is None:
            continue
        name, ents, stove0, back0 = pf
        # 部品の天板の外形（長い線の範囲）
        long_ = [e for e in ents if e["type"] == "LINE"
                 and math.hypot(e["end_x"] - e["start_x"], e["end_y"] - e["start_y"]) * S >= 500]
        xs = [v * S for e in long_ for v in (e["start_x"], e["end_x"])]
        ys = [v * S for e in long_ for v in (e["start_y"], e["end_y"])]
        corners = [(x, y) for x in (min(xs), max(xs)) for y in (min(ys), max(ys))]
        depth = max(ys) - min(ys)
        best = None
        for rot in (0, 90, 180, 270):
            for sx in (1, -1):
                a = math.radians(rot)
                f = lambda v, a=a, sx=sx: (round(v[0] * sx * math.cos(a) - v[1] * math.sin(a)),  # noqa: E731
                                           round(v[0] * sx * math.sin(a) + v[1] * math.cos(a)))
                if best is None and f(stove0) == tuple(k["stove"]) and f(back0) == tuple(k["back"]):
                    best = (rot, sx)
        if best is None:
            continue
        rot, sx = best
        a = math.radians(rot)
        tc = [(x * sx * math.cos(a) - y * math.sin(a), x * sx * math.sin(a) + y * math.cos(a)) for x, y in corners]
        h = k["horizontal"]
        ti, ui = (0, 1) if h else (1, 0)
        t_lo, t_hi = min(p[ti] for p in tc), max(p[ti] for p in tc)
        u_lo, u_hi = min(p[ui] for p in tc), max(p[ui] for p in tc)
        ss = k["stove"][ti]
        bs = k["back"][ui]
        dt = k["stove_face_mm"] - (t_hi if ss > 0 else t_lo)
        if k.get("back_wall_mm") is not None:
            back_face = k["back_wall_mm"] - bs * board
            du = back_face - (u_hi if bs > 0 else u_lo)
        else:
            du = k["front_mm"] - (u_lo if bs > 0 else u_hi)
        pos = (dt, du) if h else (du, dt)
        out.append({"block": name, "ents": ents, "pos": pos, "rot": rot, "sx": sx, "sy": 1, "kind": "kitchen"})
        print(f"キッチンの部品: {name} {'横' if h else '縦'} コンロ{tuple(k['stove'])} 背中{tuple(k['back'])}"
              f" 回転{rot} 裏返し{'あり' if sx < 0 else 'なし'}（奥行き{depth:.0f}、元の図の天板 {k['depth_mm']}）")
    return out


def _generic_vanity(W, D, S=50.0):
    """汎用の洗面台（部品のない間口。user 11/19「四角は洗面台ぽく」）：外形 W×D、手前のカウンターの縁、
    真ん中に洗面ボウル（だ円）、壁側に水栓。壁が上（+y）、間口が x（洗面台の部品と同じ向き）"""
    L = []

    def ln(a, b, c, d):
        L.append({"type": "LINE", "start_x": a / S, "start_y": b / S, "end_x": c / S, "end_y": d / S,
                  "base": {"pen_color": 1, "pen_style": 1}})
    for a, b, c, d in ((0, 0, W, 0), (W, 0, W, D), (W, D, 0, D), (0, D, 0, 0)):
        ln(a, b, c, d)
    ln(0, 40, W, 40)  # 手前のカウンターの縁
    cx, cy = W / 2, D * 0.45
    rx, ry = min(260.0, W * 0.2), D * 0.27
    n = 32
    pts = [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]
    for (a, b), (c, d) in zip(pts, pts[1:]):
        ln(a, b, c, d)
    # 水栓：壁側の台と、ボウルへ向く吐水口
    for a, b, c, d in ((cx - 40, D - 120, cx + 40, D - 120), (cx + 40, D - 120, cx + 40, D - 60),
                       (cx + 40, D - 60, cx - 40, D - 60), (cx - 40, D - 60, cx - 40, D - 120)):
        ln(a, b, c, d)
    ln(cx, D - 120, cx, cy + ry - 20)
    return L


def vanity_layout(v_path, cfg):
    """読み取った洗面台（<階>_洗面.json）に、洗面化粧台の部品を置く（user 11/16）。元の図の間口にいちばん近い
    部品（150mm 以内）を、背中を壁の面（石膏ボードの面）に付け、間口の真ん中を元の図の洗面台の真ん中に
    そろえる。部品がなければ（配布用）簡単な形（外形と洗面ボール）。部品は壁が上（+y）、間口が x。
    返す：[{block, ents, pos, rot, sx, sy, kind}]"""
    if not Path(v_path).exists():
        return []
    vs = json.load(open(v_path, encoding="utf-8"))
    if not vs:
        return []
    vp = cfg.get("vanity_part", {})
    S = cfg["layers"]["scale"]
    board = cfg["offsets_mm"]["board_face_inside"]
    lib_p = Path(__file__).resolve().parent.parent.parent / vp.get("library", "").replace("\\", "/") if vp.get("library") else None
    blocks = {}
    if lib_p and lib_p.is_file():
        blocks = {b["name"]: b["entities"] for b in ezjww.read_document(str(lib_p))["block_defs"]}
    out = []
    for v in vs:
        want = v["width_mm"]
        slop = None
        if want < vp.get("slop_max_mm", 750) and not vp.get("fixed"):
            # 間口 750 未満は洗面台でなくスロップシンク（ランドリー・家事室）（user 11/17、11/18「750 未満」）。
            # スロップシンクの部品（TOTO SK507、user 11/18）があれば置き、なければ置かない
            slop = vp.get("slop_sink")
            if (not slop or slop not in blocks) and generic_wet("スロップシンク", S) is not None:
                slop = "汎用_標準_スロップシンク"  # メーカーの部品がなければ汎用（user 12/9）
                blocks = {**blocks, slop: generic_wet("スロップシンク", S)}
            if not slop or slop not in blocks:
                print(f"洗面台 間口{want:.0f}：750 未満なので置かない（スロップシンクの可能性）")
                continue
        cand = [(abs(int(w) - want), int(w), n) for w, n in vp.get("blocks", {}).items() if n in blocks]
        if slop:
            name, ents = slop, blocks[slop]
            print(f"洗面台 間口{want:.0f}：750 未満なのでスロップシンクを置く（{slop}）")
        elif cand and (vp.get("fixed") or min(cand)[0] <= 150):  # fixed＝画面で大きさを指定した時は、間口が違っても指定の大きさを置く
            _d, wsel, name = min(cand)
            ents = blocks[name]
        else:
            # 部品のない間口は、決めた大きさの四角だけを描く（user 11/18：W1650 は W1650×D550 の四角）
            box = min(((abs(int(w) - want), wd) for w, wd in vp.get("boxes", {}).items()), default=None)
            if box is None or box[0] > 150:
                # 汎用の洗面台（パナソニックにある間口の各サイズ。user 11/19）：いちばん近い間口
                vg = cfg.get("vanity_generic", {})
                gs = [(abs(int(w) - want), int(w)) for w in vg.get("sizes", [])]
                if gs and min(gs)[0] <= 150:
                    wg = min(gs)[1]
                    box = (min(gs)[0], [wg, vg.get("depth_by_size", {}).get(str(wg), vg.get("depth_mm", 550))])
            if box is None or box[0] > 150:
                # 近い部品がなければ書かない（user 11/17）
                print(f"洗面台 間口{want:.0f}：近い部品がない。置かない")
                continue
            W_, D_ = box[1]
            name = f"洗面台_W{W_:g}_汎用"
            ents = generic_wet(f"洗面_W{W_:g}", S)  # メーカーの部品から作った汎用の形（あれば）
            if ents is not None:
                name = f"汎用_標準_洗面_W{W_:g}"
            else:
                ents = _generic_vanity(W_, D_, S)
        xs = [val * S for e in ents if e["type"] == "LINE" for val in (e["start_x"], e["end_x"])]
        ys = [val * S for e in ents if e["type"] == "LINE" for val in (e["start_y"], e["end_y"])]
        corners = [(x, y) for x in (min(xs), max(xs)) for y in (min(ys), max(ys))]
        best = None
        for rot in (0, 90, 180, 270):
            a = math.radians(rot)
            if (round(-math.sin(a)), round(math.cos(a))) == tuple(v["back"]) and best is None:
                best = rot
        rot = best
        a = math.radians(rot)
        tc = [(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)) for x, y in corners]
        h = v["horizontal"]
        ti, ui = (0, 1) if h else (1, 0)
        t_mid = (min(p[ti] for p in tc) + max(p[ti] for p in tc)) / 2
        u_lo, u_hi = min(p[ui] for p in tc), max(p[ui] for p in tc)
        bs = v["back"][ui]
        dt = v["centre_mm"][0 if h else 1] - t_mid
        back_face = v["back_wall_mm"] - bs * board
        du = back_face - (u_hi if bs > 0 else u_lo)
        pos = (dt, du) if h else (du, dt)
        out.append({"block": name, "ents": ents, "pos": pos, "rot": rot, "sx": 1, "sy": 1, "kind": "vanity"})
        print(f"洗面台の部品: {name} {'横' if h else '縦'} 背中{tuple(v['back'])} 回転{rot}（元の図 間口{want}×奥行き{v['depth_mm']}）")
    return out
