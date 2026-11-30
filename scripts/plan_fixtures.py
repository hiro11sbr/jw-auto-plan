"""住設（ユニットバス・キッチン・洗面台）の置き方（make_plan.py から分けた。11/23）"""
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


# ---------------------------------------------------------------- output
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
    lib_p = Path(__file__).resolve().parent.parent / up.get("library", "").replace("\\", "/") if up.get("library") else None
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
            continue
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
    lib_p = Path(__file__).resolve().parent.parent / kp.get("library", "").replace("\\", "/") if kp.get("library") else None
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
                print(f"キッチン（ペニンシュラ）：部品がない。I型の部品は使わないので置かない")
                return None
            n = min(cand)[1]
            return n, blocks[n], pn.get("stove", [-1, 0]), pn.get("back", [0, 1])
        n = kp.get("block")
        if n in blocks:
            return n, blocks[n], kp.get("stove", [-1, 0]), kp.get("back", [0, 1])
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
    lib_p = Path(__file__).resolve().parent.parent / vp.get("library", "").replace("\\", "/") if vp.get("library") else None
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
