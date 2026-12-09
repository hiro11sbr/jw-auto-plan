"""書き出し（.jww と確認用の画像）（make_plan.py から分けた。11/23）"""
import json
import math
import sys

from pathlib import Path

import cv2
import ezjww
import numpy as np

sys.path[0:0] = [str(p) for p in Path(__file__).resolve().parent.parent.glob("[345]_*")]  # -I drops the script dir
import jp_text  # noqa: E402
from plan_base import INTERIOR_DOORS, block_lines_mm  # noqa: E402,F401
from plan_openings import opening_centre_lines  # noqa: E402,F401


def write_jww(path, walls, offsets, cols, cfg, center, placements=(), lib=None, extras=(), toilets=(), ubs=()):
    S = cfg["layers"]["scale"]
    L = cfg["layers"]
    d = ezjww.new(paper_size=3)
    import jww_env
    jww_env.apply_env(d)  # 環境設定 標準.JWF（色・線幅・線種・レイヤグループ）
    g = d.options["layer_groups"][L["group"]]
    g["name"] = L["group_name"]
    g["scale"] = S
    for i, n in enumerate(L["names"]):
        g["layers"][i]["name"] = n
    msp = d.modelspace()
    cx, cy = center

    def line(p, q, layer, color, style):
        msp.add_line(((p[0] - cx) / S, (p[1] - cy) / S), ((q[0] - cx) / S, (q[1] - cy) / S),
                     jwwattribs={"layer": layer, "pen_color": color, "pen_style": style})

    import line_styles as ls_  # 線の種類ごとの色・線種・レイヤーの指定（仕様の line_styles。書いてなければ今のまま）
    wl, cl, fr = L["wall"], L["center"], L["frame"]
    for w in walls:
        line(w.pt(w.a), w.pt(w.b), *ls_.attr(cfg, "center", cl["layer"], cl["color"], cl["style"]))
    # 石膏ボードなしの仕様（draw_board: false）：寸法・建具はボード12.5の時のまま、石膏ボードの線だけ描かない（user 11/15）
    no_board = not cfg.get("draw_board", True)
    for (p, q), color, lb in offsets:
        if no_board and lb == "石膏ボード面":
            continue
        kind = "outermost" if lb == "外壁面" else "innermost" if lb == "石膏ボード面" else "wall"
        line(p, q, *ls_.attr(cfg, kind, wl["layer"], color, wl["style"]))
    for ex in extras:  # wall returns and 窓台 at windows（5つ目は線の種類。無ければ壁線）
        (p, q), layer, color, style = ex[:4]
        line(p, q, *ls_.attr(cfg, ex[4] if len(ex) > 4 else "wall", layer, color, style))
    h = cfg["column"]["size_mm"] / 2
    col_at = ls_.attr(cfg, "column", wl["layer"], wl["structure_color"], wl["style"])
    for (x, y) in cols:
        c4 = [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
        for i in range(4):
            line(c4[i], c4[(i + 1) % 4], *col_at)
        line(c4[0], c4[2], *col_at)
        line(c4[1], c4[3], *col_at)
    # fittings: one block definition per part used, one reference per opening
    if placements:
        by_name = {v[0]: v[1] for v in (lib or {}).values()}
        # 建具 (windows / doors) sit on a layer of their own, apart from the 柱 and walls: a range
        # selection of a part's base point (a column centre) must not pick the column up too
        # (user 11/12, プラン4 1F; the standard keeps 建具 on layer 5, columns on others)
        fl = L.get("fitting", wl)["layer"]
        if L.get("fitting_as_block", False):
            import copy
            word_of = {pl["block"]: pl["word"] for pl in placements}
            for name in dict.fromkeys(pl["block"] for pl in placements):
                ents = copy.deepcopy(by_name[name])
                ov = ls_.override(cfg, ls_.fitting_kind(word_of[name]))
                for e in ents:
                    e["base"]["layer"] = ov.get("layer", fl)
                    e["base"]["pen_color"] = ov.get("color", e["base"]["pen_color"])
                    e["base"]["pen_style"] = ov.get("style", e["base"]["pen_style"])
                d.add_block(name, ents)
            for pl in placements:
                msp.add_block_ref(pl["block"], ((pl["pos"][0] - cx) / S, (pl["pos"][1] - cy) / S),
                                  scale_x=float(pl["sx"]), scale_y=float(pl["sy"]), rotation=float(pl["rot"]),
                                  jwwattribs={"layer": ls_.override(cfg, ls_.fitting_kind(pl["word"])).get("layer", fl)})
        else:
            # no blocks (グループ化なし, user 11/12): the part's lines and arcs are written out as
            # plain entities, moved / mirrored / rotated into place
            for pl in placements:
                ang = math.radians(pl["rot"])
                ca, sa = math.cos(ang), math.sin(ang)
                sx, sy = pl["sx"], pl["sy"]

                def tr(u, v, pl=pl, ca=ca, sa=sa, sx=sx, sy=sy):
                    u, v = u * S * sx, v * S * sy
                    return (pl["pos"][0] + u * ca - v * sa, pl["pos"][1] + u * sa + v * ca)
                ov = ls_.override(cfg, ls_.fitting_kind(pl["word"]))  # 色・線種を書かなければ部品の線のまま
                for e in by_name[pl["block"]]:
                    if e["base"]["pen_color"] == 6 and pl["word"] in INTERIOR_DOORS:
                        continue  # 室内建具の青（色6）の線は要らない（user 11/13）。水色（色1）だけ
                    at = {"layer": ov.get("layer", fl), "pen_color": ov.get("color", e["base"]["pen_color"]),
                          "pen_style": ov.get("style", e["base"]["pen_style"])}
                    if e["type"] == "LINE":
                        p1, p2 = tr(e["start_x"], e["start_y"]), tr(e["end_x"], e["end_y"])
                        msp.add_line(((p1[0] - cx) / S, (p1[1] - cy) / S), ((p2[0] - cx) / S, (p2[1] - cy) / S),
                                     jwwattribs=at)
                    elif e["type"] == "ARC":
                        c = tr(e["center_x"], e["center_y"])
                        a0, sw = e["start_angle"], e["arc_angle"]  # radians, CCW
                        a1 = a0 + sw
                        # direction of an angle after the mirror and the rotation
                        mv = lambda a: math.atan2(sy * math.sin(a), sx * math.cos(a)) + ang  # noqa: E731
                        n0, n1 = mv(a0), mv(a1)
                        if sx * sy < 0:  # a mirror reverses the sweep: the end becomes the start
                            n0, n1 = n1, n0
                        st = round(math.degrees(n0), 4) % 360.0
                        st = 0.0 if st >= 359.9999 else st
                        swd = round(math.degrees(n1 - n0), 4) % 360.0 or 360.0
                        msp.add_arc(((c[0] - cx) / S, (c[1] - cy) / S), e["radius"] * abs(sx), st, swd, jwwattribs=at)
    # 開口部の中心線：出入りできる開口に、壁と直角に、ドア芯から200ずつ（計400）。建具と同じ色（user 11/15）
    for (p, q), color in opening_centre_lines(placements, lib, S):
        lay_, col_, sty_ = ls_.attr(cfg, "interior_fitting", L.get("fitting", wl)["layer"], color, 1)
        msp.add_line(((p[0] - cx) / S, (p[1] - cy) / S), ((q[0] - cx) / S, (q[1] - cy) / S),
                     jwwattribs={"layer": lay_, "pen_color": col_, "pen_style": sty_})
    # 窓の文字（11/25、ユーザー指示）：各窓の外側に 2 行。呼称（5〜6 桁、読めなかった桁は *）と FL+（わからなければ FL+****）。
    # 窓の記号を読み取れた分（label）は、そのまま入れる。文字の向きは、上が「図面の上」か「図面の左」だけ（絶対に右・下を上にしない）
    if placements and not cfg.get("no_window_text", False):
        import math as _m
        import window_text as wt_
        wtc = cfg.get("window_text", {})
        tsz = float(wtc.get("size_mm", 2.5))               # 用紙上の文字の大きさ（1/50 で実寸 125mm）
        toff = float(wtc.get("offset_mm", 350))            # 壁の線から文字までの距離（実寸）
        tlay = wtc.get("layer", L.get("fitting", wl)["layer"])
        tcol = int(wtc.get("color", 1))
        for pl in placements:
            if pl["kind"] != "window":
                continue
            l1, l2 = wt_.lines_for(pl.get("label"), pl.get("width"), pl.get("sill_mm"))
            ang = _m.radians(pl["rot"])
            ca, sa = _m.cos(ang), _m.sin(ang)
            sx, sy = float(pl["sx"]), float(pl["sy"])
            wd = float(pl.get("width") or 0)
            cxm = pl["pos"][0] + ca * sx * wd / 2          # 窓の中央（モデル mm）
            cym = pl["pos"][1] + sa * sx * wd / 2
            out_x, out_y = -sy * sa, sy * ca               # 外側（ブロックの局所 +y が外側）
            if abs(out_y) >= abs(out_x):                   # 横の壁：文字は左から右へ。上向きが「上」
                angle, ux, uy = 0.0, 0.0, 1.0
                dx, dy = 1.0, 0.0
            else:                                          # 縦の壁：文字の上は、図面の左（90°）。右・下を上にしない（ユーザーの決まり）
                angle, ux, uy, dx, dy = 90.0, -1.0, 0.0, 0.0, 1.0
            toward = out_x * ux + out_y * uy > 0           # 文字の上が外側か
            ls = tsz * 1.3                                 # 行の間隔（用紙 mm）
            # 文字の塊は、上向き（u）に 0〜(ls + tsz)。外側が上なら壁から toff 離れた所から外へ、壁側が上なら壁へ向けて並べる
            off_p = toff / S
            base = off_p if toward else -(off_p + ls + tsz)
            for k, (txt, up) in enumerate(((l2, 0.0), (l1, ls))):   # l2 が壁側（下）、l1 がその上
                ln = len(txt) * tsz * 0.5                  # 半角の幅の見積り（用紙 mm）
                x0 = (cxm - cx) / S - dx * ln / 2 + ux * (base + up)
                y0 = (cym - cy) / S - dy * ln / 2 + uy * (base + up)
                try:
                    msp.add_text(txt, (x0, y0), size_x=tsz, size_y=tsz, angle=angle,
                                 jwwattribs={"layer": tlay, "pen_color": tcol})
                except Exception:
                    pass   # 文字が書けなくても、図面は作る
    # 階段の円（矢印の始点）と文字（UP）：plan_stairs.py が plan_base.CIRCLES・TEXTS に足した物。文字の上は図面の上か左だけ
    try:
        import plan_base as _pb
        for c_ in _pb.CIRCLES:
            msp.add_circle(((c_["center"][0] - cx) / S, (c_["center"][1] - cy) / S), c_["r"] / S,
                           jwwattribs={"layer": c_["layer"], "pen_color": c_["color"], "pen_style": c_["style"]})
        for t_ in _pb.TEXTS:
            ang_ = float(t_["angle"])
            sz_ = t_["size_mm"] / S                          # 文字の大きさ（用紙 mm）
            ln_ = len(t_["text"]) * sz_ * 0.5
            dx_, dy_ = (1.0, 0.0) if ang_ == 0 else (0.0, 1.0)   # 読む向き（0°＝右へ、90°＝上へ）
            msp.add_text(t_["text"], ((t_["pos"][0] - cx) / S - dx_ * ln_ / 2, (t_["pos"][1] - cy) / S - dy_ * ln_ / 2),
                         size_x=sz_, size_y=sz_, angle=ang_, jwwattribs={"layer": t_["layer"], "pen_color": t_["color"]})
    except Exception:
        pass   # 文字・円が描けなくても、図面は作る
    # 便器：検出した向き・位置に置く（user 11/13）。形は cfg["toilet_part"]（部品の json のパス、
    # ROOT から）。"generic" か、ファイルがなければ汎用の形（配布用、11/14）
    if toilets:
        tp = cfg.get("toilet_part", "03_建具部品/TOTO/便器_GG/便器_GG.json")
        tp_path = Path(__file__).resolve().parent.parent.parent / tp
        if tp == "generic" or not tp_path.exists():
            from plan_fixtures import generic_toilet_part  # メーカーの部品から作った汎用の便器（なければ前の簡単な形）
            part = generic_toilet_part() or generic_toilet()
        else:
            part = json.load(open(tp_path, encoding="utf-8"))
        fd_ = cfg["furniture_draw"]
        lay_, col_, sty_ = ls_.attr(cfg, "furniture", fd_["layer"], fd_["color"], fd_["style"])
        at_ = {"layer": lay_, "pen_color": col_, "pen_style": sty_}
        half = part["長さ_mm"] / 2
        for tl in toilets:
            fx, fy = tl["front"]
            ox, oy = tl["tip_mm"][0] - fx * half, tl["tip_mm"][1] - fy * half  # 便器の中心
            rot = math.atan2(fy, fx)

            def T(u, v, ox=ox, oy=oy, fx=fx, fy=fy):
                return (((ox + u * fx - v * fy) - cx) / S, ((oy + u * fy + v * fx) - cy) / S)
            for e in part["entities"]:
                if e["t"] == "L":
                    msp.add_line(T(e["p"][0], e["p"][1]), T(e["p"][2], e["p"][3]), jwwattribs=at_)
                elif e["t"] == "A":
                    st = round(math.degrees(e["a0"] + rot), 4) % 360.0
                    st = 0.0 if st >= 359.9999 else st
                    msp.add_arc(T(*e["c"]), e["r"] / S, st, round(math.degrees(e["sw"]), 4) % 360.0 or 360.0, jwwattribs=at_)
                else:
                    msp.add_circle(T(*e["c"]), e["r"] / S, jwwattribs=at_)
    # UB（ユニットバス）：読み取った向きに部品を置く（家具・設備のレイヤー、user 11/16）
    if ubs:
        fd_ = cfg["furniture_draw"]
        for ub in ubs:
            if ub.get("centre"):
                (p, q) = ub["centre"]
                lay_, col_, sty_ = ls_.attr(cfg, "furniture", fd_["layer"], fd_["color"], 1)
                msp.add_line(((p[0] - cx) / S, (p[1] - cy) / S), ((q[0] - cx) / S, (q[1] - cy) / S),
                             jwwattribs={"layer": lay_, "pen_color": col_, "pen_style": sty_})
            ang = math.radians(ub["rot"])
            ca, sa = math.cos(ang), math.sin(ang)
            sx, sy = ub["sx"], ub["sy"]

            def tu(u, v, ub=ub, ca=ca, sa=sa, sx=sx, sy=sy):
                u, v = u * S * sx, v * S * sy
                return ((ub["pos"][0] + u * ca - v * sa - cx) / S, (ub["pos"][1] + u * sa + v * ca - cy) / S)
            for e in ub["ents"]:
                lay_, col_, sty_ = ls_.attr(cfg, "furniture", fd_["layer"], fd_["color"], e["base"].get("pen_style", 1))
                at = {"layer": lay_, "pen_color": col_, "pen_style": sty_}
                if e["type"] == "LINE":
                    msp.add_line(tu(e["start_x"], e["start_y"]), tu(e["end_x"], e["end_y"]), jwwattribs=at)
                elif e["type"] == "CIRCLE":
                    msp.add_circle(tu(e["center_x"], e["center_y"]), e["radius"], jwwattribs=at)
                elif e["type"] == "ARC":
                    a0, sw = e["start_angle"], e["arc_angle"]
                    fl_ = e.get("flatness", 1.0) or 1.0
                    if abs(fl_ - 1.0) > 1e-6:  # 楕円の弧：点を結んだ線で描く
                        tl = e.get("tilt_angle", 0.0) or 0.0
                        n = max(8, int(abs(sw) * 20))
                        pts = []
                        for j in range(n + 1):
                            t = a0 + sw * j / n
                            ux, uy = e["radius"] * math.cos(t), e["radius"] * fl_ * math.sin(t)
                            pts.append(tu(e["center_x"] + ux * math.cos(tl) - uy * math.sin(tl),
                                          e["center_y"] + ux * math.sin(tl) + uy * math.cos(tl)))
                        for p, q in zip(pts, pts[1:]):
                            msp.add_line(p, q, jwwattribs=at)
                        continue
                    mv = lambda a, sx=sx, sy=sy, ang=ang: math.atan2(sy * math.sin(a), sx * math.cos(a)) + ang  # noqa: E731
                    n0, n1 = mv(a0), mv(a0 + sw)
                    if sx * sy < 0:
                        n0, n1 = n1, n0
                    st = round(math.degrees(n0), 4) % 360.0
                    st = 0.0 if st >= 359.9999 else st
                    swd = round(math.degrees(n1 - n0), 4) % 360.0 or 360.0
                    msp.add_arc(tu(e["center_x"], e["center_y"]), e["radius"], st, swd, jwwattribs=at)
    # print alignment marks (paper mm)
    pm = cfg["print_marks_mm"]

    def pline(p, q):
        msp.add_line(p, q, jwwattribs={"layer": fr["layer"], "pen_color": fr["color"], "pen_style": fr["style"]})

    for X, Y in pm["l_corners"]:
        for sx in (1, -1):
            for sy in (1, -1):
                pline((sx * X, sy * Y), (sx * (X - pm["arm"]), sy * Y))
                pline((sx * X, sy * Y), (sx * X, sy * (Y - pm["arm"])))
    W, H = pm["outline"]
    pts = [(-W, -H), (W, -H), (W, H), (-W, H)]
    for i in range(4):
        pline(pts[i], pts[(i + 1) % 4])
    d.saveas(path)


def generic_toilet(length=736.0, width=386.0):
    """汎用の便器（メーカーなし）：便器の中心が原点、前（とがった側）が +x。後ろにタンク、前にだ円の便座"""
    hl, hw = length / 2, width / 2
    tank = 180.0
    ents = []
    pts = [(-hl, -hw), (-hl + tank, -hw), (-hl + tank, hw), (-hl, hw)]
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        ents.append({"t": "L", "p": [a[0], a[1], b[0], b[1]]})
    a_, b_ = (length - tank) / 2 + 2, hw - 15  # だ円（タンクの前から先端まで）
    c0 = -hl + tank - 2 + a_
    n = 40
    for k in range(n):
        t0, t1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        ents.append({"t": "L", "p": [c0 + a_ * math.cos(t0), b_ * math.sin(t0), c0 + a_ * math.cos(t1), b_ * math.sin(t1)]})
    return {"名前": "汎用の便器", "長さ_mm": length, "幅_mm": width, "基準": "便器の中心", "前": "+x", "entities": ents}


def draw_fittings(img_path, det, offsets, placements, skipped, lib, cfg, out, title, extras=(), cols=None):
    cols = cols or {}
    k = det["mm_per_px"]
    x0, y0 = det["origin_px"]
    bgr = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.addWeighted(bgr, 0.4, np.full_like(bgr, 255), 0.6, 0)

    def px(p):
        return int(round(p[0] / k + x0)), int(round(y0 - p[1] / k))

    for (p, q), color, _ in offsets:
        cv2.line(img, px(p), px(q), (160, 90, 160) if color == 5 else (90, 90, 90), 1, cv2.LINE_AA)
    for (p, q), _l, color, _s, *_k in extras:
        cv2.line(img, px(p), px(q), (160, 90, 160) if color == 5 else (0, 140, 0) if color == 3 else (90, 90, 90),
                 1, cv2.LINE_AA)
    h = cfg["column"]["size_mm"] / 2
    for (x, y), _why in cols.items():
        cv2.rectangle(img, px((x - h, y - h)), px((x + h, y + h)), (0, 0, 0), 1)
    by_name = {v[0]: v[1] for v in lib.values()}
    names = []
    # 窓の記号を読めた窓が1つも無い図（記号の無い元）では、「読めず」の注記を出さない
    any_label = any(p_.get("label") for p_ in placements if p_["kind"] == "window")
    for pl in placements:
        for p, q in block_lines_mm(by_name[pl["block"]], pl, cfg["layers"]["scale"]):
            cv2.line(img, px(p), px(q), (200, 0, 160), 1, cv2.LINE_AA)
        cv2.circle(img, px(pl["pos"]), 3, (0, 0, 220), -1)
        # part name (kind + catalogue width); windows whose code was not read are flagged
        short = pl["block"].split("_", 2)[2].replace("_W", " ")
        if pl["kind"] == "window" and not pl.get("label") and any_label:
            short += "（記号読めず）"
        x, y = px(pl["pos"])
        names.append((short, (x + 4, y + 4), (160, 60, 0), 13))
    img = jp_text.put(img, names)
    for o in skipped:
        p0, p1, c = o["px"]
        c = int(round(c))
        if o["horizontal"]:
            cv2.rectangle(img, (p0, c - 8), (p1, c + 8), (0, 160, 230), 2)
        else:
            cv2.rectangle(img, (c - 8, p0), (c + 8, p1), (0, 160, 230), 2)
    img = jp_text.legend(img, title, [((200, 0, 160), "置いた建具（部品集のブロック）"),
                                     ((0, 0, 220), "ブロックの基準点（左の柱の中心）"),
                                     ((0, 140, 0), "窓台・腰壁の笠木"),
                                     ((0, 0, 0), "柱（建具には被せない）"),
                                     ((160, 60, 0), "部品名と幅（窓は図面の記号から種類を判定）"),
                                     ((0, 160, 230), "部品がまだない建具")])
    cv2.imencode(".png", img)[1].tofile(out)


def draw_check(img_path, det, walls, offsets, cols, defaults, out, title):
    k = det["mm_per_px"]
    x0, y0 = det["origin_px"]
    bgr = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.addWeighted(bgr, 0.45, np.full_like(bgr, 255), 0.55, 0)

    def px(p):
        return int(round(p[0] / k + x0)), int(round(y0 - p[1] / k))

    for (p, q), color, _ in offsets:
        cv2.line(img, px(p), px(q), (160, 90, 160) if color == 5 else (90, 90, 90), 1, cv2.LINE_AA)
    for w in walls:
        cv2.line(img, px(w.pt(w.a)), px(w.pt(w.b)), (200, 80, 0) if w.ext else (0, 150, 0), 2, cv2.LINE_AA)
    h = 52.5
    for (x, y), why in cols.items():
        a, b = px((x - h, y - h)), px((x + h, y + h))
        cv2.rectangle(img, a, b, (0, 0, 0) if why != "pitch" else (0, 0, 200), 2)
        cv2.line(img, a, b, (0, 0, 0), 1)
        cv2.line(img, (a[0], b[1]), (b[0], a[1]), (0, 0, 0), 1)
    for p in defaults:
        cv2.circle(img, px(p), 12, (255, 0, 255), 2)
    legend = [((200, 80, 0), "外壁の壁芯"), ((0, 150, 0), "内壁の壁芯"),
              ((90, 90, 90), "躯体・下地の線（線色1）"), ((160, 90, 160), "仕上げの線（線色5）"),
              ((0, 0, 0), "柱（端部・L字・T字・十字）"), ((0, 0, 200), "柱（1820刻み）"),
              ((255, 0, 255), "余りを既定側に置いた区間（要確認）")]
    img = jp_text.legend(img, title, legend)
    cv2.imencode(".png", img)[1].tofile(out)
