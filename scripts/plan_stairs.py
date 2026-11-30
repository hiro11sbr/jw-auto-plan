"""階段を 1/50 の図面に出す（11/25、ユーザー指示：階段を 1/100 の作り方から学習して平面図に出力）。

1/100 の編集画面（scripts/editor.html の drawStair）が階段を描く決まりを、そのまま写した物。
入力：plan_to_jww.py が <階>_階段.json に書く {"stairs": [...], "walls": [...]}（plan-interchange の階段と壁）。
  階段＝マス（910 角）の並び。まっすぐ（段数 1〜4。len があれば奥行き自由）・踊り場・廻り 2 段・廻り 3 段。
  線：入口の線・段鼻・幅方向の両端（壁があれば壁の面が線なので描かない）・曲がる所の扇の斜線、
      手すり（マスごとに 左・右・両側。基準の線から 30 と 65 の 2 本）、矢印（始点に○・先に矢じり）、UP の文字。
  壁の中・上の段の下に隠れる線は描かない（1/100 と同じ）。
出力：make_plan の extras と同じ形の線 ((p, q), layer, color, style, kind)（モデル mm）。
  文字（UP）・円（矢印の始点）は plan_base.TEXTS・plan_base.CIRCLES に足す（plan_output.write_jww が描く）。
文字の向きは、上が図面の上（0°）か左（90°）だけ（ユーザーの決まり）。"""
import json
import math
from pathlib import Path

G = 910.0
P4 = 227.5
END_EXT = 65.0
T = {"exterior": (65, 95), "interior": (65, 65), "koshikabe": (65, 65), "sagari": (65, 65), "opening": (0, 0), "kamachi": (65, 65)}
WALL_KINDS = ("exterior", "interior", "koshikabe")


# ---------------------------------------------------------------- 壁の帯（editor.html の wallPoly・cornerPoly と同じ）
def _band(w):
    inn, out = T.get(w["kind"], T["interior"])
    left, right = inn, out
    if w["kind"] == "exterior":
        left, right = (out, inn) if w.get("outside") == "left" else (inn, out)
    return left, right


def _touches_black(walls, p):
    for v in walls:
        if v["kind"] not in ("exterior", "interior"):
            continue
        (x1, y1), (x2, y2) = v["p1"], v["p2"]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy or 1.0
        t = ((p[0] - x1) * dx + (p[1] - y1) * dy) / l2
        if -1e-6 <= t <= 1 + 1e-6 and abs((p[0] - x1) * dy - (p[1] - y1) * dx) / math.sqrt(l2) < 0.5:
            return True
    return False


def wall_poly(w, walls):
    (x1, y1), (x2, y2) = w["p1"], w["p2"]
    L = math.hypot(x2 - x1, y2 - y1) or 1.0
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    nx, ny = -uy, ux
    left, right = _band(w)
    e1 = e2 = END_EXT
    if w["kind"] == "koshikabe":
        if _touches_black(walls, w["p1"]):
            e1 = -65
        if _touches_black(walls, w["p2"]):
            e2 = -65
    a = (x1 - ux * e1, y1 - uy * e1)
    b = (x2 + ux * e2, y2 + uy * e2)
    return [(a[0] + nx * left, a[1] + ny * left), (b[0] + nx * left, b[1] + ny * left),
            (b[0] - nx * right, b[1] - ny * right), (a[0] - nx * right, a[1] - ny * right)]


def corner_polys(walls):
    def geo(w):
        L = math.hypot(w["p2"][0] - w["p1"][0], w["p2"][1] - w["p1"][1]) or 1.0
        u = ((w["p2"][0] - w["p1"][0]) / L, (w["p2"][1] - w["p1"][1]) / L)
        l, r = _band(w)
        return {"p": w["p1"], "u": u, "n": (-u[1], u[0]), "l": l, "r": r}

    def corner(A, B):
        a, b = geo(A), geo(B)
        cr = a["u"][0] * b["u"][1] - a["u"][1] * b["u"][0]
        if abs(cr) < 1e-6:
            return None
        line = lambda g, off: ((g["p"][0] + g["n"][0] * off, g["p"][1] + g["n"][1] * off), g["u"])

        def hit(l1, l2):
            t = ((l2[0][0] - l1[0][0]) * l2[1][1] - (l2[0][1] - l1[0][1]) * l2[1][0]) / (l1[1][0] * l2[1][1] - l1[1][1] * l2[1][0])
            return (l1[0][0] + l1[1][0] * t, l1[0][1] + l1[1][1] * t)
        AL, AR, BL, BR = line(a, a["l"]), line(a, -a["r"]), line(b, b["l"]), line(b, -b["r"])
        return [hit(AL, BL), hit(AL, BR), hit(AR, BR), hit(AR, BL)]
    ends = {}
    key = lambda q: (round(q[0] * 2), round(q[1] * 2))
    for w in walls:
        if w["kind"] == "exterior":
            for e in (w["p1"], w["p2"]):
                ends.setdefault(key(e), []).append(w)
    out = []
    for ws in ends.values():
        if len(ws) == 2 and ws[0] is not ws[1]:
            cp = corner(ws[0], ws[1])
            if cp:
                out.append(cp)
    return out


# ---------------------------------------------------------------- 線を、四角・多角形の外へ切る（clipSeg・clipSegPolys）
def _remain(a, b, iv):
    iv.sort()
    out, cur = [], 0.0
    for t0, t1 in iv:
        if t0 > cur:
            out.append((cur, t0))
        cur = max(cur, t1)
    if cur < 1:
        out.append((cur, 1.0))
    res = []
    for t0, t1 in out:
        p = (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0)
        q = (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)
        if math.hypot(q[0] - p[0], q[1] - p[1]) > 0.5:
            res.append((p, q))
    return res


def clip_seg(a, b, rects):
    iv = []
    for R in rects:
        t0, t1, ok = 0.0, 1.0, True
        for ax in (0, 1):
            d = b[ax] - a[ax]
            lo, hi = R[ax], R[ax + 2]
            if abs(d) < 1e-9:
                if a[ax] <= lo or a[ax] >= hi:
                    ok = False
                    break
                continue
            ta, tb = (lo - a[ax]) / d, (hi - a[ax]) / d
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
        if ok and t0 < t1:
            iv.append((t0, t1))
    return _remain(a, b, iv)


def clip_seg_polys(a, b, polys, ins=1.0):
    iv = []
    for P in polys:
        area = sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
        sgn = 1 if area >= 0 else -1
        t0, t1, ok = 0.0, 1.0, True
        for i in range(len(P)):
            c, d = P[i], P[(i + 1) % len(P)]
            ex, ey = d[0] - c[0], d[1] - c[1]
            l = math.hypot(ex, ey) or 1.0
            nx, ny = -ey / l * sgn, ex / l * sgn
            f0 = (a[0] - c[0]) * nx + (a[1] - c[1]) * ny - ins
            f1 = (b[0] - c[0]) * nx + (b[1] - c[1]) * ny - ins
            if f0 <= 0 and f1 <= 0:
                ok = False
                break
            if f0 > 0 and f1 > 0:
                continue
            t = f0 / (f0 - f1)
            if f0 <= 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
        if ok and t0 < t1:
            iv.append((t0, t1))
    return _remain(a, b, iv)


# ---------------------------------------------------------------- マスの形（cellBox・cellDirs・wallOnEdge・cellRect）
def _sign(v):
    return (v > 0) - (v < 0)


def cell_depth(c):
    return c["len"] if c.get("kind") == "straight" and c.get("len") else G


def _w5(c):
    """910×1820 の回り 5 段（winder5・side あり）か"""
    return c.get("kind") == "winder5" and bool(c.get("side"))


def _step_td(steps):
    """まっすぐ（len なし）の 1 段の踏面：227.5。ただし 5 段は 1 マスに収める（910÷5）"""
    return min(P4, G / (steps or 1))


def cell_box(c, din):
    if _w5(c):   # 幅 2 マス×奥行き 1 マス（at は入る側のマスの角、side の方にもう 1 マス）
        s = c["side"]
        x = c["at"][0] + min(0, s[0] * G)
        y = c["at"][1] + min(0, s[1] * G)
        return [x, y, G, 2 * G] if din[0] else [x, y, 2 * G, G]
    dep = cell_depth(c)
    return [c["at"][0], c["at"][1], dep if din[0] else G, G if din[0] else dep]


def cell_dirs(st):
    c = st["cells"]
    n = len(c)
    d = lambda a, b: (tuple(a["out"]) if a.get("kind") == "winder5" and a.get("out") else (_sign(b["at"][0] - a["at"][0]), _sign(b["at"][1] - a["at"][1])))
    out = []
    for i in range(n):
        din = d(c[i - 1], c[i]) if i > 0 else (tuple(c[0]["dir"]) if c[0].get("dir") else (d(c[0], c[1]) if n > 1 else (0, 1)))
        dout = d(c[i], c[i + 1]) if i < n - 1 else (tuple(c[i]["out"]) if c[i].get("out") else din)
        out.append((tuple(din), tuple(dout)))
    return out


def wall_on_edge(walls, a, b, part=False):
    ax = 1 if abs(a[0] - b[0]) < 0.5 else 0
    k = 1 - ax
    c = a[k]
    lo0, hi0 = min(a[ax], b[ax]), max(a[ax], b[ax])
    iv = []
    for w in walls:
        if w["kind"] not in WALL_KINDS:
            continue
        if abs(w["p1"][k] - c) > 0.5 or abs(w["p2"][k] - c) > 0.5:
            continue
        lo = max(lo0, min(w["p1"][ax], w["p2"][ax]))
        hi = min(hi0, max(w["p1"][ax], w["p2"][ax]))
        if hi - lo > 1:
            iv.append((lo, hi))
    if part:
        return len(iv) > 0
    iv.sort()
    cur = lo0
    for lo, hi in iv:
        if lo > cur + 0.5:
            return False
        cur = max(cur, hi)
    return cur >= hi0 - 0.5


def cell_rect(walls, cell, din, dout):
    x0, y0 = cell["at"]
    bb = cell_box(cell, din)
    x1, y1 = x0 + bb[2], y0 + bb[3]
    r = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
    open_ = {(-din[0], -din[1]), tuple(dout)}
    for k, side, a, b in (("x0", (-1, 0), (x0, y0), (x0, y1)), ("x1", (1, 0), (x1, y0), (x1, y1)),
                          ("y0", (0, -1), (x0, y0), (x1, y0)), ("y1", (0, 1), (x0, y1), (x1, y1))):
        if side in open_:
            continue
        sg = 1 if k.endswith("0") else -1
        r[k] += sg * 65 if wall_on_edge(walls, a, b) else -sg * 65
    return r


# ---------------------------------------------------------------- 1 つの階段の線（drawStair）
def stair_geometry(st, walls):
    """線 [(p, q)]・矢印の折れ線・円（中心, 半径）・UP の文字を返す"""
    lines = []
    cells = st["cells"]
    nC = len(cells)
    dirs = cell_dirs(st)
    rects = [cell_rect(walls, c, dirs[i][0], dirs[i][1]) for i, c in enumerate(cells)]
    wall_polys = [wall_poly(w, walls) for w in walls if w["kind"] in WALL_KINDS] + corner_polys(walls)
    hide = []

    def L(a, b, face=False):
        for p0, q0 in clip_seg(a, b, hide):
            for p, q in clip_seg_polys(p0, q0, wall_polys, -1.0 if face else 1.0):
                if math.hypot(q[0] - p[0], q[1] - p[1]) >= 5:   # 壁の面に残る 5mm 未満の切れ端は描かない
                    lines.append((p, q))

    def across(r, din, at):   # 通り道に直角な線（段鼻）。at は入る辺からの距離
        if din[0]:
            x = r["x0"] + at if din[0] > 0 else r["x1"] - at
            L((x, r["y0"]), (x, r["y1"]))
        else:
            y = r["y0"] + at if din[1] > 0 else r["y1"] - at
            L((r["x0"], y), (r["x1"], y))
    for i, c in enumerate(cells):
        din, dout = dirs[i]
        r = rects[i]
        bb = cell_box(c, din)
        qx0, qy0 = c["at"]
        hide = []
        for j in range(i + 1, nC):
            q = rects[j]
            if min(r["x1"], q["x1"]) - max(r["x0"], q["x0"]) > 1 and min(r["y1"], q["y1"]) - max(r["y0"], q["y0"]) > 1:
                hide.append((q["x0"] + 6, q["y0"] + 6, q["x1"] - 6, q["y1"] - 6))
        across(r, din, 0)
        is_last = i == nC - 1
        stop = (c["len"] if c.get("len") else (c.get("steps", 0) * _step_td(c.get("steps")) if is_last else G)) if c["kind"] == "straight" else G
        is_turn = din != dout
        open_s = {(-din[0], -din[1]), tuple(dout)}
        ws = {"x0": (-1, 0) not in open_s and wall_on_edge(walls, (qx0, qy0), (qx0, qy0 + bb[3])),
              "x1": (1, 0) not in open_s and wall_on_edge(walls, (qx0 + bb[2], qy0), (qx0 + bb[2], qy0 + bb[3])),
              "y0": (0, -1) not in open_s and wall_on_edge(walls, (qx0, qy0), (qx0 + bb[2], qy0)),
              "y1": (0, 1) not in open_s and wall_on_edge(walls, (qx0, qy0 + bb[3]), (qx0 + bb[2], qy0 + bb[3]))}
        rr = dict(r)
        if c["kind"] == "straight":
            if din[0] > 0:
                rr["x1"] = min(rr["x1"], r["x0"] + stop)
            if din[0] < 0:
                rr["x0"] = max(rr["x0"], r["x1"] - stop)
            if din[1] > 0:
                rr["y1"] = min(rr["y1"], r["y0"] + stop)
            if din[1] < 0:
                rr["y0"] = max(rr["y0"], r["y1"] - stop)
        sides = {}
        for dv in ((din, dout) if is_turn else (din,)):
            for v in ((-dv[1], dv[0]), (dv[1], -dv[0])):
                if v not in open_s:
                    sides[v] = v
        for v in sides.values():
            k = "x1" if v[0] > 0 else "x0" if v[0] < 0 else "y1" if v[1] > 0 else "y0"
            if ws[k]:
                continue
            if k == "x0":
                L((rr["x0"], rr["y0"]), (rr["x0"], rr["y1"]), True)
            elif k == "x1":
                L((rr["x1"], rr["y0"]), (rr["x1"], rr["y1"]), True)
            elif k == "y0":
                L((rr["x0"], rr["y0"]), (rr["x1"], rr["y0"]), True)
            else:
                L((rr["x0"], rr["y1"]), (rr["x1"], rr["y1"]), True)
        if c["kind"] == "straight":
            td = c["len"] / (c.get("steps") or 1) if c.get("len") else _step_td(c.get("steps"))
            for k in range(1, int(c.get("steps") or 0) + 1):
                across(r, din, k * td)
            continue
        if _w5(c):   # 5 段の回り：扇は 1 つ。中心は入る辺の真ん中（グリッドの交点）で、180° を 5 等分（36° ずつ）
            bx = cell_box(c, din)
            if din[0]:
                C0 = (bx[0] + (0 if din[0] > 0 else bx[2]), bx[1] + bx[3] / 2)
                fx = r["x1"] if din[0] > 0 else r["x0"]
                L((fx, r["y0"]), (fx, r["y1"]))
            else:
                C0 = (bx[0] + bx[2] / 2, bx[1] + (0 if din[1] > 0 else bx[3]))
                fy = r["y1"] if din[1] > 0 else r["y0"]
                L((r["x0"], fy), (r["x1"], fy))
            A0 = (-c["side"][0], -c["side"][1])
            for k in range(1, 5):
                t = math.pi * k / 5
                dx = A0[0] * math.cos(t) + din[0] * math.sin(t)
                dy = A0[1] * math.cos(t) + din[1] * math.sin(t)
                tx = (r["x1"] - C0[0]) / dx if dx > 1e-9 else (r["x0"] - C0[0]) / dx if dx < -1e-9 else math.inf
                ty = (r["y1"] - C0[1]) / dy if dy > 1e-9 else (r["y0"] - C0[1]) / dy if dy < -1e-9 else math.inf
                tt = min(tx, ty)
                L(C0, (C0[0] + dx * tt, C0[1] + dy * tt))
            continue
        if not is_turn:
            across(r, din, G)   # 曲がらない踊り場：出る辺だけ
            continue
        # 曲がる所：入る辺と出る辺の交わる角（グリッドの交点）に斜線を集める
        x0, y0 = c["at"]
        cx = x0 + G if dout[0] > 0 else x0 if dout[0] < 0 else (x0 if din[0] > 0 else x0 + G)
        cy = y0 + G if dout[1] > 0 else y0 if dout[1] < 0 else (y0 if din[1] > 0 else y0 + G)
        corner = (cx, cy)
        if dout[0]:
            L(corner, (cx, r["y1"] if din[1] > 0 else r["y0"]))
        else:
            L(corner, (r["x1"] if din[0] > 0 else r["x0"], cy))
        n = 3 if c["kind"] == "winder3" else 2 if c["kind"] == "winder2" else 1
        uu = (-dout[0], 0) if dout[0] else (0, -dout[1])
        vv = (din[0], 0) if din[0] else (0, din[1])
        for k in range(1, n):
            t = (math.pi / 2) * k / n
            dx = uu[0] * math.cos(t) + vv[0] * math.sin(t)
            dy = uu[1] * math.cos(t) + vv[1] * math.sin(t)
            tx = (r["x1"] - cx) / dx if dx > 1e-9 else (r["x0"] - cx) / dx if dx < -1e-9 else math.inf
            ty = (r["y1"] - cy) / dy if dy > 1e-9 else (r["y0"] - cy) / dy if dy < -1e-9 else math.inf
            tt = min(tx, ty)
            L(corner, (cx + dx * tt, cy + dy * tt))
    hide = []
    # 手すり
    nrm = lambda v, side: (-v[1], v[0]) if side == "left" else (v[1], -v[0])

    def rail_of(c):
        return c.get("rail") if c.get("rail") is not None else st.get("rail")

    def edge_off(i, v):
        bx = cell_box(cells[i], dirs[i][0])
        r = rects[i]
        nom = bx[0] + bx[2] if v[0] > 0 else bx[0] if v[0] < 0 else bx[1] + bx[3] if v[1] > 0 else bx[1]
        rc = r["x1"] if v[0] > 0 else r["x0"] if v[0] < 0 else r["y1"] if v[1] > 0 else r["y0"]
        return (rc - nom) * (v[0] + v[1])

    def rail_segs(i, side):
        c = cells[i]
        din, dout = dirs[i]
        bx = cell_box(c, din)
        Cc = (bx[0] + bx[2] / 2, bx[1] + bx[3] / 2)
        dep = cell_depth(c)
        is_turn = din != dout
        Ein = (Cc[0] - din[0] * dep / 2, Cc[1] - din[1] * dep / 2)
        nd = nrm(din, side)
        offA = edge_off(i, nd)
        A = G / 2 + offA
        Pin = (Ein[0] + nd[0] * A, Ein[1] + nd[1] * A)
        if _w5(c):   # 5 段の回り：外側は枠の外周を U 字に。内側は扇の中心の一点だけなので線はない
            P = c["side"]
            r = rects[i]
            ax = 0 if din[0] else 1
            px = 1 - ax
            lo_k, hi_k = (("y0", "y1") if ax else ("x0", "x1"))
            eC = r[lo_k] if din[ax] > 0 else r[hi_k]
            fC = r[hi_k] if din[ax] > 0 else r[lo_k]
            if nd == (-P[0], -P[1]):
                lo = r["y0"] if px else r["x0"]
                hi = r["y1"] if px else r["x1"]

                def pt(a_, p_):
                    q = [0, 0]
                    q[ax] = a_
                    q[px] = p_
                    return tuple(q)
                s1, s2 = (lo, hi) if P[px] > 0 else (hi, lo)
                A1, A2, A3, A4 = pt(eC, s1), pt(fC, s1), pt(fC, s2), pt(eC, s2)
                return [{"a": A1, "b": A2, "d": din, "off": edge_off(i, (-P[0], -P[1])), "cell": i},
                        {"a": A2, "b": A3, "d": tuple(P), "off": edge_off(i, din), "cell": i},
                        {"a": A3, "b": A4, "d": (-din[0], -din[1]), "off": edge_off(i, tuple(P)), "cell": i}]
            return []
        if not is_turn:
            ex = (c["len"] if c.get("len") else (c.get("steps", 0) * _step_td(c.get("steps")) if i == nC - 1 else G)) if c["kind"] == "straight" else G
            return [{"a": Pin, "b": (Pin[0] + din[0] * ex, Pin[1] + din[1] * ex), "d": din, "off": offA, "cell": i}]
        nd2 = nrm(dout, side)
        if nd2 == (-din[0], -din[1]):
            return []   # 曲がる内側（入隅）：このマスに線はない
        offB = edge_off(i, nd2)
        B2 = G / 2 + offB
        K = (Cc[0] + nd[0] * A + nd2[0] * B2, Cc[1] + nd[1] * A + nd2[1] * B2)
        Eout = (Cc[0] + dout[0] * G / 2, Cc[1] + dout[1] * G / 2)
        return [{"a": Pin, "b": K, "d": din, "off": offA, "cell": i},
                {"a": K, "b": (Eout[0] + nd2[0] * B2, Eout[1] + nd2[1] * B2), "d": dout, "off": offB, "cell": i}]

    def draw_offset(pts, o, side):
        seg = []
        for k in range(len(pts) - 1):
            dx, dy = pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]
            l = math.hypot(dx, dy)
            if l > 0.5:
                seg.append({"a": pts[k], "b": pts[k + 1], "t": (dx / l, dy / l)})
        if not seg:
            return
        inw = (lambda t: (t[1], -t[0])) if side == "left" else (lambda t: (-t[1], t[0]))
        V = [(seg[0]["a"][0] + inw(seg[0]["t"])[0] * o, seg[0]["a"][1] + inw(seg[0]["t"])[1] * o)]
        for k in range(len(seg) - 1):
            na, nb = inw(seg[k]["t"]), inw(seg[k + 1]["t"])
            den = 1 + na[0] * nb[0] + na[1] * nb[1]
            P = seg[k]["b"]
            V.append((P[0] + (na[0] + nb[0]) * o / den, P[1] + (na[1] + nb[1]) * o / den))
        le = seg[-1]
        ne = inw(le["t"])
        V.append((le["b"][0] + ne[0] * o, le["b"][1] + ne[1] * o))
        for k in range(len(V) - 1):
            L(V[k], V[k + 1], True)
    for side in ("left", "right"):
        runs, run = [], None
        for i, c in enumerate(cells):
            rv = rail_of(c)
            if rv == side or rv == "both":
                run = (run or []) + [i]
            else:
                if run:
                    runs.append(run)
                run = None
        if run:
            runs.append(run)
        for idx in runs:
            segs = [s for i in idx for s in rail_segs(i, side)]
            if not segs:
                continue
            cur = [segs[0]["a"], segs[0]["b"]]
            A = segs[0]

            def flush(cur=cur):
                if len(cur) > 1:
                    for o in (30, 65):
                        draw_offset(cur, o, side)
            for k in range(1, len(segs)):
                B2 = segs[k]
                cr = A["d"][0] * B2["d"][1] - A["d"][1] * B2["d"][0]
                if abs(cr) < 1e-6:
                    dist = abs(A["d"][0] * (B2["a"][1] - A["a"][1]) - A["d"][1] * (B2["a"][0] - A["a"][0]))
                    if dist < 0.5 and A["d"][0] * B2["d"][0] + A["d"][1] * B2["d"][1] > 0:
                        cur[-1] = B2["b"]
                        A = {**A, "b": B2["b"]}
                    else:
                        flush(cur)
                        cur = [B2["a"], B2["b"]]
                        A = B2
                else:
                    t = ((B2["a"][0] - A["a"][0]) * B2["d"][1] - (B2["a"][1] - A["a"][1]) * B2["d"][0]) / cr
                    K = (A["a"][0] + A["d"][0] * t, A["a"][1] + A["d"][1] * t)
                    ext = [(u, v) for u, v in ((cur[-1], K), (K, B2["a"])) if math.hypot(v[0] - u[0], v[1] - u[1]) > 1]
                    blocked = False
                    for u, v in ext:
                        L0 = math.hypot(v[0] - u[0], v[1] - u[1])
                        kept = sum(math.hypot(n[0] - m[0], n[1] - m[1]) for m, n in clip_seg_polys(u, v, wall_polys))
                        if kept < L0 - 1:
                            blocked = True
                    if B2["cell"] == A["cell"] or not blocked:
                        cur[-1] = K
                        cur.append(B2["b"])
                    else:
                        flush(cur)
                        cur = [B2["a"], B2["b"]]
                    A = B2
            flush(cur)
    # 矢印：上がり始めの線の真ん中から、曲がるマスの中心を通り、最後の段鼻まで。始点に○、矢じりは開いた 2 本線
    pts = []
    c0, d0 = cells[0], dirs[0][0]
    mid = lambda i: (cell_box(cells[i], dirs[i][0])[0] + cell_box(cells[i], dirs[i][0])[2] / 2,
                     cell_box(cells[i], dirs[i][0])[1] + cell_box(cells[i], dirs[i][0])[3] / 2)
    m0 = mid(0)
    dep0 = cell_depth(c0)
    pts.append((m0[0] - d0[0] * dep0 / 2, m0[1] - d0[1] * dep0 / 2))
    for i, c in enumerate(cells):
        din, dout = dirs[i]
        if din != dout:
            if _w5(c):   # 5 段の回り：矢印は、入る側のマスの中心→出る側のマスの中心と通る
                bx = cell_box(c, din)
                C0 = ((bx[0] + (0 if din[0] > 0 else bx[2]), bx[1] + bx[3] / 2) if din[0]
                      else (bx[0] + bx[2] / 2, bx[1] + (0 if din[1] > 0 else bx[3])))
                pts.append((C0[0] + (din[0] - c["side"][0]) * G / 2, C0[1] + (din[1] - c["side"][1]) * G / 2))
                pts.append((C0[0] + (din[0] + c["side"][0]) * G / 2, C0[1] + (din[1] + c["side"][1]) * G / 2))
            else:
                pts.append(mid(i))
    last = cells[-1]
    dl = dirs[-1][1]
    ml = mid(nC - 1)
    end_at = G / 2
    if last["kind"] == "straight":
        end_at = last["len"] / 2 if last.get("len") else last.get("steps", 0) * _step_td(last.get("steps")) - G / 2
    if _w5(last):   # 最後が 5 段の回り：先端は出る辺の真ん中
        din_l = dirs[-1][0]
        bx = cell_box(last, din_l)
        C0 = ((bx[0] + (0 if din_l[0] > 0 else bx[2]), bx[1] + bx[3] / 2) if din_l[0]
              else (bx[0] + bx[2] / 2, bx[1] + (0 if din_l[1] > 0 else bx[3])))
        pts.append((C0[0] + last["side"][0] * G, C0[1] + last["side"][1] * G))
    elif nC == 1 or dirs[-1][0] == dl:
        pts.append((ml[0] + dl[0] * end_at, ml[1] + dl[1] * end_at))
    else:
        pts.append((ml[0] + dl[0] * G / 2, ml[1] + dl[1] * G / 2))
    arrow = [(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
    e, b = pts[-1], pts[-2]
    ln = math.hypot(e[0] - b[0], e[1] - b[1]) or 1.0
    ux, uy = (e[0] - b[0]) / ln, (e[1] - b[1]) / ln
    for sg in (1, -1):
        arrow.append((e, (e[0] - ux * 170 - uy * 65 * sg, e[1] - uy * 170 + ux * 65 * sg)))
    # UP：矢印の始点の先（階段の外）。文字の向きは、上が図面の上（0°）か左（90°）だけ
    up = (pts[0][0] - d0[0] * 110, pts[0][1] - d0[1] * 110)
    rot = 90 if d0[0] else 0
    tx = up[0] + (50 * -d0[0] if d0[0] else 0)
    ty = up[1] - (60 if d0[1] > 0 else -110 if d0[1] < 0 else 0)
    return lines, arrow, (pts[0], 45.0), ("UP", (tx, ty), 150.0, rot)


def stairs_from_plan(path, cfg):
    """<階>_階段.json（plan_to_jww.py が書く {"stairs": [...], "walls": [...]}）→ extras の線。文字・円は plan_base に足す"""
    import plan_base
    fd = cfg.get("stair_draw") or cfg.get("furniture_draw")
    if not (fd and Path(path).exists()):
        return []
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception:
        return []
    walls = [w for w in data.get("walls", []) if w.get("p1") and w.get("p2")]
    lay, col, sty = fd["layer"], fd["color"], fd["style"]
    out = []
    for st in data.get("stairs", []):
        try:
            lines, arrow, circle, text = stair_geometry(st, walls)
        except Exception:
            continue   # 1 つの階段が描けなくても、図面は作る
        for p, q in lines + arrow:
            out.append(((p, q), lay, col, sty, "stair"))
        plan_base.CIRCLES.append({"center": circle[0], "r": circle[1], "layer": lay, "color": col, "style": sty})
        plan_base.TEXTS.append({"text": text[0], "pos": text[1], "size_mm": text[2], "angle": text[3], "layer": lay, "color": col})
    return out
