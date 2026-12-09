"""建具まわり（開口の切り欠き・枠・腰壁・窓の付属・框）（make_plan.py から分けた。11/23）"""
import math
import sys

from pathlib import Path

import cv2
import numpy as np

sys.path[0:0] = [str(p) for p in Path(__file__).resolve().parent.parent.glob("[345]_*")]  # -I drops the script dir
from place_fittings import WINDOWS as pf_WINDOWS  # noqa: E402
from shapely.geometry import LineString, Point, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from plan_base import ENTRANCE_WORDS, EPS, INTERIOR_DOORS, block_lines_mm, covered, rings_to_edges, simplify_edges  # noqa: E402,F401


def walk_in_window(code, word=None):
    """出入りできる窓か：窓の記号（例 06020T・16020H）の種類が縦すべり系（T を含む）か引違い（H）で、高さ 1800 以上（user 11/15）。
    高さは記号の4・5桁目（16020 の「20」＝2000）。18 以上なら 1800 以上。
    記号が読めず高さが分からない時は、縦すべり系・引違いの窓なら引く（迷ったら引く、user 11/16）"""
    if code and len(code) >= 6 and code[:5].isdigit():
        return ("T" in code[5:] or "H" in code[5:]) and int(code[3:5]) >= 18
    return bool(word) and ("縦すべり" in word or word == "引違い窓")


def opening_centre_lines(placements, lib, S, half=200.0):
    """出入りできる開口（室内建具・玄関ドアの全部と、出入りできる窓）の中心線（user 11/15）。
    開口の幅の真ん中に、壁と直角に、ドア芯（枠の見込みの真ん中）から両側へ half ずつ。
    片引戸は戸袋でない側（部品の局所で左＝枠と中方立の間）、アウトセット片引戸は枠の外から外の真ん中。
    返り値 [((p, q), 線色)]（モデル mm）"""
    import math
    from place_fittings import outset_jambs
    entry = {v[0]: v for v in (lib or {}).values()}
    out = []
    for pl in placements:
        is_win = pl["kind"] == "window" if pl.get("kind") else pl["word"] in pf_WINDOWS
        if is_win and not walk_in_window(pl.get("label"), pl.get("word")):
            continue
        en = entry.get(pl["block"])
        if en is None:
            continue
        ents, word, W, off = en[1], en[3], float(en[4]), float(en[5])
        x0, x1 = off, off + W
        perp = []  # 壁と直角の線（局所 mm）: (x, y_lo, y_hi, 線色)
        for e in ents:
            if e["type"] != "LINE":
                continue
            ax, ay, bx, by = (v * S for v in (e["start_x"], e["start_y"], e["end_x"], e["end_y"]))
            if abs(ax - bx) < 0.5 and abs(ay - by) >= 60:
                perp.append(((ax + bx) / 2, min(ay, by), max(ay, by), e["base"]["pen_color"]))
        jamb = [t for t in perp if x0 - 1 <= t[0] <= x0 + 25]
        if jamb:
            j = max(jamb, key=lambda t: t[2] - t[1])
            yc, color = (j[1] + j[2]) / 2, j[3]
        else:
            yc, color = 0.0, 1
        if word == "アウトセット片引戸":
            jj = outset_jambs(ents, S)
            xc = (jj[0] + jj[1]) / 2 if jj else x0 + W / 2
        elif "縦すべり" in word and "FIX" in word:
            # 縦すべり+FIX：出入りできるのは縦すべりの障子の側だけ。開いた障子の線（枠の見込みから
            # 50以上はみ出す線）がある側の、枠の内側から方立の面までの真ん中（user 11/15）
            p40 = [((e["start_x"] + e["end_x"]) * S / 2) for e in ents if e["type"] == "LINE"
                   and abs(e["start_x"] - e["end_x"]) * S < 0.5 and abs(e["start_y"] - e["end_y"]) * S >= 40]
            perp = [(x, 0, 0, 0) for x in p40]  # 方立・枠の内側を探すため、短い縦の線（40以上）も見る
            mull = [t[0] for t in perp if x0 + 0.25 * W <= t[0] <= x0 + 0.75 * W]
            half_d = (jamb and (j[2] - j[1]) / 2) or 65.0
            sash = []
            for e in ents:
                if e["type"] == "LINE":
                    for ex, ey in ((e["start_x"], e["start_y"]), (e["end_x"], e["end_y"])):
                        if abs(ey * S - yc) > half_d + 50:
                            sash.append((e["start_x"] + e["end_x"]) * S / 2)
            if mull and sash:
                mid = (min(mull) + max(mull)) / 2
                if sum(sash) / len(sash) < mid:
                    ins = [t[0] for t in perp if x0 <= t[0] <= x0 + 80]
                    xc = ((max(ins) if ins else x0) + min(mull)) / 2
                else:
                    ins = [t[0] for t in perp if x1 - 80 <= t[0] <= x1]
                    xc = (max(mull) + (min(ins) if ins else x1)) / 2
            else:
                xc = x0 + W / 2
        elif word == "片引戸":
            mull = [t[0] for t in perp if x0 + 0.3 * W <= t[0] <= x0 + 0.7 * W]
            inner = [t[0] for t in perp if x0 <= t[0] <= x0 + 40]
            xc = (max(inner) + min(mull)) / 2 if mull and inner else x0 + W / 4
        else:
            xc = x0 + W / 2
        ang = math.radians(pl["rot"])
        ca, sa = math.cos(ang), math.sin(ang)

        def tr(u, v, pl=pl, ca=ca, sa=sa):
            u, v = u * pl["sx"], v * pl["sy"]
            return (pl["pos"][0] + u * ca - v * sa, pl["pos"][1] + u * sa + v * ca)
        out.append(((tr(xc, yc - half), tr(xc, yc + half)), color))
    return out


def frame_crossings(pl, lib, S, h, c_):
    """Along-wall positions where the placed part's frame lines cross the wall face line at c_
    (lines across the wall that reach that face): its jambs, and on a 片引戸 the 中方立 on the
    face it reaches."""
    ents = [e for e in lib[pl["block"]][1] if e["type"] == "LINE"]
    out = []
    for (x1, y1), (x2, y2) in block_lines_mm(ents, pl, S):
        t1, t2, u1, u2 = (x1, x2, y1, y2) if h else (y1, y2, x1, x2)
        if abs(t1 - t2) < 0.5 and min(u1, u2) - 0.5 <= c_ <= max(u1, u2) + 0.5:
            out.append((t1 + t2) / 2)
    return out


def cut_openings(offsets, placements, cfg, reach=160, lib=None):
    """Wall face lines do not run through a fitting: cut them over each placed part's span.
    At a window the room-side board face (65) stops 12.5 inside the frame, where it turns back
    to the window (the 窓台 reaches 12.5 into the wall each side). At a door each face line stops
    at the first frame line it meets (a 片引戸's pocket face runs on to the 中方立, the other face
    stops at the pocket-end jamb), and where both board faces of a wall end on the same frame
    face a board line closes the wall end there (user's correction, プラン3 1F 10/26)."""
    board = cfg["offsets_mm"]["board_face_inside"]
    embed = cfg["placement"]["window_sill"]["embed_mm"]
    S = cfg["layers"]["scale"]
    out, ends = [], []
    for (p, q), color, label in offsets:
        h = abs(p[1] - q[1]) < EPS
        segs = [(p, q)]
        for pl in placements:
            if pl["horizontal"] != h:
                continue
            c_ = p[1] if h else p[0]
            if abs(c_ - pl["line"]) > reach:
                continue
            lo, hi = pl["span"]
            if pl["word"] in pf_WINDOWS and abs((pl["line"] - c_) * pl["outward"] - board) < 0.5:
                lo, hi = lo + embed, hi - embed
            cross = []
            if pl["word"] not in pf_WINDOWS and lib and pl["block"] in lib:
                cross = [t for t in frame_crossings(pl, lib, S, h, c_) if lo - 1 <= t <= hi + 1]
            if len(cross) >= 2 and max(cross) - min(cross) > 100:
                lo, hi = min(cross), max(cross)
            elif pl["word"] in ("玄関片開き", "玄関親子") and lib and pl["block"] in lib:
                # the frame's outer ears stand past the span: the exterior layer lines (通気層・外壁面)
                # stop at the first frame line they meet instead of running into the ears
                # (user 11/12, プラン4 1F 玄関ドア: the two 外壁材 lines stuck out)
                ear = frame_crossings(pl, lib, S, h, c_)
                lo = min([lo] + [t for t in ear if lo - 60 <= t < lo])
                hi = max([hi] + [t for t in ear if hi < t <= hi + 60])
            elif pl["word"] == "片引戸":
                # the pocket half is inside the wall: the wall face lines run on over it up to the
                # 中方立 (middle of the part); only the doorway half is cut (user 10/24). The part's
                # pocket is at its local right, model high end when sx = +1
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if pl["sx"] == 1 else (mid, hi)
            nxt = []
            for (a, b) in segs:
                ta, tb = sorted((a[0], b[0]) if h else (a[1], b[1]))
                if tb <= lo or ta >= hi:
                    nxt.append((a, b))
                    continue
                for s, e in ((ta, lo), (hi, tb)):
                    if e - s > 1:
                        nxt.append(((s, c_), (e, c_)) if h else ((c_, s), (c_, e)))
                        if pl["word"] not in pf_WINDOWS and abs(abs(c_ - pl["line"]) - board) < 0.5:
                            ends.append((id(pl), h, pl["line"], e if e == lo else s, c_, color, label))
            segs = nxt
        out += [(s, color, label) for s in segs]
    done = set()
    for i, (k, h, line, t, c1, color, label) in enumerate(ends):
        for k2, h2, _l, t2, c2, _c, _lb in ends[i + 1:]:
            if k2 == k and h2 == h and abs(t2 - t) < 0.5 and (c1 - line) * (c2 - line) < 0:
                key = (k, round(t, 1))
                if key not in done:
                    done.add(key)
                    out.append((((t, c1), (t, c2)) if h else ((c1, t), (c2, t)), color, label))
    return out


def jamb_closures(offsets, placements, cols, walls, cfg):
    """How the wall lines end at an interior door's jambs (例1 1F 修正完了, user 10/30):
    - board face (65): a line across the wall at the frame's end closes it (also where the end
      meets a crossing wall's board face, which then runs straight across);
    - column face (52.5): stops 12.5 short of the frame's end and is closed by a line across; where
      a column's box ends there, the box is the end and nothing runs past it toward the frame;
    - a crossing wall's column face runs on through a junction left without a column.
    A 片引戸's pocket end keeps its own closing (cut_openings)."""
    off = cfg["offsets_mm"]
    col, board = off["column_face"], off["board_face_inside"]
    hc = cfg["column"]["size_mm"] / 2
    gap = board - col  # 12.5
    lines = [[p, q, c, lb] for (p, q), c, lb in offsets]
    lay = cfg["layers"]["wall"]
    finish, struct = lay["finish_color"], lay["structure_color"]
    col_pts = list(cols)

    def along(pt, h):
        return pt[0] if h else pt[1]

    def acr(pt, h):
        return pt[1] if h else pt[0]

    def mk(h, t1, t2, c):
        """A segment from t1 to t2 along a wall of direction h, at c across."""
        return ((t1, c), (t2, c)) if h else ((c, t1), (c, t2))

    def across_line(h, t, c1, c2):
        """A segment across a wall of direction h at t along it, from c1 to c2."""
        return ((t, c1), (t, c2)) if h else ((c1, t), (c2, t))

    def faces_at(h, L, dist, label, t, d):
        """Lines of `label` running along the wall at L±dist that reach t from the wall side."""
        out = []
        for ln in lines:
            p, q, _c, lb = ln
            if lb != label or abs(acr(p, h) - acr(q, h)) > 0.5 or abs(abs(acr(p, h) - L) - dist) > 0.5:
                continue
            a_, b_ = sorted((along(p, h), along(q, h)))
            if (d == -1 and a_ < t + 0.5 and b_ > t - 200) or (d == 1 and b_ > t - 0.5 and a_ < t + 200):
                out.append(ln)
        return out

    def run_end(h, L, t, d):
        """Where the walls on line L, chained end to end, stop going from t in direction d."""
        pos = t
        moved = True
        while moved:
            moved = False
            for w2 in walls:
                if w2.h == h and abs(w2.c - L) < EPS and w2.a - 1 <= pos <= w2.b + 1:
                    far = w2.b if d == 1 else w2.a
                    if (far - pos) * d > 1:
                        pos, moved = far, True
        return pos

    added = []
    for pl in placements:
        if pl["word"] not in INTERIOR_DOORS:
            continue
        h, L = pl["horizontal"], pl["line"]
        lo, hi = pl["span"]
        w = next((w for w in walls if w.h == h and abs(w.c - L) < EPS and w.a - 1 <= lo and hi <= w.b + 1), None)
        if w is None or w.ext:
            continue
        for t, d in ((lo, -1), (hi, 1)):
            # the wall goes on beyond this end (d: direction from the frame toward the wall)
            if not (w.a + 1 < t if d == -1 else t < w.b - 1):
                continue
            # a door centred in its bay (778 in 910: 1 mm each side) ends 1 short of the crossing
            # wall's board face: the wall's lines end at that face (例1 2F x=4485)
            t0, tee = t, False
            for w2 in walls:
                f = w2.c - d * board  # the crossing wall's face toward the frame
                if w2.h != h and w2.a - 1 <= L <= w2.b + 1 and abs(f - t) <= 2:
                    t = f
                    tee = tee or abs(w2.a - L) < 1 or abs(w2.b - L) < 1  # it ends on this wall (T / L)
            if t != t0:
                # the board faces along the wall that stopped at the frame's end stop at that face too
                for ln in lines:
                    p, q, _c, lb = ln
                    if lb != "石膏ボード面" or abs(acr(p, h) - acr(q, h)) > 0.5 or abs(abs(acr(p, h) - L) - board) > 0.5:
                        continue
                    if abs(along(p, h) - t0) < 0.5:
                        ln[0] = mk(h, t, t, acr(p, h))[0]
                    elif abs(along(q, h) - t0) < 0.5:
                        ln[1] = mk(h, t, t, acr(q, h))[1]
            covered = any(lb == "石膏ボード面" and abs(along(p, h) - t) < 0.5 and abs(along(q, h) - t) < 0.5
                          and min(acr(p, h), acr(q, h)) <= L - board + 0.5
                          and max(acr(p, h), acr(q, h)) >= L + board - 0.5 for p, q, _c, lb in lines)
            if pl["word"] == "片引戸":
                # its pocket runs inside the wall: where a face runs on across the frame's end (the
                # pocket end) or cut_openings already closed the wall (at the 中方立), leave it as is
                runs_on = any(lb == "石膏ボード面" and abs(acr(p, h) - acr(q, h)) < 0.5
                              and abs(abs(acr(p, h) - L) - board) < 0.5
                              and min(along(p, h), along(q, h)) < t - 1 < t + 1 < max(along(p, h), along(q, h))
                              for p, q, _c, lb in lines)
                if covered or runs_on:
                    continue
            t2 = t + d * gap
            has_col = any(abs(acr(cp, h) - L) < 1 and abs(along(cp, h) - (t2 + d * hc)) < 1 for cp in col_pts)
            # board face: a line across the wall at the frame's end. Where a column stands right at
            # the jamb its box closes the wall instead, unless a crossing wall's board face meets the
            # end there (that face then runs straight across: 例1 1F x=1820 at 2795 / 3575)
            # (only where the wall beyond is no more than that junction: it ends there (an L) or the
            # next frame starts on its far side (例1 1F x=1820, two sliding doors either side of the
            # 5460 T). Where it runs on past it, the column's box closes it: 例1 1F x=3640 at 1820)
            reach_end = run_end(h, L, t, d)
            nxt = [s for pl2 in placements if pl2 is not pl and pl2["horizontal"] == h and abs(pl2["line"] - L) < 1
                   for s in pl2["span"] if (s - t) * d > 0]
            beyond = min([abs(reach_end - t)] + [abs(s - t) for s in nxt])
            # (a crossing wall that ends on this wall at the frame's end: its face runs straight
            # across whatever lies beyond: 例1 1F x=1820 at 3575 / 6305, user 10/30)
            crossing = (beyond <= 2 * board + 1 or tee) and any(
                w2.h != h and abs(abs(w2.c - t) - board) < 0.5 and w2.a - 1 <= L <= w2.b + 1 for w2 in walls)
            if not covered and (crossing or not has_col):
                added.append((across_line(h, t, L - board, L + board), finish, "石膏ボード面"))
            elif covered and has_col and not crossing:
                # cut_openings closed it (both faces end on the frame), but the column there does
                lines = [ln for ln in lines if not (
                    ln[3] == "石膏ボード面" and abs(along(ln[0], h) - t) < 0.5 and abs(along(ln[1], h) - t) < 0.5
                    and abs(abs(acr(ln[0], h) - acr(ln[1], h)) - 2 * board) < 1)]
            # column face: 12.5 short of the frame end, closed across unless a column box ends there
            for ln in faces_at(h, L, col, "柱面", t, d):
                p, q, _c, _lb = ln
                a_, b_ = sorted((along(p, h), along(q, h)))
                if (d == -1 and b_ > hi + 0.5) or (d == 1 and a_ < lo - 0.5):
                    continue  # runs on past the opening: not this end's line
                a_, b_ = (a_, min(b_, t2)) if d == -1 else (max(a_, t2), b_)
                ln[0], ln[1] = mk(h, a_, b_, acr(p, h))
            lines = [ln for ln in lines if math.dist(ln[0], ln[1]) > 0.5]
            if not has_col:
                added.append((across_line(h, t2, L - col, L + col), struct, "柱面"))
    out = [((p, q), c, lb) for p, q, c, lb in lines] + added
    # a crossing wall's column face runs on through a junction without a column: fill a 105 gap
    # between two collinear column-face pieces when no column stands there
    fills = []
    face = [((p, q), c) for (p, q), c, lb in out if lb == "柱面"]
    for (p1, q1), c1 in face:
        for (p2, q2), _c2 in face:
            for hh in (True, False):
                if not (abs(acr(p1, hh) - acr(q1, hh)) < 0.5 and abs(acr(p2, hh) - acr(q2, hh)) < 0.5
                        and abs(acr(p1, hh) - acr(p2, hh)) < 0.5):
                    continue
                e1 = max(along(p1, hh), along(q1, hh))
                s2 = min(along(p2, hh), along(q2, hh))
                if abs(s2 - e1 - 2 * hc) < 0.5:
                    mid = (e1 + s2) / 2
                    cc = acr(p1, hh)
                    if any(abs(along(cp, hh) - mid) < 1 and abs(abs(acr(cp, hh) - cc) - hc) < 1 for cp in col_pts):
                        continue
                    if any(w.h != hh and abs(w.c - mid) < 1 and w.a - 1 <= cc <= w.b + 1 for w in walls):
                        fills.append((((e1, cc), (s2, cc)) if hh else ((cc, e1), (cc, s2)), c1, "柱面"))
    return out + fills


def join_kos(kos, extra, gap=200):
    """The 腰壁 stretches taken from furniture_runs join a 腰壁 already found on the same line when
    they meet it (プラン5 1F: the counter's edge runs on into the 腰壁 of the kitchen); the rest are
    added as they are."""
    kos = [dict(k) for k in kos]
    for e in extra:
        for k in kos:
            if k["horizontal"] == e["horizontal"] and abs(k["line_mm"] - e["line_mm"]) < 1 and                     e["a_mm"] - gap <= k["b_mm"] and e["b_mm"] + gap >= k["a_mm"]:
                k["a_mm"], k["b_mm"] = min(k["a_mm"], e["a_mm"]), max(k["b_mm"], e["b_mm"])
                break
        else:
            kos.append(e)
    return kos


def koshikabe_lines(kos, walls, fp, cfg, voids=()):
    """腰壁 from koshikabe_detect.py: 笠木 band ±75 from the centre, the centre line, and at a
    wall junction short ticks joining the 笠木 to the wall's board face. A free end: the 笠木
    ends where the drawing shows it (snapped to grid ±75 when within 20 mm); a junction: the 笠木
    stops at the column face (user's correction 2026-10-22)."""
    kc = cfg["koshikabe"]
    k, col, board = kc["kasagi_mm"], cfg["offsets_mm"]["column_face"], cfg["offsets_mm"]["board_face_inside"]
    cl = cfg["layers"]["center"]
    sl = (kc["layer"], kc["color"], kc["style"])
    grid = cfg["input"]["half_grid_mm"]
    out, drawn, lshape = [], [], []

    def side_by_side(p, q):
        """Two 腰壁 running side by side close together over most of their length: a 笠木 is one
        150 band, so this is a wide hatched area (a window's 格子 or a storage beside the 玄関,
        プラン3 1F: drawn as two 笠木 like a continuous 窓台, user 10/27)."""
        if p is q or p["horizontal"] != q["horizontal"] or abs(p["line_mm"] - q["line_mm"]) > kc["pair_max_gap_mm"]:
            return False
        ov = min(p["b_mm"], q["b_mm"]) - max(p["a_mm"], q["a_mm"])
        return ov >= 0.7 * min(p["b_mm"] - p["a_mm"], q["b_mm"] - q["a_mm"])
    paired = [kb for kb in kos if kb.get("source") != "階段まわり"
              and any(side_by_side(kb, o) for o in kos if o.get("source") != "階段まわり")]
    for kb in paired:
        print(f"腰壁ではない（2本並んだハッチング）: {'横' if kb['horizontal'] else '縦'} {kb['line_mm']} {round(kb['a_mm'])}〜{round(kb['b_mm'])}")
    kos = [kb for kb in kos if kb not in paired]
    long_ = [kb for kb in kos if kb["b_mm"] - kb["a_mm"] >= kc["min_len_mm"]]

    def ends_of(kb):
        h, c, a, b = kb["horizontal"], kb["line_mm"], kb["a_mm"], kb["b_mm"]
        return [(t, c) if h else (c, t) for t in (a, b)]

    def joins_long(kb):
        """A short piece turning a corner off the end of a long 腰壁: the L of a stair's 笠木
        (the spine bends round the foot of the flight to the wall, プラン2 2F, user 10/24)."""
        return any(lg["horizontal"] != kb["horizontal"] and
                   min(math.dist(p, q) for p in ends_of(kb) for q in ends_of(lg)) <= kc["corner_join_mm"]
                   for lg in long_)
    for kb in kos:
        h, c, a, b = kb["horizontal"], kb["line_mm"], kb["a_mm"], kb["b_mm"]
        mid_pt = ((a + b) / 2, c) if h else (c, (a + b) / 2)
        # the edge between a 吹抜 and the hall is a 腰壁 (user 10/27), short as it may be
        # (プラン3 2F: 425 from the wall to the stair)
        by_void = any(math.dist(mid_pt, v) <= kc["void_reach_mm"] for v in voids)
        if b - a < kc["min_len_mm"] and not (b - a >= kc["corner_min_len_mm"] and (joins_long(kb) or by_void)):
            continue
        mid = Point(((a + b) / 2, c) if h else (c, (a + b) / 2))
        if not fp.buffer(-1).contains(mid):
            continue

        def junction(t, h=h, c=c):
            """Wall centre of a wall this end meets (crossing it, or ending on the same line)."""
            best = None
            for w in walls:
                if w.h != h and w.a - EPS <= c <= w.b + EPS and abs(w.c - t) < 150:
                    best = w.c if best is None or abs(w.c - t) < abs(best - t) else best
                if w.h == h and abs(w.c - c) < EPS:
                    for e in (w.a, w.b):
                        if abs(e - t) < 150:
                            best = e if best is None or abs(e - t) < abs(best - t) else best
            return best

        # a stair's 笠木 L (a piece corner-joined to another): drawn as one continuous L, and at a
        # wall it runs 65 past the grid line, as low walls stand on short columns (user 10/25;
        # the kitchen 腰壁 is the exception and keeps stopping at the column face)
        partners = [lg for lg in kos if lg is not kb and lg["horizontal"] != h and
                    lg["b_mm"] - lg["a_mm"] >= kc["corner_min_len_mm"] and
                    min(math.dist(p, q) for p in ends_of(kb) for q in ends_of(lg)) <= kc["corner_join_mm"]
                    and (kb in long_ or lg in long_)]
        ends = []
        for t, sgn in ((a, -1), (b, 1)):  # sgn: direction from the 腰壁 toward this end
            j = junction(t)
            corner = next((lg for lg in partners if abs(lg["line_mm"] - t) <= kc["corner_join_mm"]), None)
            if corner is not None:
                cc = corner["line_mm"] + sgn * k  # out to the partner's outer 笠木 face
                ends.append((cc, corner["line_mm"], False))
            elif j is not None and partners:
                ends.append((j + sgn * kc["stair_past_grid_mm"], j, True))
            elif j is not None:
                # (笠木 end, centre-line end, at a wall): both stop at the board face, not inside
                # the 石膏ボード (user 11/12, プラン3: the 腰壁 went through the board)
                # (the 芯 line still runs to the wall centre, as the user's own drawing has it)
                ends.append((j - sgn * board, j, False))  # closed by a plain cross line at the board face
            else:
                g = round((t - sgn * k) / grid) * grid + sgn * k
                kt = g if abs(g - t) <= 20 else round(t / 5) * 5
                ends.append((kt, kt - sgn * k, False))
        (ka, ca, ja), (kb_, cb, jb) = ends
        if partners:
            # collect the band; the L is drawn as one outline after the loop
            lshape.append((box(ka, c - k, kb_, c + k) if h else box(c - k, ka, c + k, kb_)))
            out.append((((ca, c), (cb, c)) if h else ((c, ca), (c, cb)), cl["layer"], cl["color"], cl["style"]))
            drawn.append({"horizontal": h, "line_mm": c, "a_mm": ka, "b_mm": kb_})
            continue

        def seg(t1, t2, across):
            return ((t1, across), (t2, across)) if h else ((across, t1), (across, t2))

        def cross(t, u1, u2):
            return ((t, u1), (t, u2)) if h else ((u1, t), (u2, t))

        out.append((seg(ka, kb_, c - k), *sl))
        out.append((seg(ka, kb_, c + k), *sl))
        for kt, at_wall in ((ka, ja), (kb_, jb)):
            if at_wall:  # ticks from the 笠木 to the wall's board face
                out.append((cross(kt, c - k, c - board), *sl))
                out.append((cross(kt, c + board, c + k), *sl))
            else:
                out.append((cross(kt, c - k, c + k), *sl))
        out.append((seg(ca, cb, c), cl["layer"], cl["color"], cl["style"]))
        drawn.append({"horizontal": h, "line_mm": c, "a_mm": ka, "b_mm": kb_})
    if lshape:
        u = unary_union(lshape)
        for e in simplify_edges(rings_to_edges(u)):
            out.append((e, *sl))
    return out, drawn


def garage_door_window(pl, spaces, cfg):
    """A window standing in for a door to the garage: in the insulated wall between a room and
    the garage, opening like a door (縦すべり), 600 wide or more. It gets no 窓台 (user 10/27,
    プラン3 1F 土間収納→ガレージ)."""
    gs = [p for p, k in spaces if k in cfg["outside_space"]["garage_names"]]
    if not gs or "縦すべり" not in pl["word"] or pl["width"] < cfg["placement"]["window_sill"]["garage_door_min_mm"]:
        return False
    mid = (pl["span"][0] + pl["span"][1]) / 2
    t = pl["line"] + pl["outward"] * 300
    probe = Point(mid, t) if pl["horizontal"] else Point(t, mid)
    return any(g.contains(probe) for g in gs)


def entrance_casing(offsets, placements, cfg, lib=None):
    """額縁 at the entrance door's jambs on the room side (user's correction プラン3 1F, 10/27;
    provisional sizes, details to come): the wall stops 21 short of the frame and is closed
    there (structure line from the added insulation's face to the column face); the casing, 21
    thick, runs from the frame into the room 13 proud of the board face; the outer lines of the
    wall stop with it. Returns (offsets, extra lines)."""
    off = cfg["offsets_mm"]
    lay = cfg["layers"]["wall"]
    ec = cfg["placement"]["entrance_casing"]
    t_, proud = ec["thickness_mm"], ec["proud_mm"]
    col, board = off["column_face"], off["board_face_inside"]
    ins = off["exterior_side"]["added_insulation"]
    # 額縁の枠側の線は、付加断熱の外面まで（そこに玄関ドアの枠の耳の裏が付く。正解図、user 11/15。
    # 前は壁芯から95の決め打ちで、ドアの位置が変わると額縁が枠に重なった）
    reach = ins
    extras = []
    for pl in placements:
        if pl["word"] not in ENTRANCE_WORDS:
            continue
        h, L, si = pl["horizontal"], pl["line"], -pl["outward"]  # si: the room side
        lo, hi = pl["span"]

        def seg(a, b, h=h):  # (along, across) -> model
            return ((a[0], a[1]), (b[0], b[1])) if h else ((a[1], a[0]), (b[1], b[0]))
        part_segs = []
        if lib and pl["block"] in lib:
            part_segs = block_lines_mm([e_ for e_ in lib[pl["block"]][1] if e_["type"] == "LINE"], pl, cfg["layers"]["scale"])

        def first_hit(e, inward, c):
            """枠の端 e から内側（inward）へ、壁の長手の線（壁を横切る位置 c）を進めて最初に当たる部品の線"""
            best = None
            for (p1, p2) in part_segs:
                (a1, c1), (a2, c2) = (p1, p2) if h else ((p1[1], p1[0]), (p2[1], p2[0]))
                if abs(c2 - c1) < 1e-6 or not (min(c1, c2) - 0.01 <= c <= max(c1, c2) + 0.01):
                    continue
                a = a1 + (a2 - a1) * (c - c1) / (c2 - c1)
                dd = (a - e) * inward
                if -0.5 <= dd <= 150 and (best is None or dd < best):
                    best = dd
            return None if best is None else e + inward * best
        def frame_edge(e, inward):
            """額縁が突き当たる枠の位置：枠の端 e から内側へ、額縁の範囲（室内の額縁の面〜付加断熱の外面の手前）で
            最初に当たる部品の線（正解図：枠の端から72.5の枠の立ち上がり。user 11/15）"""
            # 枠の線のうち、いちばん室内側まで届いている線（枠の立ち上がり）に突き当てる。外へ出た枠の耳の線
            # （室内側まで届かない）で止めると、額縁が枠の外へずれた（プラン1 1F 汎用の玄関ドア。正解図、user 12/9）
            cands = []  # (室内側への届き, 枠の端からの距離)
            for (p1, p2) in part_segs:
                hit, reach_in = None, None
                for k_ in range(41):
                    s_ = k_ / 40
                    a_ = (p1[0] + (p2[0] - p1[0]) * s_) if h else (p1[1] + (p2[1] - p1[1]) * s_)
                    c_ = (p1[1] + (p2[1] - p1[1]) * s_) if h else (p1[0] + (p2[0] - p1[0]) * s_)
                    if not (min(L - si * (ins - 1), L + si * (board + proud)) <= c_ <= max(L - si * (ins - 1), L + si * (board + proud))):
                        continue
                    dd = (a_ - e) * inward
                    if dd >= -0.5:
                        hit = dd if hit is None else min(hit, dd)
                        r_ = (c_ - L) * si
                        reach_in = r_ if reach_in is None else max(reach_in, r_)
                if hit is not None:
                    cands.append((reach_in, hit))
            if not cands:
                return None
            top = max(r_ for r_, _ in cands)
            best = min(dd for r_, dd in cands if r_ >= top - 1)
            return e + inward * best
        for e, d in ((lo, -1), (hi, 1)):
            ef = frame_edge(e, -d)  # 額縁の枠側の面
            if ef is None or abs(ef - e) > 200:
                ef = e - d * t_  # （部品の線がない時は今までどおり：枠の端から21内側）
            x = ef
            ew = ef + d * t_  # 額縁の壁側の面：壁の線はここで止めて閉じる
            # the lines that stop inside the casing stop at its wall side (ew)
            new = []
            for (p, q), color, label in offsets:
                (pa, pc_), (qa, qc) = ((p[0], p[1]), (q[0], q[1])) if h else ((p[1], p[0]), (q[1], q[0]))
                if abs(pc_ - qc) < EPS and abs(pc_ - L) <= 200:
                    # 付加断熱の外面より外の線（付加断熱の面・通気層・外壁の面）は、玄関ドアの枠の外側の出っ張りに
                    # 当たるまでのばす（枠の端で止めると、枠の手前で途切れた。正解図、user 11/15）。
                    # それより内の線（面材・柱の面・ボード）は、額縁の壁側の面で止める
                    if (pc_ - L) * si < 0 and abs(pc_ - L) >= ins - 0.5:
                        end_ = first_hit(e, -d, pc_)
                        end_ = e if end_ is None else end_
                    else:
                        end_ = ew
                    # 端が枠の端から額縁の少し先（枠の線のところ）までにある線（構造用面材の線は、前の工程で枠の線の
                    # 位置まで残っていて、額縁を貫通していた。user 11/15）
                    lo_w, hi_w = min(e, x) - 2, max(e, x) + 2
                    if (pc_ - L) * si >= 0 or abs(pc_ - L) < ins - 0.5:
                        lo_w, hi_w = min(e, x - d * 60) - 2, max(e, x - d * 60) + 2
                    if lo_w < pa < hi_w:
                        pa = end_
                    if lo_w < qa < hi_w:
                        qa = end_
                    (p, q) = seg((pa, pc_), (qa, qc))
                new.append(((p, q), color, label))
            offsets = new
            st = lay["style"]

            def back_of_frame(a, deep):
                """額縁・壁の閉じ線を、室内側から外へ伸ばして最初に当たる枠の線（枠の裏）。なければ deep まで。
                決まった深さまで伸ばすと、枠の線を突き抜けた（プラン1 1F。正解図は枠の裏の線で止まる、user 12/9）"""
                best = None
                for (p1, p2) in part_segs:
                    (a1, c1), (a2, c2) = (p1, p2) if h else ((p1[1], p1[0]), (p2[1], p2[0]))
                    if abs(c1 - c2) > 0.5 or not (min(a1, a2) + 0.5 < a < max(a1, a2) - 0.5):  # （線の端に触れるだけの線は数えない）
                        continue
                    r_ = (c1 - L) * si  # 壁芯から室内側への距離（外は負）
                    if -deep - 0.5 <= r_ < col and (best is None or r_ > best):
                        best = r_
                return L + si * (best if best is not None else -deep)
            extras.append((seg((ew, back_of_frame(ew, ins)), (ew, L + si * col)), lay["layer"], lay["structure_color"], st))
            extras.append((seg((ew, L + si * col), (ew, L + si * (board + proud))), lay["layer"], lay["finish_color"], st))
            extras.append((seg((ew, L + si * (board + proud)), (x, L + si * (board + proud))), lay["layer"], lay["finish_color"], st))
            extras.append((seg((x, L + si * (board + proud)), (x, back_of_frame(x, reach))), lay["layer"], lay["finish_color"], st))
        print(f"玄関ドアの額縁（厚{t_}・暫定）: {pl['block']}")
    return offsets, extras


def window_extras(placements, cfg, spaces=(), lib=None):
    """Wall returns and 窓台 at each window: [((p, q), layer, color, style)] in model mm.
    Returns run from the room-side face to the window frame's interior face: the column-face /
    下地 line (52.5, color 1) at the frame edge, the board face (65, color 5) 12.5 inside it.
    窓台: 12.5 into the walls each side (= frame width), 10 in front of the board face.
    戻り線は、その位置で最初に当たる窓の部品の線まで伸ばす（部品の一番奥の線で止めると、縦すべり窓
    の端で枠まで15届かなかった。user 11/14 プラン3 2F）。当たらなければ一番奥の線で止める。"""
    off = cfg["offsets_mm"]
    lay = cfg["layers"]["wall"]
    sill = cfg["placement"]["window_sill"]
    col, board, embed = off["column_face"], off["board_face_inside"], sill["embed_mm"]
    front = board + sill["projection_mm"]
    out = []
    for pl in placements:
        if pl["word"] not in pf_WINDOWS:
            continue
        no_sill = garage_door_window(pl, spaces, cfg)
        L, s, (lo, hi) = pl["line"], pl["outward"], pl["span"]
        face = L + s * pl["inner_mm"]  # the frame's interior face (model, across the wall)

        def along(t, a, b, h=pl["horizontal"]):  # a segment running along the wall at across t
            return ((a, t), (b, t)) if h else ((t, a), (t, b))

        def across(t, a, b, h=pl["horizontal"]):  # a segment across the wall at along t
            return ((t, a), (t, b)) if h else ((a, t), (b, t))

        segs_ = []
        if lib and pl["block"] in lib:
            segs_ = block_lines_mm([e for e in lib[pl["block"]][1] if e["type"] == "LINE"], pl, cfg["layers"]["scale"])

        def reach(t, start, inward):
            """壁の中心線に直角、along=t の線を start から外へ進めて、最初に当たる部品の線"""
            tt = t + inward * 0.5  # 枠の端ちょうどは避けて、少し窓の内側で見る
            best = None
            for (p1, p2) in segs_:
                (a1, c1), (a2, c2) = (p1, p2) if pl["horizontal"] else ((p1[1], p1[0]), (p2[1], p2[0]))
                if abs(a2 - a1) < 1e-6 or not (min(a1, a2) <= tt <= max(a1, a2)):
                    continue  # (along の向きの線と、届かない線は見ない)
                c = c1 + (c2 - c1) * (tt - a1) / (a2 - a1)
                d = (c - start) * s
                if d > 0.5 and (best is None or d < best):
                    best = d
            if best is None or abs(start + s * best - face) > 30:
                return face  # (当たらない・離れすぎ＝部品の別の所：今までどおり)
            return start + s * best

        st = lay["style"]
        for t, inw in ((lo, 1), (hi, -1)):
            out.append((across(t, L - s * col, reach(t, L - s * col, inw)), lay["layer"], lay["structure_color"], st))
        for t, inw in ((lo + embed, 1), (hi - embed, -1)):
            if not cfg.get("draw_board", True):
                break  # 石膏ボードなしの仕様：窓の戻りの石膏ボードの線も描かない
            out.append((across(t, L - s * board, reach(t, L - s * board, inw)), lay["layer"], lay["finish_color"], st))
        if no_sill:
            print(f"窓台なし（ガレージへのドア代わりの窓）: {pl['block']}")
            continue
        sl = (sill["layer"], sill["color"], sill["style"])
        out.append((along(L - s * front, lo, hi), *sl))
        for t in (lo, hi):
            out.append((across(t, L - s * board, L - s * front), *sl))
    return out


def kamachi_lines(ops, names, mapper, cfg, walls=None):
    """框 (上がり框): two lines parallel to its grid line, 52.5 and 157.5 toward the 玄関 (the
    user's own drawing, provisional 2026-10-23), between the wall faces at its ends."""
    pc = cfg["placement"]
    half = cfg["input"]["half_grid_mm"]
    face = cfg["offsets_mm"]["board_face_inside"]
    jamb = pc["jamb_search_mm"]
    # the 土間 side: the 玄関, or a 土間収納 off it (プラン3 1F: the 框 between the ホール and the
    # 土間収納 was offset to the ホール side, toward the farther 玄関 label, narrowing the ホール, 10/27)
    genkan = [(mapper.xmm(n["x"]), mapper.ymm(n["y"])) for n in names if n.get("name") in ("玄関", "土間")]
    found = []  # (h, line, s, ga, gb)
    for o in ops:
        if o.get("kind") != "kamachi" or not genkan:
            continue
        h = o["horizontal"]
        line = round((o["p1_mm"][1] if h else o["p1_mm"][0]) / half) * half
        a, b = sorted((o["p1_mm"][0], o["p2_mm"][0]) if h else (o["p1_mm"][1], o["p2_mm"][1]))
        ga, gb = round((a - jamb) / half) * half, round((b + jamb) / half) * half
        mid = (a + b) / 2
        g = min(genkan, key=lambda p: math.dist(p, (mid, line) if h else (line, mid)))
        s = 1 if (g[1] if h else g[0]) > line else -1  # the 玄関 side
        ex = o.get("exact")
        if any(f[0] == h and f[1] == line and f[3] < gb and f[4] > ga for f in found):
            continue  # (found both as an opening and as two lines: once)
        # 同じ框を、建具の判定（位置が半グリッドずれることがある）と画像の測り（exact）の両方で見つけた時は、
        # 測った方だけ（プラン3 1F 玄関：x=4777.5 と 5005 の2組を描いた。user 12/9）
        near = [f for f in found if f[0] == h and 0 < abs(f[1] - line) <= 2 * half and f[3] < gb and f[4] > ga]
        if near and (not ex or any(f[5] for f in near)):
            continue
        found = [f for f in found if f not in near]
        found.append((h, line, s, ga, gb, ex))
    out = []
    outer = max(pc["kamachi_mm"])
    for h, line, s, ga, gb, ex in found:
        for d in pc["kamachi_mm"]:
            c = line + s * d
            lo, hi = ex if ex else (ga + face, gb - face)
            if d == outer:
                # an L of two 框 meeting at a corner: the outer lines run on to meet each other
                # (プラン3 1F 玄関/ホール/土間収納, user's correction 10/27)
                for h2, line2, s2, ga2, gb2, _ex in found:
                    if h2 != h and line in (ga2, gb2) and (line2 == ga or line2 == gb):
                        end = line2 + s2 * outer
                        lo, hi = (end, hi) if line2 == ga else (lo, end)
            seg = LineString([(lo, c), (hi, c)] if h else [(c, lo), (c, hi)])
            if walls:
                seg = seg.difference(unary_union([w.rect(face) for w in walls
                                                  if not (w.h == h and abs(w.c - line) < 1)]))  # (broken where it crosses a wall, user's correction)
            for part in getattr(seg, "geoms", [seg]):
                if part.length > 1:
                    p, q = part.coords[0], part.coords[-1]
                    out.append(((p, q), pc["kamachi_layer"], pc["kamachi_color"], pc["kamachi_style"]))
    return out


def slanted_kamachi(img_path, walls, names, M, cfg):
    """斜めの框（プラン1 1F：玄関とホールの境が斜め。user 11/18 の 93）。玄関の文字の近くで、斜めの
    長い線が2本、框の幅（kamachi_mm の差）ほど離れて平行に並んでいる所を探し、その2本を框の線として返す。
    端は、近くの壁の面（または柱の面）まで延ばす。返す：[((p, q), layer, color, style)]"""
    pc = cfg["placement"]
    sk = pc.get("slanted_kamachi", {})
    if not sk.get("use", False):
        return []
    labels = [(M.xmm(n["x"]), M.ymm(n["y"])) for n in names if n.get("name") in ("玄関", "土間")]
    if not labels:
        return []
    img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_GRAYSCALE)
    mmpp = abs(M.xmm(100) - M.xmm(0)) / 100
    reach = sk.get("reach_mm", 2500)
    width = max(pc["kamachi_mm"]) - min(pc["kamachi_mm"])
    face = cfg["offsets_mm"]["board_face_inside"]
    out = []
    for lx, ly in labels:
        x0, x1 = sorted((int(M.x(lx - reach)), int(M.x(lx + reach))))
        y0, y1 = sorted((int(M.y(ly - reach)), int(M.y(ly + reach))))
        x0, y0 = max(0, x0), max(0, y0)
        crop = (img[y0:y1, x0:x1] < sk.get("dark", 110)).astype(np.uint8) * 255
        segs = cv2.HoughLinesP(crop, 1, np.pi / 720, threshold=sk.get("votes", 40),
                               minLineLength=int(sk.get("min_len_mm", 800) / mmpp), maxLineGap=4)
        if segs is None:
            continue
        cand = []
        for a, b, c, d in segs.reshape(-1, 4):
            ang = math.degrees(math.atan2(d - b, c - a)) % 180
            if min(ang % 90, 90 - ang % 90) < sk.get("min_angle_deg", 5):
                continue  # 縦横の線（壁・建具）は見ない
            P = (M.xmm(a + x0), M.ymm(b + y0))
            Q = (M.xmm(c + x0), M.ymm(d + y0))
            cand.append((ang, P, Q))
        best = None
        for i, (a1, P1, Q1) in enumerate(cand):
            for a2, P2, Q2 in cand[i + 1:]:
                if abs(a1 - a2) > 1.5:
                    continue
                L1 = LineString([P1, Q1])
                dist = Point(P2).distance(LineString([(P1[0] - 1e4 * (Q1[0] - P1[0]), P1[1] - 1e4 * (Q1[1] - P1[1])),
                                                      (P1[0] + 1e4 * (Q1[0] - P1[0]), P1[1] + 1e4 * (Q1[1] - P1[1]))]))
                if abs(dist - width) > sk.get("width_tol_mm", 30):
                    continue
                ln = L1.length + LineString([P2, Q2]).length
                if best is None or ln > best[0]:
                    best = (ln, (P1, Q1), (P2, Q2))
        if not best:
            continue
        # 2本の真ん中の線（框の芯）。両端は、交わる壁の芯の上で 227.5 の倍数に合わせる（プラン1 1F：外壁 x=0 の
        # y=3185 から、柱 (1820,2730) まで。正解図、user 11/18）
        (P1, Q1), (P2, Q2) = best[1], best[2]
        if math.dist(P1, P2) > math.dist(P1, Q2):
            P2, Q2 = Q2, P2
        A = ((P1[0] + P2[0]) / 2, (P1[1] + P2[1]) / 2)
        B = ((Q1[0] + Q2[0]) / 2, (Q1[1] + Q2[1]) / 2)
        ux, uy = B[0] - A[0], B[1] - A[1]
        n_ = math.hypot(ux, uy)
        ux, uy = ux / n_, uy / n_
        half = cfg["input"]["half_grid_mm"]
        ends = []
        for E, sg in ((A, -1), (B, 1)):
            best_e = None
            for w in walls:
                # 芯の線 E + t*u が壁の芯と交わる所（端から先 ext_mm まで）
                if w.h:
                    if abs(uy) < 1e-6:
                        continue
                    t = (w.c - E[1]) / uy
                    pt = (E[0] + t * ux, w.c)
                    if not (w.a - 1 <= pt[0] <= w.b + 1):
                        continue
                    pt = (round(pt[0] / half) * half, w.c, True)
                else:
                    if abs(ux) < 1e-6:
                        continue
                    t = (w.c - E[0]) / ux
                    pt = (w.c, E[1] + t * uy)
                    if not (w.a - 1 <= pt[1] <= w.b + 1):
                        continue
                    pt = (w.c, round(pt[1] / half) * half, False)
                if -50 <= t * sg <= sk.get("ext_mm", 300) and (best_e is None or abs(t) < best_e[0]):
                    best_e = (abs(t), pt)
            ends.append(best_e[1] if best_e else (E[0], E[1], None))
        (C0, h0), (C1, h1) = [((e[0], e[1]), e[2]) for e in ends]
        ux, uy = C1[0] - C0[0], C1[1] - C0[1]
        n_ = math.hypot(ux, uy)
        ux, uy = ux / n_, uy / n_
        nx, ny = -uy, ux
        if (lx - C0[0]) * nx + (ly - C0[1]) * ny < 0:  # 玄関の側へ
            nx, ny = -nx, -ny
        lay, col = pc["kamachi_layer"], sk.get("color", pc["kamachi_color"])
        out.append(((tuple(C0), tuple(C1)), lay, col, sk.get("centre_style", 5)))
        # 框の線は、両端の壁の面（芯から face）まで（正解図：x=0 の壁の面 65 から、x=1820 の面 1755 まで）
        def cut(P, C, hw, sg):
            # 線 P + t*u が、端の壁（芯 C、横か縦か）の面に届く t
            if hw is None:
                return None
            # 始めの端（sg=-1）は芯から線の向きへ face 進んだ面、終わりの端（sg=1）は芯から face 手前の面
            if hw:
                return (C[1] - sg * face * math.copysign(1, uy) - P[1]) / uy if abs(uy) > 1e-6 else None
            return (C[0] - sg * face * math.copysign(1, ux) - P[0]) / ux if abs(ux) > 1e-6 else None
        for d in pc["kamachi_mm"]:
            P = (C0[0] + nx * d, C0[1] + ny * d)
            L_ = math.dist(C0, C1)
            t0 = cut(P, C0, h0, -1)
            t1 = cut(P, C1, h1, 1)
            t0 = 0.0 if t0 is None else t0
            t1 = L_ if t1 is None else t1
            out.append((((P[0] + ux * t0, P[1] + uy * t0), (P[0] + ux * t1, P[1] + uy * t1)), lay, col, pc["kamachi_style"]))
        print(f"斜めの框: 芯 {tuple(round(v) for v in C0)}〜{tuple(round(v) for v in C1)}、線 {len(pc['kamachi_mm'])} 本")
    return out


def open_kamachi(img_path, walls, names, M, cfg):
    """框 on a grid line with no wall (プラン3 1F x=5005 between the 玄関 and the ホール: no wall
    line, so no opening was found there; 10/27). The drawing shows the 框 as two continuous dark
    lines 52.5 and 157.5 from the grid line on the 玄関 side, running from wall to wall. Returns
    pseudo openings (kind "kamachi") for kamachi_lines."""
    pc = cfg["placement"]
    half = cfg["input"]["half_grid_mm"]
    tol, dark, min_frac = pc["open_kamachi_tol_mm"], pc["open_kamachi_dark"], pc["open_kamachi_min_frac"]
    face = cfg["offsets_mm"]["board_face_inside"]
    img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    labels = [(M.xmm(n["x"]), M.ymm(n["y"])) for n in names if n.get("name") in ("玄関", "土間")]
    out = []

    def dark_at(h, c, t):
        # a dark pixel within ±tol across the line at (along t, across c)
        ok = False
        for dd in np.arange(-tol, tol + 0.1, 4):
            x, y = (M.x(t), M.y(c + dd)) if h else (M.x(c + dd), M.y(t))
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < W and 0 <= yi < H and img[yi, xi] < dark:
                ok = True
                break
        return ok

    for lx, ly in labels:
        for h in (True, False):
            near, along = (ly, lx) if h else (lx, ly)
            # grid lines within 3 bays of the label, on each side
            base = round(near / (2 * half)) * 2 * half
            for c in (base + k * 2 * half for k in range(-4, 5)):
                if abs(c - near) < half:
                    continue
                s = 1 if near > c else -1  # the 玄関 side
                # the bay along the line: the walls crossing / ending on it either side of the label
                cross = sorted(w.c for w in walls if w.h != h and w.a - 1 <= c <= w.b + 1)
                lo = max((v for v in cross if v <= along), default=None)
                hi = min((v for v in cross if v >= along), default=None)
                if lo is None or hi is None or hi - lo < 2 * half:
                    continue
                if any(w.h == h and abs(w.c - c) < 1 and w.a < hi - 1 and w.b > lo + 1 for w in walls):
                    continue  # a wall stands there (its 框 is found as an opening)
                ts = np.arange(lo + face, hi - face, 10)
                # 図の上の框の2本線の位置（通り芯から玄関の側へ）。既定は作図と同じ kamachi_mm。
                # A's は芯の両側 ±75 に描く（user 12/9）
                rd = pc.get("open_kamachi_read_mm", pc["kamachi_mm"])
                both = [all(dark_at(h, c + s * d, t) for d in rd) for t in ts]
                if pc.get("open_kamachi_clear_between"):
                    # 2本線の間は白い（縞模様の棚やカウンターの縞を框と読まない。A's、user 12/9）
                    def clear(t):
                        for dd in np.arange(min(rd) + tol, max(rd) - tol + 0.1, 6):
                            x, y = (M.x(t), M.y(c + s * dd)) if h else (M.x(c + s * dd), M.y(t))
                            xi, yi = int(round(x)), int(round(y))
                            if 0 <= xi < W and 0 <= yi < H and img[yi, xi] < dark:
                                return False
                        return True
                    both = [b_ and clear(t) for b_, t in zip(both, ts)]
                # the longest run of the two lines (gaps up to 50 mm: text, joints): a 框 may stop
                # at a cabinet instead of a wall (プラン5 1F: the 下駄箱 at its lower end, 10/27)
                runs, start, gap = [], None, 0
                for i, ok in enumerate(both + [False] * 6):
                    if ok:
                        start = i if start is None else start
                        gap, last = 0, i
                    elif start is not None:
                        gap += 1
                        if gap > 5:
                            runs.append((start, last))
                            start, gap = None, 0
                if not runs:
                    continue
                r0, r1 = max(runs, key=lambda r: r[1] - r[0])
                if (r1 - r0) * 10 < max(min_frac * (hi - lo - 2 * face), pc["open_kamachi_min_mm"]):
                    continue
                e0 = lo + face if r0 * 10 <= 100 else ts[r0]
                e1 = hi - face if (len(ts) - 1 - r1) * 10 <= 100 else ts[r1]
                o = {"kind": "kamachi", "horizontal": h, "exact": [float(e0), float(e1)],
                     "p1_mm": [lo, c] if h else [c, lo], "p2_mm": [hi, c] if h else [c, hi]}
                if o not in out:
                    out.append(o)
                    print(f"壁のない所の框: {'横' if h else '縦'} {c} {e0:.0f}〜{e1:.0f}")
    return out
