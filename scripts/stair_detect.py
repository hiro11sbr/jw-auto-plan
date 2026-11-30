"""階段の読み取り（試作 v2）：図面の画像から、階段の踏面の線の列と、廻り段の斜線（扇）を見つける。

usage: stair_detect.py <plan.png> <walls.json> <config.json> <out_prefix>
writes <out_prefix>_階段.json  {"runs": [...], "fans": [...], "stairs": [...]}
        <out_prefix>_階段の確認.png（見つけた物に印を付けた図）

考え方（階段は 910 のマスと 227.5 の踏面でできている）
  1. 細い黒い線を取り出す（壁の灰色の帯・色のある所・太い塊は除く）。
  2. 横・縦の線は 227.5 のグリッドの上で数える：グリッドの線ごとに、線が続く範囲（切れ目 12px までは続くと見る）を求め、
     隣り合うグリッドの線で範囲が重なる物を 3 本以上つないだ組を「列」にする（線 m 本＝ m−1 段）。
  3. 廻り段：斜めの線が、グリッドの交点（マスの角）に集まる所を「扇」にする（斜線 1 本＝廻り 2 段、2 本＝廻り 3 段）。
文字（DN・UP・段の番号）は、読めなくても進める。"""
import json, os
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

TREAD = 227.5   # mm
G = 910.0


class Map:
    """モデル mm ⇔ 画素（grid_detect の当てはめ：px = 切片 + 傾き × 455 単位の番号）"""

    def __init__(self, det):
        (sx, ix, nx0, _), (sy, iy, _, ny1) = det["fits"]["x"], det["fits"]["y"]
        self.sx, self.ix, self.nx0, self.sy, self.iy, self.ny1 = sx, ix, nx0, sy, iy, ny1
        self.k = det["mm_per_px"]

    def px(self, X):
        return self.ix + self.sx * (X / 455.0 + self.nx0)

    def py(self, Y):
        return self.iy + self.sy * (self.ny1 - Y / 455.0)

    def X(self, px):
        return ((px - self.ix) / self.sx - self.nx0) * 455.0

    def Y(self, py):
        return (self.ny1 - (py - self.iy) / self.sy) * 455.0


def thin_dark(bgr):
    b, g, r = (bgr[..., i].astype(int) for i in range(3))
    v = (r + g + b) // 3
    neutral = (np.abs(r - g) <= 25) & (np.abs(g - b) <= 25)
    dark = (neutral & (v < 125)).astype(np.uint8)
    thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    thick = cv2.dilate(thick, np.ones((3, 3), np.uint8))
    return dark & (1 - thick)


def runs_1d(cov, min_len, gap):
    idx = np.flatnonzero(cov)
    if idx.size == 0:
        return []
    out, a, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap + 1:
            if p - a + 1 >= min_len:
                out.append((int(a), int(p)))
            a = i
        p = i
    if p - a + 1 >= min_len:
        out.append((int(a), int(p)))
    return out


def free_segments(mask, M, horizontal, min_mm=None, gap_px=8, margin_mm=80.0):
    """細い線分 [(c, a_mm, b_mm)]：c＝線の位置（画素）、a・b＝線に沿った範囲（モデル mm）。
    910 のマス（グリッド）の幅ごとに分けて探す：マスの幅（壁の面の間）の中だけを見る。壁・腰壁の外へは線をのばさない。
    1 つのマスの中で、700mm 以上（測りちがい 5% を見て 665mm）続く線だけ。線の途中の切れ目（段の番号・矢印）は gap_px（約 100mm）まで。
    隣の行どうしは、端がそろう物を 1 本の線にまとめる（線は 1〜3 行の太さで写る）"""
    import os
    min_mm = float(os.environ.get("STAIR_MIN_MM", 665)) if min_mm is None else min_mm
    min_len = int(min_mm / M.k)
    m = mask if horizontal else mask.T
    L = m.shape[1]
    # マスの境（910 の倍数）の画素の位置
    if horizontal:
        pos = lambda mmv: M.px(mmv)
        inv = lambda px: M.X(px)
        lo_mm, hi_mm = M.X(0), M.X(L - 1)
    else:
        pos = lambda mmv: M.py(mmv)
        inv = lambda px: M.Y(px)
        lo_mm, hi_mm = M.Y(L - 1), M.Y(0)
    cols = []
    i0, i1 = int(math.floor(min(lo_mm, hi_mm) / G)) - 1, int(math.ceil(max(lo_mm, hi_mm) / G)) + 1
    for i in range(i0, i1 + 1):
        pa, pb = sorted((pos(i * G - margin_mm), pos((i + 1) * G + margin_mm)))
        pa, pb = max(0, int(round(pa))), min(L, int(round(pb)) + 1)
        if pb - pa >= min_len:
            cols.append((pa, pb))
    out = []
    for pa, pb in cols:
        prev = []
        done = []
        for y in range(m.shape[0]):
            cur = []
            for a_, b_ in runs_1d(m[y, pa:pb], min_len, gap_px):
                a_ += pa
                b_ += pa
                hit = None
                for g in prev:
                    if abs(a_ - g["a"]) <= 3 and abs(b_ - g["b"]) <= 3:
                        hit = g
                        break
                if hit is not None:
                    hit["rows"].append(y)
                    hit["as"].append(a_)
                    hit["bs"].append(b_)
                    hit["a"], hit["b"] = a_, b_
                    cur.append(hit)
                else:
                    cur.append({"rows": [y], "as": [a_], "bs": [b_], "a": a_, "b": b_})
            for g in prev:
                if g not in cur:
                    done.append(g)
            prev = cur
        done += prev
        for g in done:
            if len(g["rows"]) > 4:
                continue
            c = sum(g["rows"]) / len(g["rows"])
            a_, b_ = float(np.median(g["as"])), float(np.median(g["bs"]))
            if horizontal:
                out.append((c, M.X(a_), M.X(b_)))
            else:
                out.append((c, M.Y(b_), M.Y(a_)))
    return out


def chain_runs(segs, M, horizontal, min_lines=3):
    """間隔が 227.5mm（±15%）で、範囲が重なる線分をつないだ列。segs＝[(c, a_mm, b_mm)]（c は画素）"""
    sp = TREAD / M.k
    tol = sp * 0.15
    ls = sorted(segs)
    used = set()
    runs = []
    for i, s in enumerate(ls):
        if i in used:
            continue
        chain = [i]
        while True:
            last = ls[chain[-1]]
            nxt = None
            for j in range(chain[-1] + 1, len(ls)):
                t = ls[j]
                if t[0] - last[0] > sp + tol:
                    break
                if j in used or abs((t[0] - last[0]) - sp) > tol:
                    continue
                lo, hi = max(last[1], t[1]), min(last[2], t[2])
                la, lb = last[2] - last[1], t[2] - t[1]
                # 踏面の線は、長さ（階段の幅）がそろい、端の位置もそろう
                if hi - lo >= 0.8 * max(la, lb) and abs(la - lb) <= 0.2 * max(la, lb):
                    nxt = j
                    break
            if nxt is None:
                break
            chain.append(nxt)
        if len(chain) >= min_lines:
            for j in chain:
                used.add(j)
            cs = [ls[j][0] for j in chain]
            lo = float(np.median([ls[j][1] for j in chain]))
            hi = float(np.median([ls[j][2] for j in chain]))
            # 両端を延ばす：間隔が合う次の線が、この列の幅（lo〜hi）をおおう物（長くてもよい。入口・出口の線は、隣の列まで続く）
            w = hi - lo
            for direction in (-1, 1):
                while True:
                    edge = (min(cs) if direction < 0 else max(cs))
                    best = None
                    for t in ls:
                        d_ = (t[0] - edge) * direction
                        if 0.55 * sp <= d_ <= sp + tol and t[1] <= lo + 0.25 * w and t[2] >= hi - 0.25 * w and (t[2] - t[1]) <= 2.2 * w:
                            # 間隔が 227.5 に近い線を先に。短い間隔（階段の外周の線）は、その次
                            score = abs(d_ - sp)
                            if best is None or score < best[1]:
                                best = (t, score)
                    if best is None:
                        break
                    t = best[0]
                    cs = cs + [t[0]] if direction > 0 else [t[0]] + cs
                    break   # 階段の端は、外周の線 1 本まで（その外の線は、壁・部屋の線）
            runs.append({"c": cs, "a": lo, "b": hi, "lines": len(cs), "dir": "y" if horizontal else "x"})
    return runs


def find_fans(mask, M):
    """斜めの線が、グリッド（455）の交点に集まる所。斜線は、手すり・壁の面に隠れて、角まで届かないことがある。
    そこで、斜線をのばした直線が角（455 の交点）を通るか（40mm 以内）で見る：角が線分の端の外側 80〜900mm にあること。
    戻り値＝[{corner:[X,Y], n, lines:[((x,y),(x,y))...]}]"""
    ls = cv2.HoughLinesP(mask * 255, 1, np.pi / 360, threshold=18, minLineLength=int(300 / M.k), maxLineGap=6)
    cand = []
    for l in (ls.reshape(-1, 4) if ls is not None else []):
        x1, y1, x2, y2 = (float(v) for v in l)
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 90
        if min(ang, 90 - ang) < 12:
            continue
        cand.append(((M.X(x1), M.Y(y1)), (M.X(x2), M.Y(y2))))
    # 吹抜の × は、2 本の斜線が真ん中で交わる。階段の扇は、1 点（角）から出て、おたがいに交わらない。交わる線は除く
    def cross(a, b):
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = a[0], a[1], b[0], b[1]
        d = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3)
        if abs(d) < 1e-9:
            return False
        t = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / d
        u = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / d
        return 0.12 < t < 0.88 and 0.12 < u < 0.88   # 端でなく、途中で交わる
    keep = []
    for i, a in enumerate(cand):
        if not any(cross(a, b) for j, b in enumerate(cand) if j != i):
            keep.append(a)
    cand = keep
    fans = {}
    for p, q in cand:
        dx, dy = q[0] - p[0], q[1] - p[1]
        L = math.hypot(dx, dy)
        if L < 300:
            continue
        ux, uy = dx / L, dy / L
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        for gx in range(int(mx // 455) - 3, int(mx // 455) + 5):
            for gy in range(int(my // 455) - 3, int(my // 455) + 5):
                cx, cy = gx * 455.0, gy * 455.0
                perp = abs((cx - p[0]) * uy - (cy - p[1]) * ux)
                if perp > 40:
                    continue
                t = (cx - p[0]) * ux + (cy - p[1]) * uy          # 角の、p からの位置（線分に沿って）
                out = -t if t < 0 else (t - L if t > L else 0)    # 線分の外側へ何 mm はみ出しているか
                if 0 <= out <= 600:
                    fans.setdefault((cx, cy), []).append((p, q))
    return [{"corner": [c[0], c[1]], "n": len(v), "lines": v} for c, v in fans.items() if len(v) >= 2]


def merge_collinear(runs, M):
    """同じ向き・同じ幅の帯で、線が続く列を 1 つにする（階段の途中に、トイレの文字・扉の線などが入って、列が分かれる）。
    つなぐ条件：幅方向の範囲が 80% 以上重なり、進む向きの間が、227.5mm の 1.3 倍以内"""
    sp = TREAD / M.k
    out = []
    rs = sorted(runs, key=lambda r: (r["dir"], (r["a"] + r["b"]) / 2, min(r["c"])))
    used = [False] * len(rs)
    for i, r in enumerate(rs):
        if used[i]:
            continue
        cur = dict(r)
        cur["c"] = list(r["c"])
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j, t in enumerate(rs):
                if used[j] or t["dir"] != cur["dir"]:
                    continue
                lo, hi = max(cur["a"], t["a"]), min(cur["b"], t["b"])
                if hi - lo < 0.8 * min(cur["b"] - cur["a"], t["b"] - t["a"]):
                    continue
                gap = min(abs(min(t["c"]) - max(cur["c"])), abs(min(cur["c"]) - max(t["c"])))
                overlap = not (min(t["c"]) > max(cur["c"]) or max(t["c"]) < min(cur["c"]))
                # 間に線が見えない所：部屋名の文字などが線をかくしている。間が 227.5 の整数倍（4 段分まで）なら、同じ階段の続き
                k = round(gap / sp)
                hidden = 2 <= k <= 5 and abs(gap - k * sp) <= 0.2 * sp
                if gap <= 1.3 * sp or overlap or hidden:
                    cs = sorted(set(round(c, 1) for c in cur["c"] + t["c"]))
                    if hidden and not overlap:
                        lo_c, hi_c = (max(cur["c"]), min(t["c"])) if max(cur["c"]) < min(t["c"]) else (max(t["c"]), min(cur["c"]))
                        cs = sorted(set(cs + [round(lo_c + i * (hi_c - lo_c) / k, 1) for i in range(1, k)]))
                    # 間隔が 0.55 sp より狭い線（二重線）は、1 本にする
                    keep = [cs[0]]
                    for c in cs[1:]:
                        if c - keep[-1] >= 0.55 * sp:
                            keep.append(c)
                    cur["c"] = keep
                    cur["lines"] = len(keep)
                    cur["a"], cur["b"] = min(cur["a"], t["a"]), max(cur["b"], t["b"])
                    used[j] = True
                    changed = True
        out.append(cur)
    return out


def run_box_px(r, M):
    """列の外形（画素）(x0, y0, x1, y1)"""
    if r["dir"] == "y":
        xs = [M.px(r["a"]), M.px(r["b"])]
        ys = [min(r["c"]), max(r["c"])]
    else:
        xs = [min(r["c"]), max(r["c"])]
        ys = [M.py(r["b"]), M.py(r["a"])]
    return min(xs), min(ys), max(xs), max(ys)


def wall_gray_share(box, bgr, gray_range):
    """外形の中で、壁の灰色の帯が占める割合（壁の上・外壁の縁を階段と誤って拾った列を落とす）"""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    c = bgr[y0:y1 + 1, x0:x1 + 1]
    if c.size == 0:
        return 0.0
    b, g, r = (c[..., i].astype(int) for i in range(3))
    v = (r + g + b) // 3
    neutral = (np.abs(r - g) <= 10) & (np.abs(g - b) <= 10)
    lo, hi = gray_range
    return float((neutral & (v >= lo) & (v <= hi)).mean())


def label_blobs(box, bgr, pad=24, full=False):
    """階段の外形のまわりにある、段の番号らしい文字のかたまり [(中心 x, 中心 y)]（線を消して、小さな塊を数える。読まない）。
    番号は高さ 7〜18px・幅 3〜28px（2 桁なら 2 つの数字がつながる）"""
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = x1 + pad, y1 + pad
    c = bgr[y0:y1, x0:x1]
    if c.size == 0:
        return []
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    dark = (g < 150).astype(np.uint8)
    lines = np.zeros_like(dark)
    for k in ((16, 1), (1, 16)):
        lines |= cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((k[1], k[0]), np.uint8))
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    digits = dark & (1 - lines)
    merged = cv2.dilate(digits, np.ones((3, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(merged, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if 7 <= h <= 18 and 3 <= w <= 28 and area >= 12:
            if full:
                sub = c[y:y + h, x:x + w].astype(int)
                sat = float((np.abs(sub[..., 0] - sub[..., 1]) + np.abs(sub[..., 1] - sub[..., 2])).min(axis=2).mean()) if False else float((np.abs(sub[..., 2] - sub[..., 1]) + np.abs(sub[..., 1] - sub[..., 0])).mean())
                out.append((float(cen[i][0]) + x0, float(cen[i][1]) + y0, int(w), int(h), sat, int(area)))
            else:
                out.append((float(cen[i][0]) + x0, float(cen[i][1]) + y0))
    return out


def labels_in_runs(blobs, runs, M, pad=4):
    """列の外形の中にある番号の数（段ごとに番号が 1 つ、線と線の間にある）"""
    n = 0
    for cx, cy in blobs:
        for r in runs:
            x0, y0, x1, y1 = run_box_px(r, M)
            if x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad:
                n += 1
                break
    return n


def exclude_judged(mask, det, walls_path, M):
    """壁の帯・窓・建具の帯（判定済みの所）を、細線マスクから除く。階段は最後に判定する"""
    out = mask.copy()
    H, W = out.shape[:2]

    def strip(p1, p2, half_mm):
        (x1, y1), (x2, y2) = p1, p2
        h = half_mm
        if abs(y1 - y2) < abs(x1 - x2):      # 横
            a, b = sorted((x1, x2)); c = (y1 + y2) / 2
            pts = [(a, c - h), (b, c + h)]
        else:
            a, b = sorted((y1, y2)); c = (x1 + x2) / 2
            pts = [(c - h, a), (c + h, b)]
        xs = sorted(M.px(q[0]) for q in pts); ys = sorted(M.py(q[1]) for q in pts)
        x0, x1_, y0, y1_ = int(xs[0]), int(xs[1]) + 1, int(ys[0]), int(ys[1]) + 1
        out[max(0, y0):max(0, y1_), max(0, x0):max(0, x1_)] = 0
    for w in det.get("walls", []):
        strip(w["p1"], w["p2"], 120 if w.get("type") == "exterior" else 75)
    op = walls_path.replace("_walls.json", "_openings.json")
    if os.path.exists(op):
        try:
            for o in json.load(open(op, encoding="utf-8")):
                if o.get("rejected"):
                    continue
                strip(o["p1_mm"], o["p2_mm"], 120)
        except Exception:
            pass
    return out


def opening_boxes(walls_path, M, half_mm=160):
    """壁・窓・建具の判定済みの帯（px の箱）。階段の列がこの中にほぼ収まるなら、階段ではなく建具の線"""
    boxes = []
    op = walls_path.replace("_walls.json", "_openings.json")
    if not os.path.exists(op):
        return boxes
    try:
        for o in json.load(open(op, encoding="utf-8")):
            if o.get("rejected"):
                continue
            (x1, y1), (x2, y2) = o["p1_mm"], o["p2_mm"]
            if abs(y1 - y2) < abs(x1 - x2):
                a, b = sorted((x1, x2)); c = (y1 + y2) / 2
                pts = [(a, c - half_mm), (b, c + half_mm)]
            else:
                a, b = sorted((y1, y2)); c = (x1 + x2) / 2
                pts = [(c - half_mm, a), (c + half_mm, b)]
            xs = sorted(M.px(q[0]) for q in pts); ys = sorted(M.py(q[1]) for q in pts)
            boxes.append((xs[0], ys[0], xs[1], ys[1]))
    except Exception:
        pass
    return boxes


def inside_boxes_share(box, boxes):
    x0, y0, x1, y1 = box
    area = max(1.0, (x1 - x0) * (y1 - y0))
    best = 0.0
    for bx in boxes:
        w = min(x1, bx[2]) - max(x0, bx[0]); h = min(y1, bx[3]) - max(y0, bx[1])
        if w > 0 and h > 0:
            best = max(best, w * h / area)
    return best


def number_sequences(bgr, M, min_n=4, max_n=14):
    """段の番号らしい文字のかたまりが、227.5mm 間隔で一直線に並ぶ所。戻り値＝[{"horizontal", "pts", "n", "box"}]。
    間隔・位置は ±20% / 4px。途中で 1〜3 個抜けても（壁・線に隠れて）つなぐ。多すぎる並び（寸法の数字）は除く"""
    H, W = bgr.shape[:2]
    bl0 = label_blobs((0, 0, W, H), bgr, pad=0, full=True)
    # 数字らしい塊だけ：色がない（緑の木・色付きの絵を除く）、横幅が高さの 0.4〜1.6 倍（点・破線・横長の線を除く）、塊が 2 桁でも高さは 7〜14
    bl = [(b[0], b[1], b[2], b[5]) for b in bl0 if b[4] < 40 and 0.4 <= b[2] / b[3] <= 1.6 and b[3] <= 14]
    sp = 227.5 / M.k
    out = []
    for horiz in (True, False):
        ax = 0 if horiz else 1
        cr = 1 - ax
        used = set()
        for i, p in enumerate(bl):
            if i in used:
                continue
            al = sorted((q for q in bl if abs(q[cr] - p[cr]) <= 4), key=lambda q: q[ax])
            for q in al:
                used.add(bl.index(q))
            ch = [al[0]]
            chains = []
            for q in al[1:]:
                d = q[ax] - ch[-1][ax]
                k = round(d / sp)
                if 1 <= k <= 4 and abs(d - k * sp) <= 0.2 * sp:
                    ch.append(q)
                elif d > sp * 4.5:
                    chains.append(ch)
                    ch = [q]
            chains.append(ch)
            for c in chains:
                ws = [q[2] for q in c]; ar = [q[3] for q in c]
                # 破線（形がどれも同じ）は番号ではない。数字は 1・4・7 など幅・面積が違う
                if len(set(ws)) < 2 and (max(ar) - min(ar)) < 0.15 * max(ar):
                    continue
                if min_n <= len(c) <= max_n:
                    xs = [q[0] for q in c]; ys = [q[1] for q in c]
                    out.append({"horizontal": horiz, "pts": c, "n": len(c),
                                "box": (min(xs) - sp / 2, min(ys) - sp / 2, max(xs) + sp / 2, max(ys) + sp / 2)})
    # 重複（同じ並びの別の拾い方）を除く
    res = []
    for q in sorted(out, key=lambda t: -t["n"]):
        if all(inside_boxes_share(q["box"], [r["box"]]) < 0.6 for r in res):
            res.append(q)
    return res


def inside_building(det, M):
    """外壁の内側かを答える関数（外壁の端点の凸包。外壁の外に階段はない）。外壁が読めなければ、すべて内側"""
    pts = []
    for w in det.get("walls", []):
        if w.get("type") == "exterior":
            for q in (w["p1"], w["p2"]):
                pts.append([M.px(q[0]), M.py(q[1])])
    if len(pts) < 3:
        return lambda x, y: True
    hull = cv2.convexHull(np.array(pts, np.float32))
    return lambda x, y: cv2.pointPolygonTest(hull, (float(x), float(y)), True) >= -6


def group_stairs(runs, fans, M, kpx):
    """近い列・扇（910 以内）をひとまとめにする。戻り値＝[{runs: [...], fans: [...], steps, box}]"""
    items = [("run", i, run_box_px(r, M)) for i, r in enumerate(runs)]
    near = 910.0 / kpx
    for i, f in enumerate(fans):
        cx, cy = M.px(f["corner"][0]), M.py(f["corner"][1])
        # 列の端（外形）から 910 以内にある扇だけ使う。離れた斜線（吹抜の ×・壁の斜め・家具）は階段の扇ではない
        near_run = any(b[0] - near <= cx <= b[2] + near and b[1] - near <= cy <= b[3] + near for k, _, b in items if k == "run")
        if near_run:
            items.append(("fan", i, (cx - 2, cy - 2, cx + 2, cy + 2)))
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][2], items[j][2]
            if a[0] - near <= b[2] and b[0] - near <= a[2] and a[1] - near <= b[3] and b[1] - near <= a[3]:
                parent[find(i)] = find(j)
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(find(i), []).append(it)
    out = []
    for g in groups.values():
        rs = [runs[i] for k, i, _ in g if k == "run"]
        fs = [fans[i] for k, i, _ in g if k == "fan"]
        if not rs:
            continue   # 扇だけ（吹抜の × など）は階段にしない
        steps = sum(r["lines"] - 1 for r in rs)
        bx = (min(b[0] for _, _, b in g), min(b[1] for _, _, b in g), max(b[2] for _, _, b in g), max(b[3] for _, _, b in g))
        out.append({"runs": rs, "fans": fs, "steps": steps, "box": bx})
        if steps > 14 and len(rs) > 1 and not fs:
            # 段数が多すぎる＝別の物（扉の線など）が混ざった。列を 1 つずつの候補にも出す
            for r in rs:
                if r["lines"] - 1 < 10:
                    continue
                out.append({"runs": [r], "fans": [], "steps": r["lines"] - 1, "box": run_box_px(r, M)})
    return out


def read_up_dn(bgr, box, M, pad=90):
    """階段のまわりの「UP」「DN」の文字（RapidOCR）。戻り値＝("UP"|"DN", (px_x, px_y)) か None。読めなければ None"""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return None
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = x1 + pad, y1 + pad
    c = bgr[y0:y1, x0:x1]
    if c.size == 0:
        return None
    sc = 3
    big0 = cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    H3, W3 = big0.shape[:2]
    best = None
    # 文字は横書きとは限らない（縦の壁の階段は、下から上へ書く）。0°・左へ 90°・右へ 90° で読む
    for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        big = big0 if rot is None else cv2.rotate(big0, rot)
        try:
            res, _ = RapidOCR()(big)
        except Exception:
            continue
        for bx, t, cf in res or []:
            tt = t.replace(" ", "").upper().replace("0N", "DN").replace("ON", "DN")
            if tt in ("UP", "DN"):
                cx = sum(q[0] for q in bx) / 4
                cy = sum(q[1] for q in bx) / 4
                if rot == cv2.ROTATE_90_CLOCKWISE:      # 回した後の (cx, cy) → 元の座標
                    cx, cy = cy, H3 - cx
                elif rot == cv2.ROTATE_90_COUNTERCLOCKWISE:
                    cx, cy = W3 - cy, cx
                best = (tt, (cx / sc + x0, cy / sc + y0))
                break
        if best:
            break
    return best


def straight_cells(g, M, label):
    """列が 1 つだけ（廻り段なし）のまっすぐな階段 → plan-interchange の階段（cells 1 つ）。
    進む向きは、UP・DN の文字のある側を上り始めとする（UP の文字＝この階の床から上る＝上がり始め。DN の文字＝この階の床に近い端。
    DN は、下の階から見た上がり始めが反対の端になるので、反対向きにする）。文字が読めなければ、上向き・右向き"""
    r = g["runs"][0]
    steps = r["lines"] - 1
    cs = sorted(r["c"])
    if r["dir"] == "y":       # 横の線の列：進む向きは y
        ys = [M.Y(c) for c in cs]
        lo, hi = min(ys), max(ys)
        xm = (r["a"] + r["b"]) / 2
        col = math.floor(xm / G) * G
        at, along = [col, lo], (0, 1)
        lab_pos = None if label is None else (M.Y(label[1][1]),)
    else:
        xs = [M.X(c) for c in cs]
        lo, hi = min(xs), max(xs)
        ym = (r["a"] + r["b"]) / 2
        row = math.floor(ym / G) * G
        at, along = [lo, row], (1, 0)
        lab_pos = None if label is None else (M.X(label[1][0]),)
    din = list(along)
    if label is not None:
        near_lo = abs(lab_pos[0] - lo) < abs(lab_pos[0] - hi)   # 文字は lo の側にあるか
        start_low = near_lo if label[0] == "UP" else (not near_lo)   # UP：文字の側が上がり始め。DN：反対側
        if not start_low:
            din = [-along[0], -along[1]]
    cell = {"at": [round(at[0], 1), round(at[1], 1)], "kind": "straight", "steps": steps, "len": round(steps * TREAD, 1)}
    cell["dir"] = din
    return {"id": "s1", "start": cell["at"], "cells": [cell], "source": "reading", "label": label[0] if label else None}


def _box_cell(at_along_far, du, col, dep, vertical_travel):
    pass


def u_cells(g, M, label, fan_lines):
    """U 字（折り返し）の階段：平行な列が 2 つ、扇が 1 つのグリッドの角に集まる。戻り値＝plan-interchange の階段 か None。
    マス：[列 1（まっすぐ）, 廻り A, 廻り B, 列 2（まっすぐ）]。廻りの段数は、斜線の本数（斜線 n 本＝廻り n+1 段。0 本は踊り場）"""
    rs = g["runs"]
    if len(rs) != 2 or rs[0]["dir"] != rs[1]["dir"] or not g["fans"]:
        return None
    vertical = rs[0]["dir"] == "y"        # 進む向きが y（横の線の列）か x
    # 扇の角：列のあいだ・端の近くにある交点
    f = max(g["fans"], key=lambda q: q["n"])
    cx, cy = f["corner"]
    def along(P):   # 進む向きの座標
        return P[1] if vertical else P[0]
    def across(P):
        return P[0] if vertical else P[1]
    cols = []
    for r in rs:
        ctr = (r["a"] + r["b"]) / 2          # 幅方向の中心（mm）
        lines = sorted(M.Y(c) if vertical else M.X(c) for c in r["c"])
        cols.append((math.floor(ctr / G) * G, lines))
    if cols[0][0] == cols[1][0]:
        return None
    # 角の、進む向きの座標。列の端のうち、角に近い側が「廻り段の側」
    Cal = cy if vertical else cx
    (c1, l1), (c2, l2) = cols
    def far(lines):   # 角から遠い端の線
        return lines[0] if abs(lines[0] - Cal) > abs(lines[-1] - Cal) else lines[-1]
    f1, f2 = far(l1), far(l2)
    sgn = 1 if f1 > Cal else -1             # 列が角から伸びる向き（列 1）。廻り段は、角のこちら側と反対に出る
    # 廻りの行：角から、列と反対向きに 910 
    wind_lo = Cal - G if sgn > 0 else Cal
    # 斜線を、廻り A（列 1 の側）・廻り B（列 2 の側）に分ける
    nA = nB = 0
    colmid = (c1 + G / 2, c2 + G / 2)
    for e, o in f["lines"]:
        mx = (M.X(M.px(e[0])) if False else (e[0] + o[0]) / 2, (e[1] + o[1]) / 2)
        a_ = mx[0] if vertical else mx[1]       # 幅方向の座標
        if abs(a_ - colmid[0]) < abs(a_ - colmid[1]):
            nA += 1
        else:
            nB += 1
    kA = "winder3" if nA >= 2 else "winder2" if nA == 1 else "landing"
    kB = "winder3" if nB >= 2 else "winder2" if nB == 1 else "landing"
    s1 = max(1, int(round(abs(f1 - Cal) / TREAD)))
    s2 = max(1, int(round(abs(f2 - Cal) / TREAD)))
    u = (0, sgn * -1) if vertical else (-sgn, 0)   # 列 1 を、角へ向かって進む向き
    # 列 1 の入口の端は f1、角は Cal。進む向きの単位 u
    def straight(col_at, far_along, steps, du):
        dep = steps * TREAD
        if vertical:
            lo = min(far_along, Cal)
            return {"at": [col_at, round(lo, 1)], "kind": "straight", "steps": steps, "len": round(dep, 1), "dir": list(du)}
        lo = min(far_along, Cal)
        return {"at": [round(lo, 1), col_at], "kind": "straight", "steps": steps, "len": round(dep, 1), "dir": list(du)}
    def cell(col_at, row_at):
        return [col_at, row_at] if vertical else [row_at, col_at]
    # 列 1 → 廻り A → 廻り B → 列 2
    dv = (1 if c2 > c1 else -1)                 # 列 1 から列 2 への向き（幅方向）
    v = (dv, 0) if vertical else (0, dv)
    cells = []
    cells.append(straight(c1, f1, s1, u))
    cells.append({"at": cell(c1, wind_lo), "kind": kA})
    cells.append({"at": cell(c2, wind_lo), "kind": kB})
    c2cell = straight(c2, f2, s2, (-u[0], -u[1]))
    cells.append(c2cell)
    # 列 2 の at：廻り B の外へ続く列。廻り B の出る向きは -u
    if vertical:
        c2cell["at"] = [c2, round(min(f2, Cal) if True else 0, 1)]
    cells[-1]["out"] = list(-1 * np.array(u)) if False else None
    if cells[-1].get("out") is None:
        cells[-1].pop("out", None)
    st = {"id": "s1", "start": cells[0]["at"], "cells": cells, "source": "reading", "label": label[0] if label else None,
          "pattern": "U", "steps_total": s1 + s2 + (3 if kA == "winder3" else 2 if kA == "winder2" else 1) + (3 if kB == "winder3" else 2 if kB == "winder2" else 1)}
    # UP・DN：文字の側が、この階の床に近い端。UP なら、文字に近い列から上り始める。DN なら、文字から遠い列から
    if label is not None:
        lp = (M.Y(label[1][1]) if vertical else M.X(label[1][0]), M.X(label[1][0]) if vertical else M.Y(label[1][1]))   # (進む向きの座標, 幅方向の座標)
        d1 = abs(lp[1] - (c1 + G / 2)) + 0.2 * abs(lp[0] - f1)
        d2 = abs(lp[1] - (c2 + G / 2)) + 0.2 * abs(lp[0] - f2)
        first_is_near = d1 < d2          # 列 1 のほうが文字に近い
        start_with_1 = first_is_near if label[0] == "UP" else (not first_is_near)
        if not start_with_1:
            st["cells"] = list(reversed(st["cells"]))
            for c_ in st["cells"]:
                if c_["kind"] == "straight":
                    c_["dir"] = [-c_["dir"][0], -c_["dir"][1]]
            st["start"] = st["cells"][0]["at"]
    return st


def main():
    img_path, walls_path, cfg_path, prefix = sys.argv[1:5]
    bgr = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
    det = json.load(open(walls_path, encoding="utf-8"))
    M = Map(det)
    mask = thin_dark(bgr)
    if os.environ.get("STAIR_EXCLUDE") == "1":
        mask = exclude_judged(mask, det, walls_path, M)   # 壁・窓・建具で判定済みの画素は、階段の線に使わない
    runs = []
    for horizontal in (True, False):
        runs += chain_runs(free_segments(mask, M, horizontal), M, horizontal)
    fans = find_fans(mask, M)
    gr = det.get("gray_range", (176, 200))
    gm = (gr[0] - 20, gr[1] + 20)
    runs = merge_collinear(runs, M)
    runs = [r for r in runs if wall_gray_share(run_box_px(r, M), bgr, gm) < 0.25]   # 壁の上・外壁の縁の列は、階段ではない
    inb = inside_building(det, M)
    def _c(b):
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    runs = [r for r in runs if inb(*_c(run_box_px(r, M)))]
    fans = [f for f in fans if inb(M.px(f["corner"][0]), M.py(f["corner"][1]))]
    ob = opening_boxes(walls_path, M)
    runs = [r for r in runs if inside_boxes_share(run_box_px(r, M), ob) < 0.5]   # 窓・建具の帯の中の線は、階段ではない
    groups = group_stairs(runs, fans, M, M.k)
    groups = [g for g in groups if g["steps"] >= 3]
    for g in groups:
        bl = label_blobs(g["box"], bgr)
        g["labels"] = len(bl)
        g["labels_in"] = labels_in_runs(bl, g["runs"], M)
    # 階段の判定：段数 3〜14、列の中に段の番号らしい文字が、段数の 35%（最低 3）以上ある（部屋名の文字が、番号を隠すことがある）（番号は、段ごとに線と線の間に 1 つ書いてある）
    groups = [g for g in groups if g["steps"] <= 14 and g["labels_in"] >= max(3, 0.35 * g["steps"])]
    # 番号の並び（階段の「種」）：線で見つからなかった階段を足す。線の候補と重なるなら、番号の数を記録する
    seeds = number_sequences(bgr, M)
    seeds = [q for q in seeds if inb(*_c(q["box"]))]
    for q in seeds:
        hit = [g for g in groups if inside_boxes_share(q["box"], [g["box"]]) > 0.3 or inside_boxes_share(g["box"], [q["box"]]) > 0.3]
        if hit:
            for g in hit:
                g["seed_n"] = max(g.get("seed_n", 0), q["n"])
        elif q["n"] >= 7:   # 線の候補と重ならない並びは、7 つ以上だけ（4〜6 は破線・縞に当たることがある）
            groups.append({"runs": [], "fans": [], "steps": q["n"], "box": q["box"], "labels": q["n"], "labels_in": q["n"], "seed": True, "seed_n": q["n"]})
    img = cv2.addWeighted(bgr, 0.5, np.full_like(bgr, 255), 0.5, 0)
    for r in runs:
        if r["dir"] == "y":
            p0 = (int(M.px(r["a"])), int(min(r["c"])))
            p1 = (int(M.px(r["b"])), int(max(r["c"])))
        else:
            p0 = (int(min(r["c"])), int(M.py(r["b"])))
            p1 = (int(max(r["c"])), int(M.py(r["a"])))
        cv2.rectangle(img, p0, p1, (0, 0, 220), 2)
        cv2.putText(img, str(r["lines"] - 1), (min(p0[0], p1[0]) + 2, min(p0[1], p1[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    for f in fans:
        c = (int(M.px(f["corner"][0])), int(M.py(f["corner"][1])))
        cv2.circle(img, c, 6, (200, 0, 0), 2)
        for e, o in f["lines"]:
            cv2.line(img, (int(M.px(e[0])), int(M.py(e[1]))), (int(M.px(o[0])), int(M.py(o[1]))), (200, 80, 0), 1)
    for gi, g in enumerate(groups, 1):
        x0, y0, x1, y1 = (int(v) for v in g["box"])
        cv2.rectangle(img, (x0 - 12, y0 - 12), (x1 + 12, y1 + 12), (0, 140, 240) if g.get("seed") else (0, 160, 0), 3)
        cv2.putText(img, f"{gi}: {g['steps']}/{g['labels_in']}" + (f" 番号{g['seed_n']}" if g.get("seed_n") else ""), (x0 - 10, y0 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 0), 2)
    stairs = []
    walls_mm = [{"kind": w["type"], "p1": w["p1"], "p2": w["p2"], "outside": w.get("outside")} for w in det.get("walls", [])]
    for g in groups:
        if len(g["runs"]) == 2 and g["fans"]:
            lab = read_up_dn(bgr, g["box"], M)
            st = None
            try:
                st = u_cells(g, M, lab, None)
            except Exception as e:
                print("U 字を作れなかった:", repr(e))
            if st:
                stairs.append(st)
                try:
                    import plan_stairs
                    ls, arrow, circ, txt = plan_stairs.stair_geometry(st, walls_mm)
                    for p_, q_ in ls + arrow:
                        cv2.line(img, (int(M.px(p_[0])), int(M.py(p_[1]))), (int(M.px(q_[0])), int(M.py(q_[1]))), (200, 0, 160), 1, cv2.LINE_AA)
                except Exception as e:
                    print("描けなかった:", repr(e))
        if len(g["runs"]) == 1 and not g["fans"]:
            lab = read_up_dn(bgr, g["box"], M)
            st = straight_cells(g, M, lab)
            stairs.append(st)
            try:
                import plan_stairs
                ls, arrow, circ, txt = plan_stairs.stair_geometry(st, walls_mm)
                for p_, q_ in ls + arrow:
                    cv2.line(img, (int(M.px(p_[0])), int(M.py(p_[1]))), (int(M.px(q_[0])), int(M.py(q_[1]))), (200, 0, 160), 1, cv2.LINE_AA)
            except Exception as e:
                print("描けなかった:", repr(e))
    cv2.imencode(".png", img)[1].tofile(prefix + "_階段の確認.png")
    json.dump({"runs": runs, "fans": [{"corner": f["corner"], "n": f["n"]} for f in fans],
               "stairs_out": stairs, "groups": [{"steps": g["steps"], "labels": g["labels"], "labels_in": g["labels_in"], "seed": bool(g.get("seed")), "seed_n": g.get("seed_n", 0), "box_px": list(g["box"]), "runs": len(g["runs"]), "fans": len(g["fans"])} for g in groups], "stairs": []},
              open(prefix + "_階段.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"列 {len(runs)} 個、扇 {len(fans)} 個、階段の候補 {len(groups)} 個", [(g["steps"], g["labels_in"], g["labels"]) for g in groups])


if __name__ == "__main__":
    main()
