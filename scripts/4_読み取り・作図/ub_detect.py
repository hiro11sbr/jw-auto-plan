"""ユニットバス（UB）の位置・浴槽の向き・ドアを、元の画像から読む（user 11/16）。

usage: ub_detect.py <plan.png> <中間データの階のprefix> <config.json>
  → <prefix>_UB.json : [{"center_mm", "tub", "door", "door_end", "door_line_mm", "door_span_mm",
                         "hinge_mm", "round", "inner_mm", "score"}]
  向きはどれも図の向きの単位ベクトル（+x＝右、+y＝上）。
  - tub：UB の中心から見て、浴槽が付いている壁の向き
  - door：ドアのある壁の向き。door_end：その壁の上で、ドアが UB の中心からずれている向き
  - round：浴槽の丸い側の向き
  - center_mm：UB を囲む壁芯の真ん中（UB の部品の外形の中心をここに置く）

見つけ方（5プランで確かめた、11/16）：
  浴槽の区画＝洗い場と仕切り線で分かれた 1500〜1750 × 620〜820mm の白い長方形で、中に浴槽
  （1000〜1550 × 400〜780mm の線のかたまり）があるもの。外側が壁（灰色）でない辺が仕切り線。
  仕切り線から洗い場の向こうの壁までで UB の内側の四角。その4辺の外で壁の帯が 550mm 以上
  途切れる所がドアで、吊元は円弧が描いてある側の端（円弧の当たり 100% 対 48% 以下）。
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[0:0] = [str(p) for p in Path(__file__).resolve().parent.parent.glob("[345]_*")]
import spec  # noqa: E402
from opening_detect import Mapper  # noqa: E402

DIRS = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # 画像の向き（上・下・左・右）


def grayish(v):
    return (v >= 165) & (v <= 215)


def closed_loop(mask, st):
    """浴槽の線は閉じた輪（中が空いている）。外枠の面積の 45% 以上の穴があること（くっついた線の束・壁の一部を除く）"""
    x, y, w, h = st[0], st[1], st[2], st[3]
    m = mask[y:y + h, x:x + w].astype(np.uint8)
    m = cv2.copyMakeBorder(cv2.dilate(m, np.ones((3, 3), np.uint8)), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)   # 線のすき間をふさぐ
    cs, hr = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return any(hr[0][k][3] >= 0 and cv2.contourArea(c) >= 0.45 * w * h for k, c in enumerate(cs))


def finish_doors(v, dark, wall, mmpp, res):
    for r in res:
        r["doors"] = find_doors(v, dark, wall, mmpp, r["ub"])
    return res


def detect_rooms(v, dark_unused, mmpp, ucfg):
    """A's など、壁が濃い塗りで浴槽が細い線の図：UB の内側＝壁に囲まれた白い四角（1400〜1900 × 〜2400mm）で、
    中に浴槽の線のかたまり（1000〜1550 × 400〜780mm）と、浴槽と洗い場を分ける長い仕切り線がある。"""
    H, W = v.shape
    line = (v < ucfg.get("line_max", 215)).astype(np.uint8)
    line_v = cv2.dilate(line, np.ones((9, 1), np.uint8))   # 少し傾いた仕切り線も、1行にそろえて見る
    line_h = cv2.dilate(line, np.ones((1, 9), np.uint8))
    cs, hier = cv2.findContours((v < ucfg.get("room_dark_max", 190)).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    res = []
    for k, c in enumerate(cs):
        if hier[0][k][3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ew, eh = w * mmpp, h * mmpp
        if not (1400 <= min(ew, eh) <= 1900 and max(ew, eh) <= 2400 and cv2.contourArea(c) / (w * h) > 0.9):
            continue
        # 仕切り線：部屋の幅（高さ）の 85% 以上を灰色の線でふさぐ行（列）。壁から 500〜1000mm の所。
        # 4方向とも試し、仕切り線の壁側に浴槽の線のかたまりがある向きを選ぶ（真ん中の仕切りは、どちらの側も候補）
        cands = []
        for dx, dy in DIRS:
            for t in range(int(500 / mmpp), int(1000 / mmpp)):
                if dy:
                    yy = y + t if dy > 0 else y + h - t
                    ok = line_v[yy, x + 3:x + w - 3].mean() >= 0.85
                else:
                    xx = x + t if dx > 0 else x + w - t
                    ok = line_h[y + 3:y + h - 3, xx].mean() >= 0.85
                if ok:
                    cands.append((t, (dx, dy)))
                    break
        pick = None
        for t, (tdx, tdy) in cands:
            g = 4   # 仕切り線そのものは除く
            if tdy:
                ya, yb = (y, y + t - g) if tdy > 0 else (y + h - t + g, y + h)
                xa, xb = x, x + w
            else:
                xa, xb = (x, x + t - g) if tdx > 0 else (x + w - t + g, x + w)
                ya, yb = y, y + h
            mg = 4   # 壁の縁（ぼけた灰色）を除く
            xa, ya, xb, yb = max(xa, x + mg), max(ya, y + mg), min(xb, x + w - mg), min(yb, y + h - mg)
            sub = ((v[ya:yb, xa:xb] >= 120) & (v[ya:yb, xa:xb] < 215)).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
            tubs = [i for i in range(1, n) if 1000 <= max(st[i][2], st[i][3]) * mmpp <= 1600
                    and 400 <= min(st[i][2], st[i][3]) * mmpp <= 800]
            if tubs:
                area = max(st[i][2] * st[i][3] for i in tubs)
                if pick is None or area > pick[0]:
                    pick = (area, t, tdx, tdy, xa, ya, n, lab, st, tubs)
        if pick is None:
            continue
        _a, t, tdx, tdy, xa, ya, n, lab, st, tubs = pick
        j = max(tubs, key=lambda i: st[i][2] * st[i][3])
        a, b, ww, hh = st[j][0] + xa, st[j][1] + ya, st[j][2], st[j][3]
        sub_ = (lab[st[j][1]:st[j][1] + hh, st[j][0]:st[j][0] + ww] == j)
        if ww <= hh:
            sub_ = sub_.T
        n_ = sub_.shape[0]
        lo_ = np.array([np.flatnonzero(sub_[i])[0] if sub_[i].any() else 999 for i in range(n_)])
        hi_ = np.array([np.flatnonzero(sub_[i])[-1] if sub_[i].any() else -1 for i in range(n_)])
        cen = slice(int(n_ * 0.4), int(n_ * 0.6) + 1)
        edg = list(range(int(n_ * 0.12), int(n_ * 0.25) + 1)) + list(range(int(n_ * 0.75), int(n_ * 0.88) + 1))
        b0 = np.median(lo_[edg]) - np.median(lo_[cen])
        b1 = np.median(hi_[cen]) - np.median(hi_[edg])
        if ww > hh:
            rnd = (-1, 0) if b0 > b1 else (1, 0)
        else:
            rnd = (0, -1) if b0 > b1 else (0, 1)
        sep = (tdx, tdy)    # 浴槽から洗い場へ向かう向き（tdx,tdy は「壁から測った側」＝浴槽の壁側の反対）
        res.append(dict(ub=(x, y, x + w, y + h), sep=sep, tub_box=(a, b, a + ww, b + hh), round=rnd, doors=[]))
    return res


def find_doors(v, dark, wall, mmpp, ub):
    H, W = v.shape
    # ドア：UB の4辺の外で、壁の帯が 550mm 以上途切れる所。吊元＝円弧のある端
    doors = []
    X0, Y0, X1, Y1 = ub
    for d in DIRS:
        ddx, ddy = d
        if ddy:
            line = Y0 - 6 if ddy < 0 else Y1 + 5
            prof = wall(v[line - 2:line + 3, X0:X1]).mean(0) > 0.5
            base = X0
        else:
            line = X0 - 6 if ddx < 0 else X1 + 5
            prof = wall(v[Y0:Y1, line - 2:line + 3]).mean(1) > 0.5
            base = Y0
        m_ = np.concatenate(([0], (~prof).astype(int), [0]))
        st, en = np.flatnonzero(np.diff(m_) == 1), np.flatnonzero(np.diff(m_) == -1)
        face = (Y0 if ddy < 0 else Y1) if ddy else (X0 if ddx < 0 else X1)
        for s_, e_ in zip(st, en):
            r = e_ - s_
            if r * mmpp < 550:
                continue
            per = {}
            for hinge in (s_, e_):
                sgn = 1 if hinge == s_ else -1
                best = 0.0
                for o in range(0, 9):
                    for rr in range(int(0.6 * r), r + 1):
                        hits = 0
                        angs = np.linspace(math.radians(20), math.radians(70), 25)
                        for ang in angs:
                            along = hinge + sgn * (o + rr * math.cos(ang))
                            into = rr * math.sin(ang)
                            qx, qy = (base + along, face - ddy * into) if ddy else (face - ddx * into, base + along)
                            qx, qy = int(round(qx)), int(round(qy))
                            if 0 <= qx < W and 0 <= qy < H and dark[max(0, qy - 1):qy + 2, max(0, qx - 1):qx + 2].any():
                                hits += 1
                        best = max(best, hits / len(angs))
                per[int(hinge)] = best
            hg = max(per, key=per.get)
            doors.append((d, base + s_, base + e_, base + hg, per[hg], min(per.values())))
    return doors


def detect(img, mmpp, ucfg=None):
    """画像の上の UB（px）。[{ub:(X0,Y0,X1,Y1), sep, tub_box, round, doors:[(dir, s, e, hinge, score)]}]"""
    ucfg = ucfg or {}
    v = img.astype(int).mean(2)
    wl, wh = ucfg.get("wall_band", (165, 215))   # 壁の帯の明るさ（A's は濃い壁なので 0〜110）
    wall = lambda a: (a >= wl) & (a <= wh)  # noqa: E731
    dark = v < ucfg.get("dark_max", 140)
    H, W = v.shape
    if ucfg.get("room_mode"):
        res = detect_rooms(v, dark, mmpp, ucfg)
        return finish_doors(v, dark, wall, mmpp, res)
    cs, hier = cv2.findContours(dark.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    boxes = [cv2.boundingRect(c) for c in cs]
    res = []
    for k, c in enumerate(cs):
        if hier[0][k][3] < 0:
            continue
        x, y, w, h = boxes[k]
        L, S = max(w, h) * mmpp, min(w, h) * mmpp
        if not (1500 <= L <= 1750 and 620 <= S <= 820 and cv2.contourArea(c) / (w * h) > 0.95):
            continue
        tubs = [j for j, (a, b, ww, hh) in enumerate(boxes) if hier[0][j][3] < 0 and j != k
                and a >= x and b >= y and a + ww <= x + w and b + hh <= y + h
                and 1000 <= max(ww, hh) * mmpp <= 1550 and 400 <= min(ww, hh) * mmpp <= 780]
        if not tubs:
            continue

        def out_gray(dx, dy):
            if dy:
                yy = (y - 6) if dy < 0 else (y + h + 5)
                strip = v[max(0, yy - 2):yy + 3, x + 5:x + w - 5]
            else:
                xx = (x - 6) if dx < 0 else (x + w + 5)
                strip = v[y + 5:y + h - 5, max(0, xx - 2):xx + 3]
            return grayish(strip).mean() if strip.size else 1.0
        sep = min(DIRS, key=lambda d: out_gray(*d))
        dx, dy = sep
        depths = []
        for f in np.linspace(0.2, 0.8, 7):
            px, py = (x + f * w, y + h if dy > 0 else y) if dy else (x + w if dx > 0 else x, y + f * h)
            for t in range(4, int(2200 / mmpp)):
                qx, qy = int(px + dx * t), int(py + dy * t)
                if not (0 <= qx < W and 0 <= qy < H):
                    break
                if grayish(v[max(0, qy - 1):qy + 2, max(0, qx - 1):qx + 2]).mean() > 0.8:
                    depths.append(t)
                    break
        if not depths:
            continue
        t_wall = int(np.median(depths))
        if dy > 0:
            ub = (x, y, x + w, y + h + t_wall)
        elif dy < 0:
            ub = (x, y - t_wall, x + w, y + h)
        elif dx > 0:
            ub = (x, y, x + w + t_wall, y + h)
        else:
            ub = (x - t_wall, y, x + w, y + h)
        # 内側の大きさ：1616 は 1400〜1900 角、1621（壁芯 2275×1820）は長い辺が 2400 まで（11/16）
        ew_, eh_ = (ub[2] - ub[0]) * mmpp, (ub[3] - ub[1]) * mmpp
        if not (1400 <= min(ew_, eh_) <= 1900 and max(ew_, eh_) <= 2400):
            continue
        # 浴槽の丸い側：外の線が真ん中でふくらむ端
        j = max(tubs, key=lambda j: boxes[j][2] * boxes[j][3])
        a, b, ww, hh = boxes[j]
        sub_ = dark[b:b + hh, a:a + ww]
        if ww <= hh:
            sub_ = sub_.T
        n_ = sub_.shape[0]
        lo_ = np.array([np.flatnonzero(sub_[i])[0] if sub_[i].any() else 999 for i in range(n_)])
        hi_ = np.array([np.flatnonzero(sub_[i])[-1] if sub_[i].any() else -1 for i in range(n_)])
        cen = slice(int(n_ * 0.4), int(n_ * 0.6) + 1)
        edg = list(range(int(n_ * 0.12), int(n_ * 0.25) + 1)) + list(range(int(n_ * 0.75), int(n_ * 0.88) + 1))
        b0 = np.median(lo_[edg]) - np.median(lo_[cen])
        b1 = np.median(hi_[cen]) - np.median(hi_[edg])
        if ww > hh:
            rnd = (-1, 0) if b0 > b1 else (1, 0)
        else:
            rnd = (0, -1) if b0 > b1 else (0, 1)
        doors = find_doors(v, dark, wall, mmpp, ub)
        res.append(dict(ub=ub, sep=sep, tub_box=(a, b, a + ww, b + hh), round=rnd, doors=doors))
    return res


def to_mm_dir(d):
    """画像の向き（+y が下）→ 図の向き（+y が上）"""
    return (d[0], -d[1])


def main():
    img_p, pre, cfgp = sys.argv[1:4]
    cfg = spec.load_cfg(cfgp)
    det = json.load(open(f"{pre}_walls.json", encoding="utf-8"))
    M = Mapper(det, cfg["input"]["grid_mm"])
    img = cv2.imdecode(np.fromfile(img_p, np.uint8), cv2.IMREAD_COLOR)
    walls = []
    for w in det["walls"]:
        (x1, y1), (x2, y2) = w["p1"], w["p2"]
        if abs(y1 - y2) < 1:
            walls.append((True, y1, min(x1, x2), max(x1, x2)))
        elif abs(x1 - x2) < 1:
            walls.append((False, x1, min(y1, y2), max(y1, y2)))
    out = []
    for r in detect(img, det["mm_per_px"], cfg.get("ub_detection")):
        X0, Y0, X1, Y1 = r["ub"]
        xa, xb = sorted((M.xmm(X0), M.xmm(X1)))
        ya, yb = sorted((M.ymm(Y0), M.ymm(Y1)))
        cxm, cym = (xa + xb) / 2, (ya + yb) / 2

        def wall_line(h, edge, sgn, lo, hi):
            """UB の辺の外（sgn の向き）で、いちばん近い壁芯（300mm 以内）。辺の範囲 lo〜hi と 300mm 以上重なる壁。
            （ドアの所で壁が途切れていても、その両側の壁を使う。プラン6 1F で、真ん中がドアの隙間に入って
            壁が見つからなかった、11/16）"""
            c_ = [ln for hh, ln, a, b in walls if hh == h and min(b, hi) - max(a, lo) >= 300
                  and 0 <= (ln - edge) * sgn <= 300]
            return min(c_, key=lambda ln: abs(ln - edge)) if c_ else None
        L_ = wall_line(False, xa, -1, ya, yb)
        R_ = wall_line(False, xb, 1, ya, yb)
        B_ = wall_line(True, ya, -1, xa, xb)
        T_ = wall_line(True, yb, 1, xa, xb)
        cx_ = (L_ + R_) / 2 if L_ is not None and R_ is not None else cxm
        cy_ = (B_ + T_) / 2 if B_ is not None and T_ is not None else cym
        tub = to_mm_dir((-r["sep"][0], -r["sep"][1]))
        # ドアの円弧の当たりの下限（A's の UB ドアは折戸で円弧がない。壁の切れ目だけで使う、user 12/9）
        doors = [d for d in r["doors"] if d[4] >= (cfg.get("ub_detection") or {}).get("door_min_score", 0.6)]
        if not doors:
            print(f"UB @({cx_:.0f},{cy_:.0f})：ドアの円弧が見つからない（UB は置き、ドアの開口は作らない）")
        dr = max(doors, key=lambda d: d[4]) if doors else None
        item = {"center_mm": [round(cx_, 1), round(cy_, 1)], "inner_mm": [round(xb - xa), round(yb - ya)],
                "tub": list(tub), "round": list(to_mm_dir(r["round"]))}
        if dr:
            d, s_, e_, hg, sc, other = dr
            dd = to_mm_dir(d)
            h = dd[1] != 0  # ドアの壁が横（上か下）
            if h:
                a_, b_ = sorted((M.xmm(s_), M.xmm(e_)))
                hinge = M.xmm(hg)
                line = T_ if dd[1] > 0 else B_
                mid_, c0 = (a_ + b_) / 2, cx_
            else:
                a_, b_ = sorted((M.ymm(s_), M.ymm(e_)))
                hinge = M.ymm(hg)
                line = R_ if dd[0] > 0 else L_
                mid_, c0 = (a_ + b_) / 2, cy_
            if line is None:
                # 壁が見つからないと、ドアの開口を切れず、UB の位置も内側の真ん中になる。黙って流さない（プラン6 1F、11/16）
                print(f"UB @({cx_:.0f},{cy_:.0f})：ドアの側の壁（UB の辺から 300mm 以内）が見つからない。ドアの開口は切れない")
            sgn = 1 if mid_ >= c0 else -1
            item.update({"door": list(dd), "door_end": [sgn, 0] if h else [0, sgn], "door_horizontal": h,
                         "door_line_mm": line, "door_span_mm": [round(a_, 1), round(b_, 1)],
                         "hinge_mm": round(hinge, 1), "score": [round(sc, 2), round(other, 2)]})
        out.append(item)
        print(f"UB @({cx_:.0f},{cy_:.0f}) 浴槽{tuple(tub)} 丸{tuple(item['round'])} ドア{tuple(item.get('door', ()))}"
              f" {item.get('door_span_mm')} 吊元{item.get('hinge_mm')}")
    json.dump(out, open(f"{pre}_UB.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if (cfg.get("ub_detection") or {}).get("mark_openings") and Path(f"{pre}_openings.json").exists():
        # UB のドアの所の建具を UB ドアにする（A's：UB ドアは折戸で、建具の読み取りでは引戸などになる。
        # ウォークインホームは建具の読み取りで UB ドアと分かる。user 12/9）
        ops = json.load(open(f"{pre}_openings.json", encoding="utf-8"))
        n_ = 0
        for u in out:
            if not u.get("door") or u.get("door_line_mm") is None:
                continue
            a_, b_ = u["door_span_mm"]
            k_ = 1 if u["door_horizontal"] else 0  # 線の位置の座標
            for o in ops:
                if o.get("rejected") or o["horizontal"] != u["door_horizontal"] or abs(o["p1_mm"][k_] - u["door_line_mm"]) > 1:
                    continue
                lo_, hi_ = sorted((o["p1_mm"][1 - k_], o["p2_mm"][1 - k_]))
                if min(hi_, b_) - max(lo_, a_) > 0.5 * (b_ - a_):
                    o["kind_before_ub"], o["kind"] = o["kind"], "ub_door"
                    o["pocket"], o["outset"] = None, False
                    # 幅は UB のドアの所だけ（引戸と読んだ時の戸袋を含めない。含めると UB の壁が家具の線として消えた）
                    m0, m1 = o["p1_mm"][1 - k_], o["p2_mm"][1 - k_]
                    q0, q1 = (o["px"][0], o["px"][1]) if o["horizontal"] else (o["px"][1], o["px"][0])  # 画像の y は下向き
                    to_px = lambda m: q0 + (m - m0) * (q1 - q0) / (m1 - m0) if m1 != m0 else q0
                    o["p1_mm"][1 - k_], o["p2_mm"][1 - k_] = a_, b_
                    o["px"][0], o["px"][1] = sorted((int(round(to_px(a_))), int(round(to_px(b_)))))
                    o["width_mm"] = round(b_ - a_)
                    n_ += 1
        json.dump(ops, open(f"{pre}_openings.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"UB ドアにした建具 {n_}")
    print(f"UB {len(out)}")


if __name__ == "__main__":
    main()
