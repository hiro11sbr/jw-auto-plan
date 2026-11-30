"""メーカーの部品集（利用者の手元にあるデータ）の線を加工して、メーカーの痕跡のない「汎用の部品の線」を作る。

  py -3.13 -I scripts/derive_generic_parts.py

読むもの（03_建具部品、メーカーのデータ。配る版には入れない）：
  パナソニック ベリティス 部品集_室内ドア.jww（建具）／YKK AP APW430 部品集_窓.jww（窓）／YKK AP イノベスト 部品集_玄関ドア.jww（玄関ドア）
書くもの：
  05_設定/汎用部品の線.json（加工したあとの線と円弧だけ。メーカー名・品番・文字・商品の名前は入っていない。配る版に入る）

加工（メーカーの線を、そのまま使わない）：
  1. 痕跡を消す：文字、半径 6mm 未満の小さな円・円弧（ビス・丁番の細部）、重なった線。
  2. 単純にして、面取りを作り直す：3.5mm より細かい段は 1 つにまとめる（メーカー品の細かい断面の形を残さない）。
     そのあと、直角の角に、部品・角ごとに決めた大きさ（1.6〜4.4mm）の面取りをつける（つけない角もある）。
  3. 部位ごとに寸法を微調整する：線の位置（x と y の水準）を、部位（水準のかたまり）ごとに ±1.4mm まで動かす。
     壁の構造から決まる位置（枠の外形・ボード面）と、円弧に関わる位置は動かさない。向きは変えない（直角のまま）。
  4. 窓・玄関ドアは、枠の中心を y=0 にそろえて書く（置く時に、仕様の付加断熱の位置へ動かす）。
どの部品も、ブロック名は「汎用_標準_<種類>_W<幅>」（メーカー名なし）。数字は、部品の名前から決まる固定の値（同じ入力なら、いつも同じ結果）。
"""
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ezjww  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "05_設定" / "汎用部品の線.json"
LIBS = [  # (部品集 .jww, 一覧 .csv, 中心をそろえる（窓・玄関ドア）)
    ("03_建具部品/パナソニック_ベリティス/部品集/部品集_室内ドア.jww", "03_建具部品/パナソニック_ベリティス/部品集/建具部品集_一覧.csv", False),
    ("03_建具部品/YKK_APW430/部品集/部品集_窓.jww", "03_建具部品/YKK_APW430/部品集/建具部品集_一覧.csv", True),
    ("03_建具部品/YKK_イノベスト/部品集/部品集_玄関ドア.jww", "03_建具部品/YKK_イノベスト/部品集/建具部品集_一覧.csv", True),
]
BOARD = 65.0
CLUSTER_GAP = 1.9   # この間隔より近い線は、1 つのかたまり（段・面取りの細部）として、いっしょに動かす
AMP = 1.4           # 寸法の微調整の最大（mm）


def _h(*a):
    return int(hashlib.sha256("|".join(str(x) for x in a).encode("utf-8")).hexdigest()[:10], 16)


def _frac(*a):
    return (_h(*a) % 10001) / 10000.0


def read_blocks(lib, csv_path, S):
    rows = list(csv.DictReader(io.open(csv_path, encoding="utf-8-sig", newline="")))
    kind = {r["ブロック名"]: (r["種類"], int(float(r["幅W"]))) for r in rows}
    d = ezjww.read_document(str(lib))
    out = {}
    for b in d["block_defs"]:
        if b["name"] not in kind:
            continue
        segs, arcs = [], []
        for e in b["entities"]:
            if e["type"] == "LINE":
                segs.append([e["start_x"] * S, e["start_y"] * S, e["end_x"] * S, e["end_y"] * S])
            elif e["type"] == "ARC":
                arcs.append([e["center_x"] * S, e["center_y"] * S, e["radius"] * S, math.degrees(e["start_angle"]), math.degrees(e["arc_angle"])])
            elif e["type"] == "CIRCLE":
                arcs.append([e["center_x"] * S, e["center_y"] * S, e["radius"] * S, 0.0, 360.0])
        out[kind[b["name"]]] = (segs, arcs)   # 文字（TEXT）は読まない
    return out


def _horizontal(s):
    return abs(s[1] - s[3]) < 0.06


def _vertical(s):
    return abs(s[0] - s[2]) < 0.06


def cleanup(segs, arcs):
    arcs = [a for a in arcs if a[2] >= 6.0]   # ビス・丁番などの細部（半径 6mm 未満）は消す
    seen, out = set(), []
    for s in segs:
        if math.hypot(s[2] - s[0], s[3] - s[1]) < 0.1:
            continue
        k = tuple(sorted([(round(s[0], 1), round(s[1], 1)), (round(s[2], 1), round(s[3], 1))]))
        if k in seen:
            continue
        seen.add(k); out.append(list(s))
    return out, arcs


def collapse(segs, arcs, pins_x, pins_y):
    """細かい段（CLUSTER_GAP より近い線）を 1 つにまとめて、単純にする（メーカー品の細かい断面の形を、そのまま残さない）"""
    def mapping(axis, pins):
        vals = []
        for s_ in segs:
            vals += [s_[axis], s_[axis + 2]]
        lv = _levels(vals)
        pinned = [round(p, 2) for p in pins]
        for a in arcs:
            pinned += [round(v, 2) for v in (a[axis], a[axis] - a[2], a[axis] + a[2])]
        clusters, cur = [], [lv[0]]
        for v in lv[1:]:
            if v - cur[-1] < CLUSTER_GAP:
                cur.append(v)
            else:
                clusters.append(cur); cur = [v]
        clusters.append(cur)
        mp = {}
        for c in clusters:
            pin = next((p for p in pinned if any(abs(v - p) < 0.35 for v in c)), None)
            target = pin if pin is not None else sum(c) / len(c)
            for v in c:
                mp[v] = round(target, 3)
        return mp
    mx, my = mapping(0, pins_x), mapping(1, pins_y)
    out, seen = [], set()
    for s_ in segs:
        t = [mx.get(round(s_[0], 2), s_[0]), my.get(round(s_[1], 2), s_[1]), mx.get(round(s_[2], 2), s_[2]), my.get(round(s_[3], 2), s_[3])]
        if math.hypot(t[2] - t[0], t[3] - t[1]) < 0.3:
            continue
        k = tuple(sorted([(round(t[0], 1), round(t[1], 1)), (round(t[2], 1), round(t[3], 1))]))
        if k in seen:
            continue
        seen.add(k); out.append(t)
    return out


def merge_collinear(segs):
    """同じ直線上で重なる・つながる線を、1 本にする"""
    groups, rest = {}, []
    for s_ in segs:
        if _horizontal(s_):
            groups.setdefault(("h", round(s_[1], 1)), []).append((min(s_[0], s_[2]), max(s_[0], s_[2])))
        elif _vertical(s_):
            groups.setdefault(("v", round(s_[0], 1)), []).append((min(s_[1], s_[3]), max(s_[1], s_[3])))
        else:
            rest.append(s_)
    out = []
    for (kind, lv), iv in groups.items():
        iv.sort()
        cur = list(iv[0])
        for a, b in iv[1:]:
            if a <= cur[1] + 0.15:
                cur[1] = max(cur[1], b)
            else:
                out.append((kind, lv, cur[0], cur[1])); cur = [a, b]
        out.append((kind, lv, cur[0], cur[1]))
    res = [[a, lv, b, lv] if kind == "h" else [lv, a, lv, b] for kind, lv, a, b in out]
    return res + rest


def add_chamfers(segs, tag):
    """直角の角（L 字）に、部位ごとに決めた大きさ（1.6〜4.4mm）の面取りをつける。つける・つけないも、角ごとに変える"""
    def key(p):
        return (round(p[0] * 10), round(p[1] * 10))
    ends = {}
    for idx, s_ in enumerate(segs):
        for e in (0, 1):
            ends.setdefault(key((s_[2 * e], s_[2 * e + 1])), []).append((idx, e))
    def passes_through(pt, skip):
        for idx, s_ in enumerate(segs):
            if idx in skip:
                continue
            if _horizontal(s_) and abs(s_[1] - pt[1]) < 0.12 and min(s_[0], s_[2]) - 0.1 <= pt[0] <= max(s_[0], s_[2]) + 0.1:
                return True
            if _vertical(s_) and abs(s_[0] - pt[0]) < 0.12 and min(s_[1], s_[3]) - 0.1 <= pt[1] <= max(s_[1], s_[3]) + 0.1:
                return True
        return False
    new = []
    n = 0
    for k, lst in sorted(ends.items()):
        if len(lst) != 2:
            continue
        (ia, ea), (ib, eb) = lst
        a, b = segs[ia], segs[ib]
        if ia == ib or _horizontal(a) == _horizontal(b) or not ((_horizontal(a) or _vertical(a)) and (_horizontal(b) or _vertical(b))):
            continue
        C = (a[2 * ea], a[2 * ea + 1])
        if passes_through(C, {ia, ib}):
            continue
        fa, fb = (a[2 - 2 * ea], a[3 - 2 * ea]), (b[2 - 2 * eb], b[3 - 2 * eb])
        la, lb = math.hypot(fa[0] - C[0], fa[1] - C[1]), math.hypot(fb[0] - C[0], fb[1] - C[1])
        n += 1
        if _frac(tag, "has", n) < 0.3:
            continue
        c = 1.6 + 2.8 * _frac(tag, "size", n)
        if la < 3 * c + 2 or lb < 3 * c + 2:
            continue
        ua, ub = ((fa[0] - C[0]) / la, (fa[1] - C[1]) / la), ((fb[0] - C[0]) / lb, (fb[1] - C[1]) / lb)
        Pn, Qn = (C[0] + ua[0] * c, C[1] + ua[1] * c), (C[0] + ub[0] * c, C[1] + ub[1] * c)
        a[2 * ea], a[2 * ea + 1] = Pn
        b[2 * eb], b[2 * eb + 1] = Qn
        new.append([Pn[0], Pn[1], Qn[0], Qn[1]])
    return segs + new, len(new)


def _levels(vals):
    return sorted({round(v, 2) for v in vals})


def jitter(segs, arcs, pins_x, pins_y, tag):
    """線の位置（水準）を、部位ごとに少し動かす。直角は保つ。pins の水準と、円弧に関わる水準は動かさない"""
    def mapping(axis, pins):
        vals = []
        for s in segs:
            vals += [s[axis], s[axis + 2]]
        for a in arcs:
            vals += [a[axis], a[axis] - a[2], a[axis] + a[2]]
        lv = _levels(vals)
        pinned = {round(p, 2) for p in pins}
        for a in arcs:
            for v in (a[axis], a[axis] - a[2], a[axis] + a[2]):
                pinned.add(round(v, 2))
        clusters, cur = [], [lv[0]]
        for v in lv[1:]:
            if v - cur[-1] < CLUSTER_GAP:
                cur.append(v)
            else:
                clusters.append(cur); cur = [v]
        clusters.append(cur)
        mp = {}
        for c in clusters:
            fixed = any(any(abs(v - p) < 0.35 for p in pinned) for v in c)
            d = 0.0 if fixed else (_frac(tag, axis, round(c[0])) * 2 - 1) * AMP
            for v in c:
                mp[v] = round(v + d, 3)
        return mp
    mx, my = mapping(0, pins_x), mapping(1, pins_y)
    mv = lambda m, v: m.get(round(v, 2), v)  # noqa: E731
    for s in segs:
        s[0], s[2] = mv(mx, s[0]), mv(mx, s[2])
        s[1], s[3] = mv(my, s[1]), mv(my, s[3])
    return segs


def process(word, W, segs, arcs, center):
    segs, arcs = cleanup(segs, arcs)
    tag = f"{word}_{W}"
    xs = [v for s_ in segs for v in (s_[0], s_[2])]
    pins_x = [min(xs), max(xs)]
    yc = None
    if center:   # 窓・玄関ドア：枠の中心（長い横線のいちばん外側 2 本の真ん中）を y=0 にそろえる
        ys = _levels(s_[1] for s_ in segs if _horizontal(s_) and abs(s_[2] - s_[0]) >= 0.45 * W)
        ya, yb = (ys[0], ys[-1]) if len(ys) >= 2 else (min(s_[1] for s_ in segs), max(s_[1] for s_ in segs))
        yc = (ya + yb) / 2.0
        for s_ in segs:
            s_[1] -= yc; s_[3] -= yc
        for a_ in arcs:
            a_[1] -= yc
        pins_y = [ya - yc, yb - yc]
    else:
        pins_y = [v for v in _levels(v for s_ in segs for v in (s_[1], s_[3]))
                  if any(abs(abs(v) - p) < 0.6 for p in (BOARD, BOARD + 12.5))]
    segs = collapse(segs, arcs, pins_x, pins_y)   # 細かい断面を単純に
    segs = merge_collinear(segs)
    segs, nch = add_chamfers(segs, tag)           # 面取りを、自分の大きさで
    segs = jitter(segs, arcs, pins_x, pins_y, tag)  # 部位ごとの微調整
    return segs, arcs, yc, nch


def main():
    cfg = json.load(open(ROOT / "05_設定" / "default.json", encoding="utf-8"))
    S = cfg["layers"]["scale"]
    parts, report = {}, []
    for lib, csv_path, center in LIBS:
        if not (ROOT / lib).exists():
            print("ありません：", lib)
            continue
        for (word, W), (segs, arcs) in read_blocks(ROOT / lib, ROOT / csv_path, S).items():
            segs, arcs, yc, nch = process(word, W, segs, arcs, center)
            parts[f"{word}_{W}"] = {"centered": bool(center), "lines": [[round(v, 2) for v in s] for s in segs],
                                    "arcs": [[round(v, 2) for v in a] for a in arcs]}
            report.append((word, W, len(segs), len(arcs), nch))
    OUT.write_text(json.dumps({"version": 1, "board": BOARD, "parts": parts}, ensure_ascii=False), encoding="utf-8")
    print(f"できました：{OUT}（{len(parts)} 種類）")
    for r in report[:6]:
        print("  ", r)


if __name__ == "__main__":
    main()
