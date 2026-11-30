"""1/100 の編集画面で置く住設（キッチン・UB・洗面台・スロップシンク・便器）の形を、部品集から書き出す。

usage: export_fixture_parts.py [<仕様の json>] [<出力 json>]
  仕様の json：既定は 05_設定/仕様/標準.json（ub_part・kitchen_part・vanity_part・toilet_part の部品集）
  出力：既定は work/editor_parts.json（編集画面のサーバーが /api/parts で渡す）

部品の形は 1/50 の作図と同じ部品集のブロックから取る（新しく形を作らない）。座標は mm、y 上向き。
各部品の body は「部品の本体の四角」（UB は4つの角の L字ガイド、ほかは 300mm 以上の線の範囲）。
編集画面は body の中心を部品の位置（pos）にし、body の辺を壁の面（芯から 65）に吸着させる。
back は部品の中の「壁に付ける側」（キッチン・洗面台は +y、便器は -x。UB はなし）。
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))  # -I では scripts が入らない
import ezjww  # noqa: E402
from ub_guide import guide_box  # noqa: E402

S = 50.0  # 部品集は 1/50（用紙 mm × 50 ＝ 実寸 mm）


def arc_pts(cx, cy, r, a0, sw, flat=1.0, tilt=0.0):
    n = max(4, int(abs(sw) / (math.pi / 24)) + 1)
    out = []
    for i in range(n + 1):
        a = a0 + sw * i / n
        x, y = r * math.cos(a), r * flat * math.sin(a)
        out.append((cx + x * math.cos(tilt) - y * math.sin(tilt), cy + x * math.sin(tilt) + y * math.cos(tilt)))
    return out


def jww_polys(ents):
    """ブロックの図形 → 折れ線のリスト（mm）と、直線のリスト（mm）"""
    polys, lines = [], []
    for e in ents:
        t = e["type"]
        if t == "LINE":
            p, q = (e["start_x"] * S, e["start_y"] * S), (e["end_x"] * S, e["end_y"] * S)
            polys.append([p, q]); lines.append((p, q))
        elif t in ("ARC", "CIRCLE"):
            full = t == "CIRCLE" or e.get("is_full_circle")
            sw = 2 * math.pi if full else e.get("arc_angle", 2 * math.pi)
            polys.append(arc_pts(e["center_x"] * S, e["center_y"] * S, e["radius"] * S, e.get("start_angle", 0.0), sw,
                                 e.get("flatness", 1.0) or 1.0, e.get("tilt_angle", 0.0)))
    return polys, lines


def toilet_polys(ents):
    polys, lines = [], []
    for e in ents:
        if e["t"] == "L":
            p, q = (e["p"][0], e["p"][1]), (e["p"][2], e["p"][3])
            polys.append([p, q]); lines.append((p, q))
        elif e["t"] == "A":
            polys.append(arc_pts(e["c"][0], e["c"][1], e["r"], e["a0"], e["sw"]))
        elif e["t"] == "C":
            polys.append(arc_pts(e["c"][0], e["c"][1], e["r"], 0.0, 2 * math.pi))
    return polys, lines


def bbox(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _rdp(pts, tol):
    """折れ線の頂点を減らす（Ramer-Douglas-Peucker）。端の 2 点は残す"""
    if len(pts) < 3:
        return list(pts)
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    best, bi = -1.0, 0
    for i in range(1, len(pts) - 1):
        x, y = pts[i]
        d = math.hypot(x - x0, y - y0) if L < 1e-9 else abs(dx * (y - y0) - dy * (x - x0)) / L
        if d > best:
            best, bi = d, i
    if best <= tol:
        return [pts[0], pts[-1]]
    return _rdp(pts[:bi + 1], tol)[:-1] + _rdp(pts[bi:], tol)


def rough(pl):
    """曲線を荒く：大きさ（外形の長い辺）に比例した許容（8%、2〜14mm）で頂点を減らす。閉じた線は 2 つに割って減らす"""
    if len(pl) < 3:
        return pl
    b = bbox(pl)
    tol = min(14.0, max(2.0, 0.08 * max(b[2] - b[0], b[3] - b[1])))
    if math.dist(pl[0], pl[-1]) < 0.5:  # 閉じている：始点から一番遠い点で割る
        k = max(range(len(pl)), key=lambda i: math.dist(pl[0], pl[i]))
        return _rdp(pl[:k + 1], tol)[:-1] + _rdp(pl[k:], tol)
    return _rdp(pl, tol)


def chain(polys):
    """端がつながる折れ線を 1 本にまとめる（短い線の連なりを、荒くできるように）"""
    polys = [list(pl) for pl in polys]
    done = True
    while done:
        done = False
        ends = {}
        for i, pl in enumerate(polys):
            for k in (0, -1):
                ends.setdefault((round(pl[k][0]), round(pl[k][1])), []).append((i, k))
        for key, lst in ends.items():
            idx = sorted({i for i, _ in lst})
            if len(lst) == 2 and len(idx) == 2:  # 2 本だけがつながる点（3 本以上の分岐はそのまま）
                (i, ki), (j, kj) = lst
                a, b = polys[i], polys[j]
                if ki == 0:
                    a = a[::-1]
                if kj == -1:
                    b = b[::-1]
                polys[i] = a + b[1:]
                del polys[j]
                done = True
                break
    return polys


def path_d(polys):
    out = []
    for pl in chain(polys):
        b = bbox(pl)
        if max(b[2] - b[0], b[3] - b[1]) < 12:  # 小さすぎる線や円は省く
            continue
        pl = rough(pl)
        out.append("M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pl))
    return "".join(out)


def part(name, kind, label, polys, lines, back):
    allb = bbox([p for pl in polys for p in pl])
    body = None
    if kind == "ub":
        gb = guide_box(lines)
        body = list(gb) if gb else None
    if body is None:
        long_ = [p for a, b in lines if math.dist(a, b) >= 300 for p in (a, b)]
        body = bbox(long_) if long_ else allb
        if body[2] - body[0] < 200 or body[3] - body[1] < 200:  # 長い線が片側だけ（スロップシンクなど）は全体の範囲
            body = allb
    return {"name": name, "kind": kind, "label": label, "back": back, "body": [round(v, 1) for v in body],
            "bounds": [round(v, 1) for v in allb], "d": path_d(polys)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    spec_p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "05_設定" / "仕様" / "標準.json"
    out_p = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "work" / "editor_parts.json"
    spec = json.load(open(spec_p, encoding="utf-8"))
    libs = {}

    def blocks(lib):
        p = ROOT / lib.replace("\\", "/")
        if p not in libs:
            libs[p] = {b["name"]: b["entities"] for b in ezjww.read_document(str(p))["block_defs"]} if p.is_file() else {}
        return libs[p]

    parts = []
    used = set()

    def add_block(lib, name, kind, label, back):
        if not name or name in used:
            return
        ents = blocks(lib).get(name)
        if ents is None:
            print(f"部品集に {name} がない。とばす")
            return
        used.add(name)
        polys, lines = jww_polys(ents)
        parts.append(part(name, kind, label, polys, lines, back))

    kp = spec.get("kitchen_part") or {}
    if kp.get("library"):
        add_block(kp["library"], kp.get("block"), "kitchen", "キッチン I型", kp.get("back", [0, 1]))
        for w, n in (kp.get("peninsula") or {}).get("blocks", {}).items():
            add_block(kp["library"], n, "kitchen", f"キッチン ペニンシュラ W{w}", (kp.get("peninsula") or {}).get("back", [0, 1]))
        # 同じ部品集にある、ほかのキッチン（IH・TOTO）も選べるようにする
        for n in blocks(kp["library"]):
            if "キッチン" in n and "ペニンシュラ" not in n:
                add_block(kp["library"], n, "kitchen", "キッチン I型", [0, 1])
    up = spec.get("ub_part") or {}
    if up.get("library"):
        for kind_ in ("beside", "facing"):
            add_block(up["library"], (up.get(kind_) or {}).get("block"), "ub", "ユニットバス 1616", None)
        for size, v in (up.get("sizes") or {}).items():
            for kind_ in ("beside", "facing"):
                add_block(up["library"], (v.get(kind_) or {}).get("block"), "ub", f"ユニットバス {size}", None)
    vp = spec.get("vanity_part") or {}
    if vp.get("library"):
        for w, n in sorted((vp.get("blocks") or {}).items(), key=lambda kv: float(kv[0])):
            add_block(vp["library"], n, "vanity", f"洗面台 W{w}", [0, 1])
        add_block(vp["library"], vp.get("slop_sink"), "sink", "スロップシンク", [0, 1])
    tp = ROOT / (spec.get("toilet_part") or "03_建具部品/TOTO/便器_GG/便器_GG.json")
    if tp.is_file():
        t = json.load(open(tp, encoding="utf-8"))
        polys, lines = toilet_polys(t["entities"])
        pt = part(tp.stem, "toilet", "便器", polys, lines, [-1, 0])  # 前が +x なので背中（壁の側）は -x
        pt["body"] = [round(v, 1) for v in bbox([p for pl in polys for p in pl])]
        parts.append(pt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"source": spec_p.name, "parts": parts}, ensure_ascii=False), encoding="utf-8")
    for p_ in parts:
        b = p_["body"]
        print(f"{p_['kind']:8s} {p_['name']}  本体 {b[2] - b[0]:.0f}×{b[3] - b[1]:.0f}  形 {len(p_['d']) // 1000}KB")
    print(f"→ {out_p}")


if __name__ == "__main__":
    main()
