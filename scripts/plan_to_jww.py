"""編集画面で直した plan-interchange（.plan.json）から、1/50 の図面（.jww）を作る。

usage: plan_to_jww.py <.plan.json> <出力フォルダ> [<仕様の json>]
  仕様の既定は 05_設定/現在の仕様.txt の仕様（なければ 標準）。default.json は使わない（LIXIL の部品になる）。
  出力：<出力フォルダ>/<階>.jww・<階>_壁と柱.png・<階>_建具の配置.png・<階>_meta.json・<階>_log.txt、と plan.json の写し。

やり方：make_plan.py は変えずに使う。plan-interchange の各階を、make_plan が読む中間データの形
（<階>_walls.json・_openings.json・_腰壁.json・_下がり壁.json・_部屋名.json・_UB.json・_キッチン.json・
_洗面.json・_便器.json）に書き戻し、真っ白の画像と一緒に make_plan に渡す。walls.json に
"source": "plan-interchange" を書くので、make_plan は画像を見る判定（灰色の帯など）をしない。
画像の座標は、1px＝10mm の仮のもの（Mapper の fits もそれに合わせて書く）。
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
K = 10.0       # 1px = 10mm（仮の画像）
MARGIN = 3000  # 建物のまわりの余白（mm）

WINDOW_TYPE = {"window_sliding": ("引違い窓", "H"), "window_fix": ("FIX窓", "F"), "window_vertical": ("縦すべり窓", "T"),
               "window_horizontal": ("横すべり窓", "Y"), "window_vertical_fix": ("縦すべり+FIX", "TF"),
               "window_horizontal_fix": ("横すべり+FIX", "TY")}
DOOR_KIND = {"swing": "swing", "parent_child": "swing", "double_swing": "storage", "sliding_in_wall": "sliding_pocket",
             "sliding_outset": "sliding_pocket", "sliding_2": "sliding_pocket", "sliding_3": "sliding_pocket",
             "sliding_double": "sliding", "folding_2": "folding", "folding_4": "folding", "folding_6": "folding",
             "entrance": "entrance_door", "entrance_parent_child": "entrance_door"}
POCKET_RIGHT = {"sliding_in_wall", "sliding_outset", "sliding_2", "sliding_3"}


def tf(v, rot, mirror):
    """部品の中の向き v を、置いた向きへ（反転してから反時計回りに回す。編集画面と同じ）"""
    x, y = (-v[0] if mirror else v[0]), v[1]
    c, s = round(math.cos(math.radians(rot))), round(math.sin(math.radians(rot)))
    return [x * c - y * s, x * s + y * c]


def frect(f):
    sw = round(((f["rot_deg"] % 180) + 180) % 180) == 90
    w, h = (f["size_mm"][1], f["size_mm"][0]) if sw else (f["size_mm"][0], f["size_mm"][1])
    return [f["pos"][0] - w / 2, f["pos"][1] - h / 2, f["pos"][0] + w / 2, f["pos"][1] + h / 2]


class Map:
    """仮の画像の座標（1px＝10mm）と、Mapper が使う fits"""

    def __init__(self, xs, ys, grid):
        self.x0mm, self.y1mm = min(xs) - MARGIN, max(ys) + MARGIN
        self.w = int((max(xs) - min(xs) + 2 * MARGIN) / K) + 1
        self.h = int((max(ys) - min(ys) + 2 * MARGIN) / K) + 1
        s = grid / K
        # Mapper: x = ix + sx*(xmm/g + nx0)、y = iy + sy*(ny1 - ymm/g)
        self.fits = {"x": [s, 0.0, -self.x0mm / grid, (self.w * K + self.x0mm) / grid],
                     "y": [s, 0.0, (self.y1mm - self.h * K) / grid, self.y1mm / grid]}
        self.origin = [-self.x0mm / K, self.y1mm / K]

    def px(self, x):
        return (x - self.x0mm) / K

    def py(self, y):
        return (self.y1mm - y) / K


def axis(w):
    (x1, y1), (x2, y2) = w["p1"], w["p2"]
    if abs(y1 - y2) < 0.5:
        return True, y1
    if abs(x1 - x2) < 0.5:
        return False, x1
    return None, None


def floor_files(fl, d, grid):
    walls = fl.get("walls") or []
    byid = {w["id"]: w for w in walls}
    xs = [v for w in walls for v in (w["p1"][0], w["p2"][0])] or [0, 1]
    ys = [v for w in walls for v in (w["p1"][1], w["p2"][1])] or [0, 1]
    M = Map(xs, ys, grid)
    fid = fl["id"]
    cuts = {}  # 壁の id → 建具のない開口で抜く範囲（p1 からの距離）
    ops, n = [], 0
    for o in fl.get("openings") or []:
        w = byid.get(o["wall"])
        if not w:
            continue
        h, c = axis(w)
        if h is None:
            continue
        (x1, y1), (x2, y2) = w["p1"], w["p2"]
        L = math.hypot(x2 - x1, y2 - y1) or 1
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        a, b = o["from_mm"], o["from_mm"] + o["width_mm"]
        gap_w = o["width_mm"]
        pk_ = o.get("pocket_mm")  # 戸袋の長さ（読み取りのまま。編集画面で置いた物にはない）
        if o["type"] in ("sliding_in_wall", "sliding_2", "sliding_3", "sliding_outset"):
            # plan-interchange の幅は開口だけ。make_plan（読み取りの形）は「戸＋戸袋」の幅で部品を選ぶので、
            # 戸袋の側へ戸袋の長さを足す。なければ（編集画面で置いた物）開口と同じ（2枚は 1/2、3枚は 1/3）。
            # アウトセットは戸が壁の外を走るので、なければ足さない。戸袋の側は hinge（p2 なら p2 の側）
            pk = pk_ if pk_ is not None else (0 if o["type"] == "sliding_outset" else gap_w / {"sliding_in_wall": 1, "sliding_2": 2, "sliding_3": 3}[o["type"]])
            if pk:
                a, b = (a, b + pk) if o.get("hinge") == "p2" else (a - pk, b)
        if o["type"] == "pass_through":
            cuts.setdefault(w["id"], []).append((a, b))
            continue
        P = lambda t: (x1 + ux * t, y1 + uy * t)  # noqa: E731
        pa, pb = P(a), P(b)
        along_px = (lambda p: M.px(p[0])) if h else (lambda p: M.py(p[1]))
        q0, q1 = sorted((along_px(pa), along_px(pb)))
        cpx = M.py(c) if h else M.px(c)
        n += 1
        e = {"no": n, "rejected": None, "horizontal": h, "wall_type": "exterior" if w["kind"] == "exterior" else "interior",
             "p1_mm": [round(pa[0], 1), round(pa[1], 1)], "p2_mm": [round(pb[0], 1), round(pb[1], 1)],
             "width_mm": round(o["width_mm"]), "px": [round(q0), round(q1), round(cpx)], "hinge_px": None, "swing_side": None,
             "pocket": None, "pocket_face": None, "outset": False, "gap_pocket_px": None, "from_plan": o["id"]}
        # 開く向き・戸の面：p1→p2 の左／右 → 画像の向き（画像の y は下向き）
        side_img = None
        if o.get("side") in ("left", "right"):
            nx, ny = (-uy, ux) if o["side"] == "left" else (uy, -ux)
            side_img = (-1 if ny > 0 else 1) if h else (1 if nx > 0 else -1)
        t = o["type"]
        if t in WINDOW_TYPE:
            wt, letters = WINDOW_TYPE[t]
            e.update(kind="window", window_type=wt)
            if o.get("sill_mm") not in (None, ""):
                e["sill_mm"] = o["sill_mm"]  # 窓の取付高さ（床から下端まで。1/50 の窓の文字 2 行目 FL+ に使う）
            lw = o.get("label_width_mm")  # 印字の呼称から読み取りが引いた枠の幅（図の開口の幅とは別。部品選びで優先される）
            if lw is None and o.get("code"):
                sys.path.insert(0, str(HERE))
                from read_window_labels import frame_width
                digits = "".join(ch for ch in str(o["code"]) if ch.isdigit())
                lw = frame_width(digits) if len(digits) >= 3 else o["width_mm"]
            if lw is not None:
                e["label"] = {"letters": letters, "width_mm": lw, "code": o.get("code")}
            if o.get("hinge") in ("p1", "p2"):  # 縦すべりの吊り元（編集画面の扇の根元）。FIX 窓などにも読み取りの値がある
                e["hinge_px"] = along_px(pa if o["hinge"] == "p1" else pb)
            elif t in ("window_vertical", "window_vertical_fix"):
                e["hinge_px"] = along_px(pa)
        elif t in DOOR_KIND:
            e["kind"] = DOOR_KIND[t]
            hinge_end = pa if o.get("hinge") != "p2" else pb
            if t in POCKET_RIGHT:  # 戸袋の側：hinge が p2 なら p2 の側（編集画面と同じ）
                pocket_end = pb if o.get("hinge") == "p2" else pa
                e["pocket"] = "before" if along_px(pocket_end) <= (q0 + q1) / 2 else "after"
                e["outset"] = t == "sliding_outset"
                if pk_ is not None:  # 読み取りのまま：開口と戸袋の長さ、戸が走る面
                    e["gap_pocket_px"] = [gap_w, pk_]
                    e["width_mm"] = round(b - a)
                    e["pocket_face"] = side_img
                elif e["outset"]:
                    e["gap_pocket_px"] = [1, 0]
                    e["pocket_face"] = side_img
                else:
                    e["gap_pocket_px"] = [1, 1]
                    e["width_mm"] = round(b - a)
                e["leaves"] = 2 if t == "sliding_2" else 3 if t == "sliding_3" else 1
            elif o.get("hinge") in ("p1", "p2"):
                e["hinge_px"] = along_px(hinge_end)
            e["swing_side"] = side_img
        else:
            continue
        if o.get("read_width_mm"):  # 部品選びは、位置の範囲ではなく読み取りの幅を使う
            e["width_mm"] = round(o["read_width_mm"])
        ops.append(e)
    # 框：建具の形で渡す（make_plan の kamachi_lines が、玄関・土間の部屋名の側に 2 本線を描く）。
    # 端は壁の面の間（芯の端から 65 引っ込む）を exact で渡す。斜めの框は <階>_斜め框.json の線（芯から 52.5・157.5）
    slant = []
    for w in walls:
        if w["kind"] != "kamachi":
            continue
        h, c = axis(w)
        if h is None:
            (x1, y1), (x2, y2) = w["p1"], w["p2"]
            rl = w.get("raw_lines")
            if rl and [list(map(float, rl[0][0])), list(map(float, rl[0][1]))] == [[float(x1), float(y1)], [float(x2), float(y2)]]:
                # 読み取りのまま（壁の端が動いていない）：芯の線と、壁の面の間の 2 本をそのまま
                slant += [{"line": rl[0], "role": "centre"}, {"line": rl[1], "role": "line"}, {"line": rl[2], "role": "line"}]
                continue
            L = math.hypot(x2 - x1, y2 - y1) or 1
            nx, ny = (-(y2 - y1) / L, (x2 - x1) / L)
            sg = 1 if w.get("doma_side") == "left" else -1 if w.get("doma_side") == "right" else 0
            slant.append({"line": [[x1, y1], [x2, y2]], "role": "centre"})
            for d in ((52.5, 157.5) if sg else (65.0, -65.0)):  # 壁の面での切りそろえはしない（端は芯のまま）
                o_ = d * sg if sg else d
                slant.append({"line": [[round(x1 + nx * o_, 1), round(y1 + ny * o_, 1)], [round(x2 + nx * o_, 1), round(y2 + ny * o_, 1)]], "role": "line"})
            continue
        n += 1
        a, b = sorted((w["p1"][0], w["p2"][0]) if h else (w["p1"][1], w["p2"][1]))
        ops.append({"no": n, "kind": "kamachi", "rejected": None, "horizontal": h, "wall_type": "interior", "exact": [a + 65.0, b - 65.0],
                    "p1_mm": [a, c] if h else [c, a], "p2_mm": [b, c] if h else [c, b], "width_mm": round(b - a),
                    "px": [round(v) for v in (sorted([M.px(a), M.px(b)]) + [M.py(c)] if h else sorted([M.py(a), M.py(b)]) + [M.px(c)])]})
    # 壁（外壁・内壁）。建具のない開口の所は抜く
    wl = []
    for w in walls:
        if w["kind"] not in ("exterior", "interior"):
            continue
        h, c = axis(w)
        if h is None:
            print(f"{fid}：斜めの壁 {w['id']} は作図できないので飛ばす")
            continue
        (x1, y1), (x2, y2) = w["p1"], w["p2"]
        L = math.hypot(x2 - x1, y2 - y1)
        segs, t0 = [], 0.0
        for a, b in sorted(cuts.get(w["id"], [])):
            if a > t0:
                segs.append((t0, a))
            t0 = max(t0, b)
        if t0 < L:
            segs.append((t0, L))
        for a, b in segs:
            p = [x1 + (x2 - x1) * a / L, y1 + (y2 - y1) * a / L]
            q = [x1 + (x2 - x1) * b / L, y1 + (y2 - y1) * b / L]
            p, q = sorted([p, q])
            wl.append({"type": w["kind"], "p1": [round(v, 1) for v in p], "p2": [round(v, 1) for v in q], "exact": True, "flags": []})
    det = {"source": "plan-interchange", "mm_per_px": K, "origin_px": M.origin, "method": "plan-interchange", "fits": M.fits, "walls": wl}
    out = {f"{fid}_walls.json": det, f"{fid}_openings.json": ops}

    def lines_of(kind):
        res = []
        for w in walls:
            if w["kind"] != kind:
                continue
            h, c = axis(w)
            if h is None:
                continue
            a, b = sorted((w["p1"][0], w["p2"][0]) if h else (w["p1"][1], w["p2"][1]))
            res.append({"horizontal": h, "line_mm": c, "a_mm": a, "b_mm": b, "len_px": round((b - a) / K)})
        return res
    out[f"{fid}_斜め框.json"] = slant
    out[f"{fid}_収納の線.json"] = [{"horizontal": s_[0], "c_mm": s_[1], "a_mm": s_[2], "b_mm": s_[3]} for s_ in fl.get("storage_lines") or []]
    out[f"{fid}_腰壁.json"] = lines_of("koshikabe")
    out[f"{fid}_下がり壁.json"] = lines_of("sagari")
    # 部屋名：seed を仮の画像の px に
    out[f"{fid}_部屋名.json"] = [{"raw": r["name"], "name": r["name"], "kind": "居室", "score": 1.0, "matched": r["name"],
                                 "x": round(M.px(r["seed"][0]), 1), "y": round(M.py(r["seed"][1]), 1)}
                                for r in fl.get("rooms") or [] if r.get("name")]
    ub, kit, van, toi = [], [], [], []
    for f in fl.get("fixtures") or []:
        r = frect(f)
        if f["kind"] == "ub":
            facing = f.get("shape") == "ub_facing" or "浴槽が正面" in f.get("part", "")
            canon = {"tub": [-1, 0], "door": [1, 0] if facing else [0, -1], "door_end": [0, -1] if facing else [1, 0]}
            v = {k: tf(x, f["rot_deg"], f.get("mirror")) for k, x in canon.items()}
            dh = v["door"][0] == 0  # ドアの壁が横
            dl = (r[3] + 65 if v["door"][1] > 0 else r[1] - 65) if dh else (r[2] + 65 if v["door"][0] > 0 else r[0] - 65)
            mid = (r[0] + r[2]) / 2 if dh else (r[1] + r[3]) / 2
            ub.append({"center_mm": [round(f["pos"][0], 1), round(f["pos"][1], 1)], "inner_mm": f["size_mm"],
                       "tub": v["tub"], "door": v["door"], "door_end": v["door_end"], "door_horizontal": dh,
                       "door_line_mm": round(dl, 1), "door_span_mm": [mid - 400, mid + 400]})
        elif f["kind"] == "kitchen":
            st, bk = tf([-1, 0], f["rot_deg"], f.get("mirror")), tf([0, 1], f["rot_deg"], f.get("mirror"))
            hz = st[1] == 0
            stove_face = (r[2] if st[0] > 0 else r[0]) if hz else (r[3] if st[1] > 0 else r[1])
            back_edge = (r[3] if bk[1] > 0 else r[1]) if hz else (r[2] if bk[0] > 0 else r[0])
            front = (r[1] if bk[1] > 0 else r[3]) if hz else (r[0] if bk[0] > 0 else r[2])
            kit.append({"kind": "peninsula" if f.get("shape") == "kitchen_pen" or "ペニンシュラ" in f.get("part", "") else "I", "box_mm": [round(v, 1) for v in r], "horizontal": hz,
                        "stove": st, "back": bk, "len_mm": f["size_mm"][0], "depth_mm": f["size_mm"][1], "front_mm": round(front, 1),
                        "stove_face_mm": round(stove_face, 1), "back_wall_mm": round(back_edge + (bk[0] or bk[1]) * 65, 1)})
        elif f["kind"] == "vanity":
            bk = tf([0, 1], f["rot_deg"], f.get("mirror"))
            hz = bk[0] == 0
            back_edge = (r[3] if bk[1] > 0 else r[1]) if hz else (r[2] if bk[0] > 0 else r[0])
            van.append({"box_mm": [round(v, 1) for v in r], "horizontal": hz, "back": bk, "back_wall_mm": round(back_edge + (bk[0] or bk[1]) * 65, 1),
                        "width_mm": f["size_mm"][0], "depth_mm": f["size_mm"][1], "centre_mm": [round(f["pos"][0], 1), round(f["pos"][1], 1)]})
        elif f["kind"] == "toilet":
            fr = tf([1, 0], f["rot_deg"], f.get("mirror"))
            half = f["size_mm"][0] / 2
            toi.append({"tip_mm": [round(f["pos"][0] + fr[0] * half, 1), round(f["pos"][1] + fr[1] * half, 1)], "front": fr})
    # 家具・造り付け：四角（回してあれば入れ替え）と壁の側を、make_plan の furniture_from_plan に渡す
    fj = []
    for f in (fl.get("furniture") or []) + (fl.get("storage") or []):
        if f.get("kind") not in ("fridge", "cupboard", "genkan_low", "genkan_tall", "washer", "shelf"):
            continue  # ソファ・ベッドなどは 1/50 には描かない（1/100 の絵のため）
        r = frect(f)
        fj.append({"kind": "fridge" if f["kind"] == "washer" else "cupboard" if f["kind"] == "shelf" else f["kind"],
                   "rect": [round(v, 1) for v in r], "back": f.get("back"), "units": f.get("units")})
    out[f"{fid}_家具.json"] = fj
    # 階段：マスの並びと、壁（段の線を壁の中・面で切るため）。1/50 で plan_stairs.py が描く（11/25）
    out[f"{fid}_階段.json"] = {"stairs": fl.get("stairs") or [],
                              "walls": [{"id": w.get("id"), "kind": w.get("kind"), "p1": w["p1"], "p2": w["p2"], "outside": w.get("outside")} for w in walls]}
    out[f"{fid}_UB.json"] = ub
    out[f"{fid}_キッチン.json"] = kit
    out[f"{fid}_洗面.json"] = van
    out[f"{fid}_便器.json"] = toi
    for name, data in out.items():
        (d / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    # 真っ白の画像（make_plan の確かめの絵の下地）
    import cv2
    import numpy as np
    # （cv2.imwrite は日本語のパスに書けない：imencode して書く）
    cv2.imencode(".png", np.full((M.h, M.w, 3), 255, np.uint8))[1].tofile(str(d / f"{fid}_白.png"))
    return d / f"{fid}_walls.json", d / f"{fid}_白.png", len(wl), len(ops)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if len(sys.argv) > 3:
        cfg = Path(sys.argv[3])
    else:
        cur = ROOT / "05_設定" / "現在の仕様.txt"
        name = cur.read_text(encoding="utf-8-sig").splitlines()[0].strip() if cur.exists() else ""
        cfg = ROOT / "05_設定" / "仕様" / f"{name}.json"
        if not name or not cfg.exists():
            cfg = ROOT / "05_設定" / "仕様" / "標準.json"
    plan = json.load(open(src, encoding="utf-8"))
    if plan.get("format") != "plan-interchange":
        raise SystemExit("plan-interchange の形ではありません")
    raw = json.load(open(cfg, encoding="utf-8"))
    sys.path.insert(0, str(HERE))
    import spec as _spec
    grid = _spec.load_cfg(str(cfg))["input"]["grid_mm"]
    out.mkdir(parents=True, exist_ok=True)
    mid = out / "中間データ"
    mid.mkdir(exist_ok=True)
    made = []
    for fl in plan["floors"]:
        if not fl.get("walls"):  # 壁のない階（3 階まで空で用意してある）は作らない
            continue
        made.append((fl["id"],) + floor_files(fl, mid, grid))
    print(f"設定: {cfg.name}")
    for i, (fid, wp, img, nw, no) in enumerate(made):
        args = [sys.executable, "-I", str(HERE / "make_plan.py"), str(cfg), str(wp), str(img), str(out / fid)]
        if i + 1 < len(made):
            args.append(str(made[i + 1][1]))  # すぐ上の階の壁（柱の位置の判断に使う）
        import os
        env = dict(os.environ, PYTHONUTF8="1")  # remake_all.ps1 と同じ
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        (out / f"{fid}_log.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
        ok = (out / f"{fid}.jww").exists() and r.returncode == 0
        print(f"{fid}: 壁 {nw}　建具・框 {no}　→ {'できた' if ok else '作れなかった（' + fid + '_log.txt）'}")
        if not ok:
            print((r.stderr or r.stdout)[-1500:])
    shutil.copy(src, out / src.name)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
