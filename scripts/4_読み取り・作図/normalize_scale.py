"""プラン画像の縮尺（1px が何mm か）を広い範囲で推定し、12.5mm/px にそろえた画像を作る。

usage: normalize_scale.py <in.png> <config.json> <out.png>
- 推定した縮尺が 12.5 から ±4% 以内なら、画像は変えずにコピーする。
- 結果（推定値・倍率）を標準出力に1行で出す。推定できない時は、そのままコピーする。
"""
import copy
import json
import shutil
import sys

import cv2
import numpy as np

import wall_detect as wd

TARGET = 12.5
TOL = 0.04
WIDE = (8.0, 22.0)


def estimate(rgb, cfg):
    c = copy.deepcopy(cfg)
    c["input"]["mm_per_px_search"] = list(WIDE)
    mask, _ = wd.wall_mask(rgb, c)
    segs = wd.detect_direction(mask, c, True) + wd.detect_direction(mask, c, False)
    segs = wd.bridge_openings(segs, c)
    segs = wd.connect_junctions(segs, c)
    if len(segs) < 6:
        return None, 0.0
    k, conf = wd.fit_scale(segs, c)
    # k の半分でも通り芯の格子に合うなら、半分のほうが本当の縮尺（2倍の取り違えを避ける）
    grid = cfg["input"]["grid_mm"]
    parts = [(np.array([s["c"] for s in segs if s["horizontal"]]), np.array([s["b"] - s["a"] for s in segs if s["horizontal"]])),
             (np.array([s["c"] for s in segs if not s["horizontal"]]), np.array([s["b"] - s["a"] for s in segs if not s["horizontal"]]))]

    def score(kk):
        t = 0.0
        for cs, w in parts:
            t += abs(np.sum(w * np.exp(2j * np.pi * (cs * kk) / grid))) / np.sum(w)
        return t / 2

    while k / 2 >= WIDE[0] - 0.3:
        cand = max(((score(x), x) for x in np.arange(k / 2 - 0.15, k / 2 + 0.15, 0.0005)))
        if cand[0] >= 0.85 * conf:
            k, conf = cand[1], cand[0]
        else:
            break
    return k, conf


def main():
    src, cfg_path, dst = sys.argv[1:4]
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    bgr = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    try:
        k, conf = estimate(bgr[:, :, ::-1].copy(), cfg)
    except Exception as e:  # noqa: BLE001
        k, conf = None, 0.0
        print(f"scale-estimate-failed {e}")
    if k is None or conf < 0.5 or abs(k / TARGET - 1) <= TOL:
        shutil.copyfile(src, dst)
        print(f"scale={k} conf={conf:.2f} factor=1.0")
        return
    f = k / TARGET
    h, w = bgr.shape[:2]
    out = cv2.resize(bgr, (round(w * f), round(h * f)),
                     interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    cv2.imencode(".png", out)[1].tofile(dst)
    print(f"scale={k:.3f} conf={conf:.2f} factor={f:.3f}")


if __name__ == "__main__":
    main()
