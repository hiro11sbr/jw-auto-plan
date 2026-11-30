"""読み取り → 1/100 の plan-interchange → 1/50 の .jww の「往復」で、線がどれだけ元の作図（02_出力）と同じかを測る。

usage: roundtrip_check.py [<仕様の json>]      （既定：05_設定/仕様/標準.json）
全プラン（work/中間データ・work/中間データ/プラン2〜5・____________WIH）について、
  reading_to_plan.py → plan_to_jww.py（make_plan を from_plan で使う）→ 02_出力 の .jww と線を比べる。
比べるのは、モデルの位置（紙の座標に建物の中心と縮尺を足して戻した mm）での、線・円弧の端点（1mm で丸める）の一致。
出力：work/roundtrip_check/<プラン>/…、結果は画面に（フロアごとと全体の一致率）。
11/23 の結果：全体 99.6%（12 フロア中 7 つが 99.9〜100%、最低 97.6%＝プラン3 1F）。
make_plan を変えたら、remake_all.ps1 で作り直してから、これも測ること（メタの furniture_export が更新される）。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import ezjww  # noqa: E402

PLANS = [("プラン1", ""), ("プラン2", "プラン2"), ("プラン3", "プラン3"), ("プラン4", "プラン4"), ("プラン5", "プラン5"), ("WIH", "____________WIH")]


def segs(path, center, scale):
    cx, cy = center
    d = ezjww.read_document(str(path))
    out = set()

    def P(x, y):
        return (round(x * scale + cx), round(y * scale + cy))
    for e in d["entities"]:
        t = e["type"]
        if t == "LINE":
            out.add(tuple(sorted([P(e["start_x"], e["start_y"]), P(e["end_x"], e["end_y"])])))
        elif t in ("ARC", "CIRCLE"):
            out.add((t,) + P(e["center_x"], e["center_y"]) + (round(e["radius"] * scale),))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "05_設定" / "仕様" / "標準.json"
    work = ROOT / "work" / "roundtrip_check"
    tot_s = tot_u = 0
    for name, sub in PLANS:
        mid = ROOT / "work" / "中間データ" / sub if sub else ROOT / "work" / "中間データ"
        out = ROOT / "02_出力" / sub if sub else ROOT / "02_出力"
        od = work / name
        od.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONUTF8="1")
        pj = od / f"{name}.plan.json"
        r = subprocess.run([sys.executable, "-I", str(HERE / "reading_to_plan.py"), str(mid), str(pj), f"--title={name}"], capture_output=True, text=True, encoding="utf-8", env=env)
        if r.returncode:
            print(name, "変換できず", r.stderr[-300:])
            continue
        subprocess.run([sys.executable, "-I", str(HERE / "plan_to_jww.py"), str(pj), str(od / "out"), str(cfg)], capture_output=True, text=True, encoding="utf-8", env=env)
        for fl in ("1F", "2F"):
            a, b = out / f"{fl}.jww", od / "out" / f"{fl}.jww"
            m1, m2 = mid / f"{fl}_meta.json", od / "out" / f"{fl}_meta.json"
            if not (a.exists() and b.exists() and m1.exists() and m2.exists()):
                print(name, fl, "なし")
                continue
            j1, j2 = json.load(open(m1, encoding="utf-8")), json.load(open(m2, encoding="utf-8"))
            A, B = segs(a, j1["center_mm"], j1["scale"]), segs(b, j2["center_mm"], j2["scale"])
            s, u = len(A & B), len(A | B)
            tot_s += s
            tot_u += u
            print(f"{name} {fl}: 一致率 {s / max(1, u) * 100:.1f}%（読み取りからの作図 {len(A)} 本・plan からの作図 {len(B)} 本、読み取りだけ {len(A - B)}・plan だけ {len(B - A)}）")
    print(f"全体の一致率 {tot_s / max(1, tot_u) * 100:.1f}%")


if __name__ == "__main__":
    main()
