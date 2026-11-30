"""各窓に書く 2 行の文字（11/25、ユーザー指示）。
  1 行目：呼称（5〜6 桁）。前半 3 桁は幅の呼称、後半 2〜3 桁は高さの呼称。読み取れなかった桁は「*」
          例：165** （幅 1690 の窓で、高さは不明）／16511（図面の記号から読めた）
  2 行目：FL+（床から窓の下端までの高さ）。わからなければ FL+****
窓の記号の読み取り（read_window_labels.py）で読めた分は、そのまま入れる。1/100 でも同じ形で出す（編集画面の窓の文字）。"""
import re

# 呼称の前半 3 桁 → 枠外の幅（read_window_labels.WIDTH_CODE と同じ表。窓寸法の対応表.md）
WIDTH_CODE = {"021": 250, "026": 300, "036": 400, "046": 500, "060": 640, "069": 730, "074": 780,
              "096": 1000, "114": 1185, "116": 1200, "119": 1235, "146": 1500, "150": 1540, "160": 1640,
              "165": 1690, "243": 2470, "251": 2550, "256": 2600}


def width_code(width_mm):
    """幅（mm）→ 呼称の前半 3 桁。表にある幅（±20mm）はその呼称、なければ cm 単位の 3 桁（わからなければ ***）"""
    try:
        w = float(width_mm)
    except (TypeError, ValueError):
        return "***"
    best = min(WIDTH_CODE.items(), key=lambda kv: abs(kv[1] - w))
    if abs(best[1] - w) <= 20:
        return best[0]
    n = round(w / 10)
    return f"{n:03d}" if 20 <= n <= 300 else "***"


def lines_for(label=None, width_mm=None, sill_mm=None, code=None):
    """(1 行目, 2 行目)。label は read_window_labels の {code, letters, width_mm}、code は '16511' など（1/100 の窓）"""
    digits = None
    if isinstance(label, str):   # make_plan の置いた建具（placements）の label は、呼称の文字列（'16020H'・なければ None）
        label, code = None, (code or label)
    raw = (code or (label or {}).get("code") or "")
    m = re.match(r"(\d{5,6})", str(raw))
    if m:
        digits = m.group(1)
    if digits is None:
        w = (label or {}).get("width_mm") or width_mm
        digits = width_code(w) + "**"
    sill = sill_mm if sill_mm not in (None, "") else (label or {}).get("sill_mm")
    try:
        l2 = f"FL+{int(round(float(sill)))}"
    except (TypeError, ValueError):
        l2 = "FL+****"
    return digits, l2
