"""1/100 の図面の PDF（白黒）を作る。編集画面（editor.html の collectPrint）が送る線と文字を、そのまま紙に描く。

送られる値：図の座標（mm、y 上向き）。線の太さ・点線・文字の大きさは、もう紙の mm になっている。
- 紙の上の長さ ＝ 実寸 ÷ 100。印刷を「実際のサイズ」にすれば、1/100 のスケールで測れる（11/23 ユーザー決定、質問101）。
- 用紙は A4 → A3 の順に、図と下の欄が入る一番小さいもの（縦・横）。
- 下の欄に、名前・縮尺・用紙と、確かめ用の目盛り（0〜5m＝紙の 50mm）を描く。
- 複数の階は make_pdf_pages で 1 つの PDF に（1 階 1 ページ。用紙はページごとに選ぶ）。
"""
import io
import math

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

FONT = "HeiseiKakuGo-W5"
pdfmetrics.registerFont(UnicodeCIDFont(FONT))
MM = 72 / 25.4  # 1mm = 何 pt
SCALE = 100
MARGIN = 10.0   # 用紙の端から枠まで（mm）
BAND = 16.0     # 下の欄の高さ（mm）
PAD = 8.0       # 枠の中で、図のまわりに空ける幅（mm）
PAPERS = [("A4", 297, 210), ("A4", 210, 297), ("A3", 420, 297), ("A3", 297, 420), ("A2", 594, 420), ("A2", 420, 594)]


def _bbox(items):
    xs, ys = [], []
    for it in items:
        if it["t"] == "poly":
            for x, y in it["pts"]:
                xs.append(x); ys.append(y)
        else:
            xs.append(it["at"][0]); ys.append(it["at"][1])
    if not xs:
        raise ValueError("描いたものがありません")
    return min(xs), min(ys), max(xs), max(ys)


def pick_paper(w_mm, h_mm):
    """図（紙の mm）が入る一番小さい用紙。同じ大きさなら横長を先に"""
    for name, pw, ph in PAPERS:
        if w_mm + 2 * (MARGIN + PAD) <= pw and h_mm + 2 * (MARGIN + PAD) + BAND <= ph:
            return name, pw, ph
    raise ValueError(f"図が大きすぎて A2 にも入りません（紙の上で {w_mm:.0f}×{h_mm:.0f}mm）")


def make_pdf(title, items):
    """1 ページ。返す：(PDF のバイト, 用紙の名前)"""
    pdf, names = make_pdf_pages([(title, items)])
    return pdf, names[0]


def make_pdf_pages(pages):
    """pages：[(題, items), ...] → (PDF のバイト, [用紙の名前, ...])。階ごとに 1 ページ"""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setTitle(pages[0][0] if pages else "")
    names = []
    for title, items in pages:
        names.append(_page(c, title, items))
    c.save()
    return buf.getvalue(), names


def _draw_items(c, items, P):
    """線と文字を描く。P：座標 → pt の変換"""
    for it in items:
        if it["t"] == "poly":
            pts = it["pts"]
            if len(pts) < 2:
                continue
            fill = it.get("fill")
            stroke = it.get("stroke")
            path = c.beginPath()
            for lp in (it.get("loops") or [pts]):   # 穴のある形（合成した壁）は、全部の輪を 1 つの塗りにする（偶奇）
                path.moveTo(*P(*lp[0]))
                for q in lp[1:]:
                    path.lineTo(*P(*q))
                if it.get("closed") or it.get("loops"):
                    path.close()
            if fill:
                c.setFillGray(0 if fill == "k" else 1)
            c.setStrokeGray(it.get("gray", 0))  # グリッドの点線は薄い灰色（0〜1）。ほかは黒
            c.setLineWidth(max(0.08, it.get("lw") or 0.1) * MM)
            dash = it.get("dash")
            c.setDash([max(0.1, v) * MM for v in dash] if dash else [])
            c.drawPath(path, stroke=1 if stroke else 0, fill=1 if fill else 0)
        else:
            size = max(0.8, it.get("size") or 2.5)
            c.setFillGray(0)
            c.setFont(FONT, size * MM)
            c.saveState()
            c.translate(*P(*it["at"]))
            c.rotate(it.get("rot") or 0)
            s, a = it["s"], it.get("anchor")
            if a == "middle":
                c.drawCentredString(0, 0, s)
            elif a == "end":
                c.drawRightString(0, 0, s)
            else:
                c.drawString(0, 0, s)
            c.restoreState()
    c.setDash([])


def make_pdf_composed(pages):
    """編集画面が紙の mm（y 上向き）で並べ終えたページを、そのまま描く。pages：[{name, pw, ph, groups:[{clip:[x,y,w,h]|None, items}]}]
    返す：(PDF のバイト, [用紙の名前, ...])"""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    names = []
    for pg in pages:
        pw, ph = float(pg["pw"]), float(pg["ph"])
        c.setPageSize((pw * MM, ph * MM))
        c.setLineCap(0)
        c.setLineJoin(0)
        for gp in pg.get("groups") or []:
            c.saveState()
            if gp.get("clip"):
                x, y, w, h = gp["clip"]
                path = c.beginPath()
                path.rect(x * MM, y * MM, w * MM, h * MM)
                c.clipPath(path, stroke=0, fill=0)
            _draw_items(c, gp.get("items") or [], lambda x, y: (x * MM, y * MM))
            c.restoreState()
        c.showPage()
        names.append(str(pg.get("name", "")))
    c.save()
    return buf.getvalue(), names


def _page(c, title, items):
    x0, y0, x1, y1 = _bbox(items)
    w, h = (x1 - x0) / SCALE, (y1 - y0) / SCALE
    name, pw, ph = pick_paper(w, h)
    # 図の中心を、枠の中（下の欄を除く）の中心に
    cx = MARGIN + (pw - 2 * MARGIN) / 2
    cy = MARGIN + BAND + (ph - 2 * MARGIN - BAND) / 2
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2

    def P(x, y):  # 図の mm → 紙の pt
        return ((cx + (x - mx) / SCALE) * MM, (cy + (y - my) / SCALE) * MM)

    c.setPageSize((pw * MM, ph * MM))
    c.setLineCap(0)
    c.setLineJoin(0)
    _draw_items(c, items, P)
    c.setDash([])
    # 枠と下の欄
    c.setStrokeGray(0)
    c.setLineWidth(0.35 * MM)
    c.rect(MARGIN * MM, MARGIN * MM, (pw - 2 * MARGIN) * MM, (ph - 2 * MARGIN) * MM)
    c.setLineWidth(0.2 * MM)
    c.line(MARGIN * MM, (MARGIN + BAND) * MM, (pw - MARGIN) * MM, (MARGIN + BAND) * MM)
    # 目盛り：0〜5m（紙の 50mm）。1m ごとに区切り、交互に塗る
    bx, by = (MARGIN + 6) * MM, (MARGIN + 6) * MM
    c.setFillGray(0)
    for i in range(5):
        c.rect(bx + i * 10 * MM, by, 10 * MM, 1.6 * MM, stroke=1, fill=1 if i % 2 == 0 else 0)
    c.setFont(FONT, 2.4 * MM)
    for i in range(6):
        c.drawCentredString(bx + i * 10 * MM, by + 2.6 * MM, f"{i}m" if i == 5 else str(i))
    c.setFont(FONT, 2.2 * MM)
    c.drawString(bx, by - 3.6 * MM, "印刷は「実際のサイズ」（拡大・縮小なし）で。この目盛りが 50mm なら 1/100 です")
    c.setFont(FONT, 4.2 * MM)
    c.drawRightString((pw - MARGIN - 6) * MM, (MARGIN + 8.5) * MM, title)
    c.setFont(FONT, 2.8 * MM)
    c.drawRightString((pw - MARGIN - 6) * MM, (MARGIN + 3.5) * MM, f"縮尺 1/100　用紙 {name}")
    c.showPage()
    return name
