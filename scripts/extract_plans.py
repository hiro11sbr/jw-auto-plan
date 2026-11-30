"""Extract embedded raster images from the presentation PDF (page, size, placement).

pypdfium2（BSD/Apache・商用で使える）で画像を取り出す。PyMuPDF（AGPL）は使わない（11/25）。
名前 p<ページ>_x<xref>_<幅>x<高さ>.png の xref は pdfium が持っていないので、pypdf で調べる。
同じページに同じ大きさの画像が複数ある時（プラン1 の 3 ページ目：1504x1289 が 2 枚）は、出てくる順に対応させる。
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import pypdf
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

sys.stdout.reconfigure(encoding="utf-8")
pdf, outdir = Path(sys.argv[1]), Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)

# xref：(ページ, 幅, 高さ) ごとに、出てくる順の番号の列
xrefs = defaultdict(deque)
for pno, page in enumerate(pypdf.PdfReader(str(pdf)).pages, 1):
    for im in page.images:
        xrefs[(pno, *im.image.size)].append(im.indirect_reference.idnum)

doc = pdfium.PdfDocument(str(pdf))
for pno in range(len(doc)):
    page = doc[pno]
    H = page.get_height()
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
        w, h = obj.get_px_size()
        q = xrefs.get((pno + 1, w, h))
        xref = q.popleft() if q else 0   # 小さい画像も列から取る（順を合わせるため）
        # small images (logos, title strips) are skipped by area: a narrow house's plan can be
        # under 1000 px wide (プラン5 2F: 931 x 2077)
        if w * h < 1_000_000 or min(w, h) < 600:
            continue
        l, b, r, t = obj.get_bounds()     # pdfium は下が原点。PyMuPDF と同じ（上が原点）の Rect で出す
        dpi = w / ((r - l) / 72) if r > l else 0
        name = f"p{pno + 1}_x{xref}_{w}x{h}.png"
        obj.get_bitmap(render=False).to_pil().convert("RGB").save(outdir / name)
        print(name, "rect(pt)=", f"Rect({l}, {H - t}, {r}, {H - b})", f"dpi={dpi:.1f}")
