"""作図の共通の定数と小さな道具（壁の型・同じ線の壁をつなぐ・ブロックの線）（make_plan.py から分けた。11/23）"""
import json, os
import math
import sys
from collections import defaultdict

from pathlib import Path

import cv2
import ezjww
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import jp_text  # noqa: E402
from place_fittings import WINDOWS as pf_WINDOWS  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import polygonize, unary_union  # noqa: E402

ENTRANCE_WORDS = ("玄関片開き", "玄関親子")
CLOSE_GRIDS, CLOSE_RATIO = 3, 0.8  # footprint gap closing (grid_detection outline_close_*)
EPS = 1e-6
BOXES = []  # 玄関収納 bodies (x0, y0, x1, y1), mm: the 框 shows through them as dotted
ENT_RUNS = []  # 玄関収納 found in the drawing (entrance_storage.detect): dicts
TEXTS = []    # 図面に書く文字（階段の UP など。plan_stairs.py が足し、write_jww が書く。11/25）
CIRCLES = []  # 図面に描く円（階段の矢印の始点。同上）
EXPORT = []  # 画像から見つけた家具・造り付け・玄関収納（1/100 の plan-interchange に渡す。meta.json の furniture_export。11/23）
FURN = []  # stretches taken out of the walls as furniture: (horizontal, line_mm, a_mm, b_mm)


# ---------------------------------------------------------------- walls
class Wall:
    def __init__(self, p1, p2, ext):
        (x1, y1), (x2, y2) = p1, p2
        self.h = abs(y1 - y2) < EPS
        if self.h:
            self.c, self.a, self.b = y1, min(x1, x2), max(x1, x2)
        else:
            self.c, self.a, self.b = x1, min(y1, y2), max(y1, y2)
        self.ext = ext
        self.ext_in = ext  # as the input called it (before the outline reading)

    def pt(self, t):
        return (t, self.c) if self.h else (self.c, t)

    def contains(self, p):
        along, across = (p[0], p[1]) if self.h else (p[1], p[0])
        return abs(across - self.c) < EPS and self.a - EPS <= along <= self.b + EPS

    def rect(self, d, cap_a=0.0, cap_b=0.0):
        """Band of half-width d; cap_a / cap_b extend it past each end (square cap)."""
        a, b = self.a - cap_a, self.b + cap_b
        if self.h:
            return box(a, self.c - d, b, self.c + d)
        return box(self.c - d, a, self.c + d, b)


def merge_collinear(walls):
    """Union overlapping/touching walls on the same line."""
    lines = defaultdict(list)
    for w in walls:
        lines[(w.h, w.c)].append(w)
    out = []
    for (h, c), lst in lines.items():
        lst.sort(key=lambda w: w.a)
        cur = lst[0]
        for w in lst[1:]:
            if w.a <= cur.b + EPS:
                cur.b = max(cur.b, w.b)
                cur.ext = cur.ext or w.ext
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out


def node_kind(arms):
    n = len(arms)
    if n == 1:
        return "end"
    if n == 2:
        return "straight" if arms in ({"E", "W"}, {"N", "S"}) else "L"
    return {3: "T", 4: "X"}.get(n, "none")


SPUR_MAX = [0.0]


def cfg_spur_max_mm():
    return SPUR_MAX[0]


def rings_to_edges(geom):
    edges = []
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    for p in polys:
        if p.is_empty:
            continue
        for ring in [p.exterior, *p.interiors]:
            cs = list(ring.coords)
            edges += [(cs[i], cs[i + 1]) for i in range(len(cs) - 1)]
    return edges


def simplify_edges(edges):
    """Merge consecutive collinear axis-aligned edges and drop zero-length ones."""
    hs, vs = defaultdict(list), defaultdict(list)
    for (x1, y1), (x2, y2) in edges:
        if abs(y1 - y2) < EPS and abs(x1 - x2) > EPS:
            hs[round(y1, 3)].append(sorted((x1, x2)))
        elif abs(x1 - x2) < EPS and abs(y1 - y2) > EPS:
            vs[round(x1, 3)].append(sorted((y1, y2)))
    out = []
    for groups, horiz in ((hs, True), (vs, False)):
        for c, spans in groups.items():
            spans.sort()
            cur = spans[0]
            for s in spans[1:]:
                if s[0] <= cur[1] + EPS:
                    cur = [cur[0], max(cur[1], s[1])]
                else:
                    out.append((horiz, c, cur))
                    cur = s
            out.append((horiz, c, cur))
    return [((a, c), (b, c)) if h else ((c, a), (c, b)) for h, c, (a, b) in out]


def covered(e, edges):
    """Is edge e lying on top of (inside) one of the edges?"""
    (x1, y1), (x2, y2) = e
    for (u1, v1), (u2, v2) in edges:
        if abs(y1 - y2) < EPS and abs(v1 - v2) < EPS and abs(y1 - v1) < EPS:
            if min(u1, u2) - EPS <= min(x1, x2) and max(x1, x2) <= max(u1, u2) + EPS:
                return True
        if abs(x1 - x2) < EPS and abs(u1 - u2) < EPS and abs(x1 - u1) < EPS:
            if min(v1, v2) - EPS <= min(y1, y2) and max(y1, y2) <= max(v1, v2) + EPS:
                return True
    return False


INTERIOR_DOORS = ("片開き", "片引戸", "引違い戸", "両開き", "折戸")


def block_lines_mm(entities, pl, S):
    """Lines of a placed block in model mm (local paper mm -> scale, mirror, rotate, move)."""
    import math
    ang = math.radians(pl["rot"])
    ca, sa = math.cos(ang), math.sin(ang)
    out = []

    def tr(u, v):
        u, v = u * S * pl["sx"], v * S * pl["sy"]
        return (pl["pos"][0] + u * ca - v * sa, pl["pos"][1] + u * sa + v * ca)

    for e in entities:
        if e["type"] == "LINE":
            out.append((tr(e["start_x"], e["start_y"]), tr(e["end_x"], e["end_y"])))
        elif e["type"] == "ARC":
            n = 12
            pts = [tr(e["center_x"] + e["radius"] * math.cos(e["start_angle"] + e["arc_angle"] * i / n),
                      e["center_y"] + e["radius"] * math.sin(e["start_angle"] + e["arc_angle"] * i / n))
                   for i in range(n + 1)]
            out += list(zip(pts, pts[1:]))
    return out
