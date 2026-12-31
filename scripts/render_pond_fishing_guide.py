"""Render the illustrated 鱼塘自动钓鱼（白线路线）placement guide to PDF and docs PNGs.

The page is plain HTML with inline SVG grids, printed to PDF by headless Microsoft Edge (or Chrome).

    python scripts/render_pond_fishing_guide.py
    python scripts/render_pond_fishing_guide.py --html-only   # write the HTML next to the PDF, skip printing
    python scripts/render_pond_fishing_guide.py --images      # also export zh/en PNG diagrams to docs/images/pond-fishing/

Grids are written as rows of one character per tile:

    .  草地 / 空地       R  耕种土路 + 绿茵场白线     r  耕种土路，没印白线
    W  鱼塘水面          w  下沉一格鱼塘水面          X  鱼影（普通水面）
    x  鱼影（下沉水面）   B  跨水木桥                 H  低矮灌木（不遮挡跑道）
    T  大树              F  白色家具                 S  起点（白线路）
    E  终点（白线路）

White-line segments are drawn from each road tile's center toward its road neighbors, so corners,
Z bends and closed loops come out of the layout itself.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import html
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "zh-cn" / "manual" / "features" / "pond-fishing-guide.pdf"
IMAGES_DIR = ROOT / "docs" / "images" / "pond-fishing"

ROAD_TILES = set("RrSE")
LINED_TILES = set("RSE")
WATER_TILES = set("WwXxB")
SUNKEN_TILES = set("wx")

GRASS = "#cfe8b4"
GRASS_EDGE = "#b7d79a"
SOIL = "#6e4b30"
SOIL_FURROW = "#5c3d26"
WATER = "#5aaec7"
WATER_EDGE = "#4693ab"
WATER_RIPPLE = "#8ed3e6"
SUNKEN = "#418da6"
SUNKEN_CLIFF = "#275d70"
SUNKEN_RIPPLE = "#74bcd1"
FISH = "#163b4d"
BRIDGE = "#a87446"
BRIDGE_EDGE = "#7d512d"
LINE = "#ffffff"
CROWN = "#4f9a3f"
CROWN_EDGE = "#3a7a2d"
TRUNK = "#7a5230"
BUSH = "#2f7d4a"
BUSH_EDGE = "#215c36"
WRONG = "#d63c3c"
ACCENT = "#2f6fd6"


# --- SVG grid -------------------------------------------------------------------------------------------------


def _tile(ch: str, x: float, y: float, s: float, grid: list[str], i: int, j: int) -> list[str]:
    if ch in WATER_TILES:
        return _water_tile(ch, x, y, s, grid, i, j)
    out: list[str] = [
        f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="{GRASS}" stroke="{GRASS_EDGE}" stroke-width="1"/>'
    ]
    if ch in ROAD_TILES:
        out.append(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="{SOIL}"/>')
        for k in (0.22, 0.5, 0.78):
            out.append(
                f'<line x1="{x + 3}" y1="{y + s * k}" x2="{x + s - 3}" y2="{y + s * k}" '
                f'stroke="{SOIL_FURROW}" stroke-width="2" stroke-dasharray="5 4"/>'
            )
    elif ch == "F":
        out.append(
            f'<rect x="{x + s * 0.26}" y="{y + s * 0.12}" width="{s * 0.48}" height="{s * 0.76}" rx="{s * 0.08}" '
            f'fill="#ffffff" stroke="#9aa7b4" stroke-width="1.5"/>'
        )
        for k in (0.3, 0.46, 0.62, 0.76):
            out.append(
                f'<line x1="{x + s * 0.3}" y1="{y + s * k}" x2="{x + s * 0.7}" y2="{y + s * k}" '
                f'stroke="#c3ccd6" stroke-width="1"/>'
            )
    return out


def _water_tile(ch: str, x: float, y: float, s: float, grid: list[str], i: int, j: int) -> list[str]:
    sunken = ch in SUNKEN_TILES
    fill = SUNKEN if sunken else WATER
    edge = SUNKEN_CLIFF if sunken else WATER_EDGE
    ripple = SUNKEN_RIPPLE if sunken else WATER_RIPPLE
    out = [f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="{fill}" stroke="{edge}" stroke-width="0.7"/>']
    if sunken:
        if i == 0 or grid[i - 1][j] not in SUNKEN_TILES:
            out.append(f'<rect x="{x}" y="{y}" width="{s}" height="{s * 0.22}" fill="{SUNKEN_CLIFF}" fill-opacity="0.65"/>')
        if j == 0 or grid[i][j - 1] not in SUNKEN_TILES:
            out.append(f'<rect x="{x}" y="{y}" width="{s * 0.16}" height="{s}" fill="{SUNKEN_CLIFF}" fill-opacity="0.45"/>')
    ry1 = y + s * (0.42 if sunken else 0.34)
    ry2 = y + s * 0.72
    out.append(
        f'<path d="M{x + s * 0.18} {ry1} Q{x + s * 0.36} {ry1 - s * 0.07} {x + s * 0.54} {ry1} '
        f'T{x + s * 0.84} {ry1}" stroke="{ripple}" stroke-width="1.3" fill="none" stroke-linecap="round"/>'
    )
    out.append(
        f'<path d="M{x + s * 0.24} {ry2} Q{x + s * 0.44} {ry2 - s * 0.06} {x + s * 0.64} {ry2}" '
        f'stroke="{ripple}" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-opacity="0.85"/>'
    )
    if ch == "B":
        out.append(
            f'<rect x="{x + s * 0.06}" y="{y + s * 0.18}" width="{s * 0.88}" height="{s * 0.64}" rx="2" '
            f'fill="{BRIDGE}" stroke="{BRIDGE_EDGE}" stroke-width="1.4"/>'
        )
        for k in (0.28, 0.5, 0.72):
            out.append(
                f'<line x1="{x + s * k}" y1="{y + s * 0.18}" x2="{x + s * k}" y2="{y + s * 0.82}" '
                f'stroke="{BRIDGE_EDGE}" stroke-width="1.2"/>'
            )
    return out


def _overlay(ch: str, x: float, y: float, s: float) -> list[str]:
    cx, cy = x + s / 2, y + s / 2
    if ch in ("X", "x"):
        body = (
            f'<ellipse cx="{cx - s * 0.05}" cy="{cy}" rx="{s * 0.24}" ry="{s * 0.11}" '
            f'fill="{FISH}" fill-opacity="0.88"/>'
        )
        tail = (
            f'<polygon points="{cx + s * 0.15},{cy} {cx + s * 0.33},{cy - s * 0.12} '
            f'{cx + s * 0.33},{cy + s * 0.12}" fill="{FISH}" fill-opacity="0.88"/>'
        )
        ring = (
            f'<ellipse cx="{cx}" cy="{cy}" rx="{s * 0.36}" ry="{s * 0.22}" fill="none" '
            f'stroke="#d9f4ff" stroke-width="1" stroke-opacity="0.65"/>'
        )
        return [ring, body, tail]
    if ch == "H":
        r = s * 0.19
        return [
            f'<circle cx="{cx + dx * s}" cy="{cy + dy * s}" r="{r}" fill="{BUSH}" stroke="{BUSH_EDGE}" stroke-width="1"/>'
            for dx, dy in ((-0.14, 0.08), (0.14, 0.08), (0.0, -0.13))
        ]
    if ch == "T":
        return [
            f'<circle cx="{cx}" cy="{cy}" r="{s * 0.47}" fill="{CROWN}" fill-opacity="0.9" stroke="{CROWN_EDGE}" stroke-width="1.5"/>',
            f'<circle cx="{cx}" cy="{cy}" r="{s * 0.13}" fill="{TRUNK}" stroke="#5a3a1f" stroke-width="1"/>',
        ]
    return []


def grid_svg(
    rows: list[str],
    s: float = 34,
    wrong: tuple[tuple[int, int], ...] = (),
    marks: tuple[tuple[int, int, str], ...] = (),
    col_labels: tuple[str, ...] = (),
    col_widths: tuple[float, ...] | None = None,
    max_width: str | None = None,
    lang: str = "zh",
) -> str:
    h, w = len(rows), max(len(r) for r in rows)
    grid = [r.ljust(w, ".") for r in rows]
    cws = [s * (col_widths[j] if col_widths and j < len(col_widths) else 1.0) for j in range(w)]
    pad = 6
    xs = [pad]
    for cw in cws:
        xs.append(xs[-1] + cw)
    label_h = 22 if col_labels else 0
    width, height = xs[-1] + pad, h * s + 2 * pad + label_h
    parts: list[str] = []
    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            cw = cws[j]
            if cw != s and ch == ".":
                parts.append(
                    f'<rect x="{xs[j]}" y="{pad + i * s}" width="{cw}" height="{s}" '
                    f'fill="{GRASS}" stroke="{GRASS_EDGE}" stroke-width="1"/>'
                )
            else:
                parts += _tile(ch, xs[j], pad + i * s, s, grid, i, j)

    lw = s * 0.16
    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            if ch not in LINED_TILES:
                continue
            cx, cy = xs[j] + cws[j] / 2, pad + i * s + s / 2
            ends = []
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if not (0 <= ni < h and 0 <= nj < w) or grid[ni][nj] not in ROAD_TILES:
                    continue
                fi, fj = ni + di, nj + dj
                beyond = grid[fi][fj] if 0 <= fi < h and 0 <= fj < w else "."
                if grid[ni][nj] in LINED_TILES or beyond in ROAD_TILES:
                    ends.append((cx + dj * cws[j] / 2, cy + di * s / 2))
            if not ends:
                parts.append(f'<circle cx="{cx}" cy="{cy}" r="{lw / 2}" fill="{LINE}"/>')
            for ex, ey in ends:
                parts.append(
                    f'<line x1="{cx}" y1="{cy}" x2="{ex}" y2="{ey}" stroke="{LINE}" stroke-width="{lw}" stroke-linecap="round"/>'
                )

    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            parts += _overlay(ch, xs[j], pad + i * s, s)

    start_txt = "起" if lang == "zh" else "S"
    end_txt = "终" if lang == "zh" else "E"
    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            if ch in "SE":
                cx, cy = xs[j] + cws[j] / 2, pad + i * s + s / 2
                color = ACCENT if ch == "S" else "#8a4bd6"
                parts.append(f'<circle cx="{cx}" cy="{cy}" r="{s * 0.3}" fill="{color}" stroke="#fff" stroke-width="2"/>')
                parts.append(
                    f'<text x="{cx}" y="{cy + s * 0.12}" text-anchor="middle" font-size="{s * 0.34}" '
                    f'font-weight="700" fill="#fff">{start_txt if ch == "S" else end_txt}</text>'
                )

    for i, j in wrong:
        x, y, cw = xs[j], pad + i * s, cws[j]
        parts.append(
            f'<rect x="{x + 1.5}" y="{y + 1.5}" width="{cw - 3}" height="{s - 3}" fill="none" stroke="{WRONG}" '
            f'stroke-width="3" stroke-dasharray="6 3"/>'
        )

    for i, j, text in marks:
        x, y = xs[j] + cws[j] - 4, pad + i * s + 4
        parts.append(f'<circle cx="{x}" cy="{y}" r="9" fill="#f2a516" stroke="#fff" stroke-width="1.5"/>')
        parts.append(f'<text x="{x}" y="{y + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">{text}</text>')

    for j, text in enumerate(col_labels):
        if text:
            parts.append(
                f'<text x="{xs[j] + cws[j] / 2}" y="{pad + h * s + 16}" text-anchor="middle" font-size="10.5" '
                f'fill="#333">{html.escape(text)}</text>'
            )

    style = f' style="max-width:{max_width}"' if max_width else ""
    return (
        f'<svg class="grid" viewBox="0 0 {width} {height}" width="{width}" height="{height}"{style} '
        f'xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, Segoe UI, sans-serif">{"".join(parts)}</svg>'
    )


def _road_legend(s: float) -> str:
    """Single road tile icon showing a continuous vertical white line."""
    pad = 4
    w = h = s + 2 * pad
    x, y = pad, pad
    lw = s * 0.18
    parts = [
        f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="{SOIL}" stroke="{GRASS_EDGE}" stroke-width="1"/>',
    ]
    for k in (0.22, 0.5, 0.78):
        parts.append(
            f'<line x1="{x + 2.5}" y1="{y + s * k}" x2="{x + s - 2.5}" y2="{y + s * k}" '
            f'stroke="{SOIL_FURROW}" stroke-width="1.8" stroke-dasharray="4 3"/>'
        )
    parts.append(
        f'<line x1="{x + s / 2}" y1="{y}" x2="{x + s / 2}" y2="{y + s}" stroke="{LINE}" stroke-width="{lw}"/>'
    )
    return f'<svg class="grid" viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'


# --- Layouts --------------------------------------------------------------------------------------------------

SHORE_HALF_OFFSET = [
    ".R.WWWW",
    ".R.WXWW",
    ".R.WWWW",
]
SHORE_HALF_WIDTHS = (1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0)

SHORE_STEPPED_BACK = [
    ".R..WWW",
    ".R..XWW",
    ".R..WWW",
]
SHORE_STEPPED_WIDTHS = (1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0)

# Best-practice layout inspired by PetitMaker (https://petitmaker.com.cn/)「花树鱼虫」ring pond:
# Outer ring of 8 segmented ponds separated by 1-tile grass land bridges, inner closed white-line loop
# with Z-bend corners, low shrubs beside the track, and trees shifted 2 tiles inward so crowns never block the line.
MAIN_LOOP = [
    ".www.WWWW.WWW.",
    "wwxw.WXWW.WWXW",
    "www.RRRRRR.WWW",
    "ww.RR.HH.RR.WW",
    "..RR......RR..",
    "WWRH..TT..HRww",
    "WXR........Rwx",
    "WWR........Rww",
    "WWRH..TT..HRww",
    "..RR......RR..",
    "WW.RR.HH.RR.WW",
    "WWW.RRSRRR.WWW",
    "WWXW.WWXW.WXWW",
    ".WWW.WWWW.WWW.",
]

OPEN_TURNAROUND = [
    "..EWWWW.",
    "..RWWXW.",
    "..RWWWW.",
    ".RRWWWW.",
    ".RWXWWW.",
    ".RWWWW..",
    ".SWWWW..",
]

CLOSED_LOOP_SMALL = [
    ".RRRRRR.",
    ".RWWWWR.",
    ".RWXXWR.",
    ".RWWWWR.",
    ".RRSRRR.",
]

ZBEND_SHORE = [
    "..EWW..",
    "..RWW..",
    "..RXW..",
    ".RRWW..",
    ".RWWW..",
    ".SWXW..",
]

SUNKEN_AND_BRIDGE = [
    ".Rwwww.",
    ".Rwxww.",
    ".Rwwww.",
    ".R.....",
    ".RWWWW.",
    ".RWXWW.",
    ".SWWWW.",
]

WRONG_CASES: list[tuple[str, str, list[str], tuple[tuple[int, int], ...], str, str]] = [
    (
        "岔路",
        "Fork",
        ["..RWW", "..RWW", "RRRRR", "..RWW", "..SWW"],
        ((2, 2),),
        "路上分出岔口，程序不知道往哪边拐。整条路只能是一条单线或单环。",
        "The road branches and the task cannot decide which way to turn. Keep it a single line or one clean loop.",
    ),
    (
        "白线断了 / 漏印",
        "Broken or Missing Line",
        [".EWW.", ".RWW.", ".rWW.", ".RWW.", ".SWW."],
        ((2, 1),),
        "某一格忘了印「绿茵场」，走到这里会被当成尽头提前掉头或停止。",
        "One tile is missing the Green Field print, so the task treats it as a dead end and turns or stops early.",
    ),
    (
        "路铺了两格宽",
        "Two-Tile-Wide Road",
        ["RrWW.", "RrWW.", "RrXW.", "RrWW.", "SrWW."],
        ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
        "路只能一格宽，旁边多出来的土路会影响白线中心线提取和靠岸回线。",
        "The road must be one tile wide. Extra soil tiles confuse center-line tracking and shoreline return.",
    ),
    (
        "白线离鱼塘太远",
        "Road Too Far From Pond",
        ["R..WW", "R..XW", "R..WW", "R..WW", "S..WW"],
        ((1, 1), (1, 2), (2, 1), (2, 2)),
        "地形与路面本身错位 0.5 格，多往外退 1 格铺路就会离水 1.5 格，水面视野变窄且容易超出靠岸步距。",
        "Terrain and road grids are already offset by 0.5 tiles; stepping back 1 road tile leaves 1.5 tiles and hurts reach.",
    ),
    (
        "白线跨过木桥",
        "Route Crossing a Bridge",
        ["WRWW.", "WRWW.", "WBBW.", "WRWW.", "WSWW."],
        ((2, 1), (2, 2)),
        "木桥上无法印白线，会打断巡逻路线；白线应始终铺在连续陆地岸边。",
        "Wooden bridges cannot hold a continuous white line and break patrol; keep the road on solid land.",
    ),
    (
        "路边放了白色家具",
        "White Furniture Beside Road",
        [".RWW.", "FRWW.", ".RXW.", ".SWW."],
        ((1, 0),),
        "白色躺椅、栅栏等家具在夜晚会被误认为白线。路上和路边不要放家具装饰。",
        "White furniture such as loungers can be mistaken for the white line at night. Keep road edges clear.",
    ),
    (
        "树冠挡住白线或起点",
        "Tree Crown Blocking Line",
        [".RWW.", ".RWW.", "TRWW.", ".SWW."],
        ((2, 0),),
        "俯视视角下紧贴跑道的大树树冠会遮挡白线；可把大树挪到内侧两格，跑道旁改放低矮灌木。",
        "Trees right next to the track hide the white line; swap them with shrubs 2 tiles inward.",
    ),
    (
        "鱼塘过宽够不到深处",
        "Pond Too Wide (One Side)",
        ["RWWWWW", "RWWWWX", "RWWWWW", "SWWWWW"],
        ((1, 5),),
        "单侧岸边钓鱼时塘宽超过 5 格，远端鱼影会超出抛竿距离；宽塘建议环塘铺线。",
        "From one bank, fish beyond ~5 tiles are out of cast range; lay a closed loop around wide ponds.",
    ),
]


# --- Page styles ----------------------------------------------------------------------------------------------

CSS = """
@page { size: A4; margin: 13mm 14mm 15mm 14mm; }
* { box-sizing: border-box; }
body { font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; color: #1f2328;
       font-size: 10.2pt; line-height: 1.62; margin: 0; }
h1 { font-size: 21pt; margin: 0 0 4pt; letter-spacing: 0.5pt; }
h2 { font-size: 13.5pt; margin: 16pt 0 6pt; padding-bottom: 3pt; border-bottom: 2px solid #2f6fd6; break-after: avoid; }
h3 { font-size: 11pt; margin: 11pt 0 4pt; break-after: avoid; }
p { margin: 4pt 0; }
ul, ol { margin: 4pt 0; padding-left: 18pt; }
li { margin: 2pt 0; }
.sub { color: #57606a; font-size: 9.8pt; }
.cover { border-left: 6px solid #2f6fd6; padding: 4pt 0 4pt 12pt; margin-bottom: 10pt; }
.key { background: #eef4ff; border: 1px solid #c9dafc; border-radius: 6px; padding: 8pt 12pt; margin: 8pt 0; }
.tip { background: #eefaf0; border: 1px solid #bfe3c6; border-radius: 6px; padding: 8pt 12pt; margin: 8pt 0; }
.warn { background: #fff4ec; border: 1px solid #f5cfb0; border-radius: 6px; padding: 8pt 12pt; margin: 8pt 0; }
.key b { color: #0b3d91; }
.warn b { color: #9a3b00; }
.tip b { color: #1d6b2e; }
figure { margin: 7pt 0; text-align: center; break-inside: avoid; }
figcaption { font-size: 9.2pt; color: #57606a; margin-top: 3pt; }
.row { display: flex; gap: 14pt; align-items: flex-start; break-inside: avoid; }
.row > .col { flex: 1; min-width: 0; }
.row.figs { justify-content: center; gap: 26pt; }
.row.figs figure { margin: 4pt 0; }
.legend { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6pt 10pt; margin: 6pt 0; break-inside: avoid; }
.legend .item { display: flex; align-items: center; gap: 6pt; font-size: 9.2pt; line-height: 1.35; }
.legend svg { flex: none; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 9.5pt; break-inside: avoid; }
th, td { border: 1px solid #d0d7de; padding: 4pt 6pt; text-align: left; vertical-align: top; }
th { background: #f3f5f8; }
.wrong-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 9pt; }
.wrong { border: 1px solid #f0c4c4; border-radius: 6px; padding: 6pt; break-inside: avoid; text-align: center; }
.wrong h4 { margin: 0 0 4pt; font-size: 9.6pt; color: #b42318; }
.wrong h4::before { content: "✗ "; }
.wrong p { font-size: 8.6pt; line-height: 1.42; text-align: left; margin: 4pt 0 0; color: #3d444d; }
.check li { list-style: none; margin-left: -14pt; }
.check li::before { content: "☐ "; color: #2f6fd6; font-weight: 700; }
.steps > li { margin-bottom: 5pt; }
kbd { border: 1px solid #b6bec8; border-bottom-width: 2px; border-radius: 3px; padding: 0 4pt; font-size: 8.8pt;
      background: #f6f8fa; font-family: Consolas, monospace; }
.mark { display: inline-block; width: 15px; height: 15px; border-radius: 50%; background: #f2a516; color: #fff;
        font-size: 9.5px; font-weight: 700; text-align: center; line-height: 15px; vertical-align: 1px; }
.bp-row { display: flex; gap: 12pt; align-items: flex-start; break-inside: avoid; margin: 6pt 0; }
.bp-row .bp-figs { display: flex; gap: 8pt; flex: 0 0 auto; align-items: flex-start; }
.bp-row img { border: 1px solid #d0d7de; border-radius: 6px; display: block; }
.bp-row .bp-note { flex: 1; min-width: 0; font-size: 9.6pt; }
.footer { margin-top: 16pt; font-size: 8.4pt; color: #8c959f; text-align: center; }
"""


# --- HTML sections --------------------------------------------------------------------------------------------


def _legend(lang: str = "zh") -> str:
    if lang == "en":
        items = [
            (_road_legend(24), "<b>White-line road</b><br>Tilled Soil + Green Field"),
            (grid_svg(["W"], s=26, lang="en"), "<b>Pond water</b><br>Standard inland pond"),
            (grid_svg(["w"], s=26, lang="en"), "<b>Sunken pond</b><br>1-tile sunken water"),
            (grid_svg(["X"], s=26, lang="en"), "<b>Fish shadow</b><br>Detected by AI in water"),
            (grid_svg(["S"], s=26, lang="en"), "<b>Start</b><br>Stand on this white line"),
            (grid_svg(["E"], s=26, lang="en"), "<b>Dead end</b><br>180° turn or stop"),
            (grid_svg(["H"], s=26, lang="en"), "<b>Low shrub</b><br>Safe beside the track"),
            (grid_svg(["."], s=26, wrong=((0, 0),), lang="en"), "<b>Red dashed box</b><br>Incorrect placement"),
        ]
    else:
        items = [
            (_road_legend(24), "<b>白线路</b><br>耕种土路 + 印花「绿茵场」"),
            (grid_svg(["W"], s=26), "<b>鱼塘水面</b><br>平地挖出的水塘 / 内陆湖"),
            (grid_svg(["w"], s=26), "<b>下沉鱼塘</b><br>下沉一格的水塘"),
            (grid_svg(["X"], s=26), "<b>鱼影</b><br>AI 在水面内识别的目标"),
            (grid_svg(["S"], s=26), "<b>起点</b><br>人站在这格白线上"),
            (grid_svg(["E"], s=26), "<b>终点</b><br>开放线尽头（可自动掉头）"),
            (grid_svg(["H"], s=26), "<b>低矮灌木</b><br>贴跑道放置不遮挡白线"),
            (grid_svg(["."], s=26, wrong=((0, 0),)), "<b>红色虚线</b><br>错误的位置"),
        ]
    return '<div class="legend">' + "".join(
        f'<div class="item">{svg}<span>{text}</span></div>' for svg, text in items
    ) + "</div>"


def _wrong_cases() -> str:
    cells = []
    for title_zh, _title_en, rows, wrong, text_zh, _text_en in WRONG_CASES:
        cw = (1.0, 1.0, 0.5, 1.0, 1.0) if title_zh == "白线离鱼塘太远" else None
        cells.append(
            f'<div class="wrong"><h4>{html.escape(title_zh)}</h4>{grid_svg(rows, s=22, wrong=wrong, col_widths=cw)}'
            f"<p>{html.escape(text_zh)}</p></div>"
        )
    return '<div class="wrong-grid">' + "".join(cells) + "</div>"


def _section_overview_and_prep() -> str:
    band_ok = grid_svg(
        SHORE_HALF_OFFSET,
        s=42,
        col_labels=("草地", "白线路", "0.5格", "鱼塘", "鱼影", "鱼塘", "鱼塘"),
        col_widths=SHORE_HALF_WIDTHS,
    )
    band_far = grid_svg(
        SHORE_STEPPED_BACK,
        s=42,
        wrong=((0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (2, 3)),
        col_labels=("草地", "白线路", "1格", "0.5", "鱼塘", "鱼影", "鱼塘"),
        col_widths=SHORE_STEPPED_WIDTHS,
    )
    return f"""
<div class="cover">
  <h1>鱼塘自动钓鱼 · 白线路线摆放说明</h1>
  <div class="sub">Obsyc ·「鱼塘自动钓鱼」任务 · 耕种土路 + 绿茵场白线 + 轻量 AI 水面分割方案</div>
</div>

<p>鱼塘自动钓鱼会沿着一条<b>印着白线的土路</b>自动巡逻，同时使用轻量本地 AI 模型实时识别鱼塘水面与鱼影。
发现可抛竿鱼影后，角色会先自动向岸边迈步贴近空气墙，再闭环瞄准抛竿与收线，钓完回到白线上继续巡逻。
白天、黄昏、夜间均可稳定运行；你要做的主要是一件事：<b>按下面的规则紧贴鱼塘边把白线路铺好，且不让杂物或树冠遮挡跑道</b>。</p>

<div class="key">
<b>一句话记住：</b>紧贴鱼塘岸边铺一条 <b>一格宽、连续不断的白线路</b>（耕种土路 + 印花「绿茵场」），游戏地形与路面网格错位，紧贴铺设时路与水边自然空出 <b>0.5 格</b> 草地；<b>鱼塘边不要有遮挡跑道的事物</b>。
可以首尾相连铺成 <b>环塘闭环</b> 无限挂机，也可以铺成 <b>开放折返线</b> 到头自动 180° 掉头往返。
</div>

<h2>1. 图例</h2>
{_legend()}

<h2>2. 鱼塘与岸边结构（0.5 格网格错位）</h2>
<div class="row figs">
  <figure>{band_ok}<figcaption>推荐：紧贴岸边铺路（地形与路面错位 0.5 格）</figcaption></figure>
  <figure>{band_far}<figcaption>不推荐：多往外退 1 格（间距变为 1.5 格，过远）</figcaption></figure>
</div>
<ul>
  <li>游戏里<b>挖水塘（地形）</b>与<b>刷跑道（路面）</b>的网格天然错位 <b>0.5 格</b>，不存在整数 0 格、1 格或 2 格间隔——直接紧贴着鱼塘边铺路即可，此时路与水边自然留出 <b>0.5 格</b> 草皮。</li>
  <li>巡逻时发现鱼影后，程序会自动跨过这 0.5 格草皮向水边贴近直到顶到岸边空气墙再抛竿，钓完自动回线；鱼塘在路的左边、右边或两侧均可自动识别。</li>
</ul>

<h2>3. 需要准备的东西</h2>
<table>
  <tr><th style="width:18%">用途</th><th style="width:34%">游戏里放什么</th><th>说明</th></tr>
  <tr><td><b>白线路</b></td><td>建造 → 路面「<b>耕种土路</b>」<br>建造 → 印花「<b>绿茵场</b>」</td>
      <td>先铺一格宽耕种土路，再在<b>每一格</b>路上印绿茵场，让白线沿路中间连成一整条线。</td></tr>
  <tr><td><b>鱼塘 / 内陆湖</b></td><td>家园自挖鱼塘，或内陆湖岸边</td>
      <td>平地鱼塘、<b>下沉一格鱼塘</b>均支持。单侧岸边钓鱼建议塘宽 3–5 格；更宽的鱼塘建议绕塘铺一圈闭环。</td></tr>
  <tr><td><b>角色身上</b></td><td>鱼竿、便携食物</td>
      <td>启动后自动通过 <kbd>Tab</kbd> 工具轮盘换上鱼竿；快捷栏放好食物，饥饿值为 0 时自动按 <kbd>Z</kbd> 吃食物。</td></tr>
</table>
"""


def _section_examples_and_rules() -> str:
    main = grid_svg(
        MAIN_LOOP,
        s=27,
        marks=((11, 6, "1"), (4, 2, "2"), (1, 2, "3"), (4, 0, "4"), (5, 3, "5"), (5, 6, "6")),
    )
    sunken = grid_svg(SUNKEN_AND_BRIDGE, s=34, marks=((1, 3, "A"), (3, 3, "B"), (5, 3, "C")))
    loop_fig = grid_svg(CLOSED_LOOP_SMALL, s=30)
    open_fig = grid_svg(OPEN_TURNAROUND, s=30, marks=((0, 2, "折"), (3, 1, "Z")))
    zbend_fig = grid_svg(ZBEND_SHORE, s=30, marks=((3, 1, "Z"),))
    bp_crop_uri = (IMAGES_DIR / "blueprint-pond-crop.png").resolve().as_uri()
    bp_card_uri = (IMAGES_DIR / "blueprint-card.png").resolve().as_uri()

    return f"""
<h2>4. 最佳实践示例（环形分段鱼塘 + 内圈闭环跑道）</h2>
<div class="row">
  <div class="col" style="flex:0 0 auto">{main}</div>
  <div class="col">
    <p><span class="mark">1</span> <b>起点</b>：人站在白线路上，把镜头转到白线朝屏幕上方（环塘闭环任意一段直路都可作为起点）。</p>
    <p><span class="mark">2</span> <b>四角 Z 字弯</b>：内圈跑道在四个斜角呈阶梯状 Z 字弯连成闭环，程序会沿白线平滑贴线过弯，无需刻意修成直角。</p>
    <p><span class="mark">3</span> <b>下沉 / 瀑布鱼塘</b>：外圈鱼塘下沉一格也可直接识别；上缘落点若被草皮遮挡，程序会自动上移显露落点后再抛竿。</p>
    <p><span class="mark">4</span> <b>草地陆桥分隔</b>：相邻鱼塘之间的 1 格草地陆桥会被 AI 自动判定为阻隔，不会隔草空抛到隔壁水塘。</p>
    <p><span class="mark">5</span> <b>灌木贴跑道</b>：跑道内侧改放低矮灌木（或留空），不会在俯视视角下遮挡白线。</p>
    <p><span class="mark">6</span> <b>大树向内退两格</b>：将原本紧贴跑道的大树移到更靠内的位置，彻底避免树冠遮挡跑道。</p>
  </div>
</div>

<h3>实测参考蓝图与改造方法</h3>
<div class="bp-row">
  <div class="bp-figs">
    <figure style="margin:0"><img src="{bp_crop_uri}" style="width:155px" alt="左上角环形鱼塘区域"/><figcaption>左上角环形鱼塘区域</figcaption></figure>
    <figure style="margin:0"><img src="{bp_card_uri}" style="width:128px" alt="完整参考蓝图"/><figcaption>完整参考蓝图（含规划码）</figcaption></figure>
  </div>
  <div class="bp-note">
    <p>左图为实测可用的环形鱼塘参考蓝图（可将右侧完整图导入 <b>https://petitmaker.com.cn/</b> 查看逐格规划）。套用时只需做一处小改动：</p>
    <ol>
      <li>沿左上角外圈分段鱼塘的内侧岸边，紧贴水边铺一圈一格宽白线路（四角斜边走阶梯 Z 字弯闭环）。</li>
      <li><b>把跑道侧的大树，和树向内两格位置的灌木丛交换位置</b>，防止俯视视角下大树树冠遮挡白线跑道。</li>
      <li>实践中只要<b>鱼塘边没有遮挡跑道的事物</b>（大树树冠、白色高亮家具等），就能稳定跑顺。</li>
    </ol>
  </div>
</div>

<h2>5. 鱼塘地形与自动适配要点</h2>
<div class="row">
  <div class="col" style="flex:0 0 auto">{sunken}</div>
  <div class="col">
    <ul>
      <li><b>自动靠岸顶空气墙</b>：发现鱼影后会先向水面迈步贴近岸边，避免因白线离岸稍远导致短抛或够不到远处鱼影；钓完自动回线继续巡逻。</li>
      <li><b>下沉一格鱼塘（<span class="mark">A</span>）</b>：支持直接在下沉鱼塘岸边垂钓。当角色站在下沉塘南岸朝上抛竿、落点圆圈被岸沿草皮遮住时，程序会自动拉高落点直到清晰露出再松手。</li>
      <li><b>草地陆桥隔断（<span class="mark">B</span>）</b>：如果两片鱼塘中间隔了草地，程序会自动校验岸边到鱼影之间是否连通水面，不会跨越草地乱抛。</li>
      <li><b>真实浮标脱钩补抛（<span class="mark">C</span>）</b>：若鱼影在抛竿瞬间游开导致落点擦边，程序会追踪水面浮标与鱼影位置，几秒内快速收杆并原位补抛一次；多条小鱼聚集围观时也会保留充足等待时间，不会提前扯杆。</li>
    </ul>
  </div>
</div>

<h2>6. 转弯、环塘闭环与折返线</h2>
<div class="row figs">
  <figure>{loop_fig}<figcaption>环塘闭环（推荐无限挂机）</figcaption></figure>
  <figure>{open_fig}<figcaption>开放折返线（含 Z 字弯与尽头掉头）</figcaption></figure>
  <figure>{zbend_fig}<figcaption>Z 字弯沿岸走位</figcaption></figure>
</div>
<div class="tip"><b>与「自动砍树」的重要区别：</b>自动砍树禁止铺成闭环，但<b>鱼塘自动钓鱼完全支持环塘闭环</b>！
如果场地允许，绕鱼塘铺一圈是最省心的挂机布局；若只方便沿一侧岸边铺线，保持「白线终点动作」为默认的「终点掉头往返」即可自动 180° 折返巡逻。</div>
<ul>
  <li><b>直角弯与 Z 字弯</b>：均采用 2D 连续轨迹跟踪，沿白线平滑拐弯或横移，不必刻意把岸边修成笔直一条线。</li>
  <li><b>禁止岔路</b>：无论闭环还是折返线，整条白线都不能分出 T 字或十字岔口。</li>
</ul>

<h2>7. 常见错误</h2>
{_wrong_cases()}
<div class="warn"><b>核心避坑原则：</b>只要鱼塘边和白线跑道旁<b>没有遮挡跑道的事物</b>（尤其是贴跑道的大树树冠、白色躺椅/白色栅栏等高亮家具）即可稳定运行；若原蓝图在跑道边种了树，把树与内侧灌木对调位置最省事。</div>
"""


def _section_usage_options_faq() -> str:
    return """
<h2>8. 开始运行</h2>
<ol class="steps">
  <li>在 Obsyc 左栏底部点「<b>添加任务</b> → 自动钓鱼、做菜与砍树」，加入并勾选「<b>鱼塘自动钓鱼</b>」。</li>
  <li>确认背包里有<b>鱼竿</b>，快捷栏放好<b>便携食物</b>。</li>
  <li>进游戏，人站到<b>白线路上</b>（开放线站在起点，环塘闭环站在任意一段直路上），把镜头大致转到<b>白线朝屏幕上方</b>，确保前方一段白线不被树冠挡住。</li>
  <li>点「<b>开始任务</b>」（或按 <kbd>F10</kbd>）。之后不要动鼠标和键盘。</li>
</ol>
<p>运行时会自动切到鱼竿并压低至最俯视视角沿白线巡逻，发现鱼影自动靠岸瞄准抛竿收线，并计入「鱼塘钓鱼」独立统计。</p>
<p><b>任务会在这些情况停止：</b>达到计划钓获条数或自定义停止条件；触发长时间无鱼获停止；开放线设为「走到白线终点自动停止」且到达尽头；背包满、无食物可吃或联机生机耗尽；手动点「停止任务」（或按 <kbd>F11</kbd>）。</p>

<h2>9. 参数选项</h2>
<table>
  <tr><th style="width:27%">选项</th><th style="width:24%">默认</th><th>说明</th></tr>
  <tr><td>计划钓获条数</td><td>无限巡逻（推荐）</td><td>默认沿鱼塘白线持续巡逻钓鱼，直到背包满、无食物或触发其他停止条件；也可改为 20 / 50 / 100 条。</td></tr>
  <tr><td>自定义停止条件</td><td>关闭</td><td>开启后可自定义目标钓获条数和/或最长运行时长（分钟），达到任一条件即停止。</td></tr>
  <tr><td>长时间未有鱼获停止</td><td>5 分钟</td><td>连续超过设定分钟数未成功钓获时自动停止，防止异常卡住空耗时间；填 0 关闭。</td></tr>
  <tr><td>鱼影目标策略</td><td>全部鱼影（默认）</td><td>可选「全部鱼影」「优先金边高品质鱼影」或「仅钓金边高品质鱼影」。</td></tr>
  <tr><td>白线终点动作</td><td>终点掉头往返（推荐）</td><td>开放白线走到尽头时默认旋转 180° 往返巡逻；也可改为「走到白线终点自动停止」。环塘闭环路线自动沿转角循环，不受此项限制。</td></tr>
  <tr><td>游戏日照设置（日出 / 日落）</td><td>07:00 / 16:00</td><td>填游戏里「气象钟 → 日照」设的日出、日落时间（按服务器时间 UTC+8）。没改过保持默认，见下方说明。</td></tr>
  <tr><td>饥饿值为 0 时自动吃食物</td><td>开启（推荐）</td><td>没力气时自动按 <kbd>Z</kbd> 吃快捷栏食物；没有食物时安全停止。</td></tr>
  <tr><td>统计钓获鱼类名称</td><td>开启（推荐）</td><td>收杆后 OCR 识别鱼类名称与品质，写入「鱼塘钓鱼」专属统计报表。</td></tr>
  <tr><td>自动领取络米足迹</td><td>关闭</td><td>开启后任务期间会顺带自动领取已完成的络米足迹奖励。</td></tr>
</table>

<h3>日照设置怎么填</h3>
<p>鱼塘自动钓鱼主要依赖本地 AI 语义分割识别水面与白线，全天光照适应性很强；同时保留了按服务器时间（北京时间 UTC+8）计算的日照色域作为辅助兜底。</p>
<ul>
  <li>游戏默认日照为<b>日出 07:00、日落 16:00</b>；若在「气象钟 → 日照」改过时间，请同步填入自己的日出/日落时间（如 06:00 / 18:00）。</li>
  <li>游戏里修改日照要到<b>次日 06:00 后</b>才生效；修改当天请先保持原来的时间。</li>
  <li>若填错（白昼或夜晚不足 6 小时、格式错误），日志会提示并自动回退到 07:00 / 16:00。</li>
</ul>

<h2>10. 遇到问题</h2>
<table>
  <tr><th style="width:31%">现象</th><th>怎么办</th></tr>
  <tr><td>提示「未在角色脚下找到白线」</td><td>人站到白线上，把镜头转到白线朝屏幕上方后再开始；确保起点前方白线没有被树冠挡住。</td></tr>
  <tr><td>走到一半提前掉头或停止</td><td>检查该处白线是否漏印「绿茵场」、是否铺成了两格宽土路，或被大树树冠/家具遮挡。</td></tr>
  <tr><td>看到鱼影却不抛竿 / 抛不到</td><td>检查白线是否紧贴鱼塘岸边铺设（自然错位 0.5 格，不要多往外退格），或鱼塘过宽导致鱼影超出抛竿距离；宽塘建议铺环塘闭环。</td></tr>
  <tr><td>跨过草地陆桥或木桥附近异常</td><td>木桥上不要铺白线；两塘之间的草地陆桥会自动判定隔断，可沿陆桥一侧或环塘铺线。</td></tr>
  <tr><td>傍晚或入夜偶尔丢白线</td><td>确认「游戏日照设置」与气象钟一致，且路边没有白色高亮家具干扰。</td></tr>
  <tr><td>漏鱼、卡岸、拐错弯等其他问题</td><td>在「设置 → 调试」打开「开发模式」再跑一遍，然后用「设置 → 调试 → 导出日志」打包反馈。</td></tr>
</table>

<h2>11. 摆完自查</h2>
<ul class="check">
  <li>路面全是耕种土路，一格宽，连续不断，没有岔口（可铺成环塘闭环，也可铺成开放折返线）。</li>
  <li>每一格路都印了「绿茵场」，白线连成一整条，拐角和 Z 字弯处也连贯拐过。</li>
  <li>白线路紧贴鱼塘岸边铺设（地形与路面自然错位 0.5 格草地，不多往外退格），不跨木桥；单侧钓鱼塘宽适中（建议 3–5 格），宽塘已铺环塘闭环。</li>
  <li>鱼塘边与跑道旁没有遮挡跑道的事物（贴跑道的大树已挪到内侧或换为低矮灌木，且无白色家具装饰）。</li>
  <li>背包带有鱼竿，快捷栏放好便携食物。</li>
  <li>启动前角色站在白线上，镜头大致朝向白线前方（白线朝屏幕上方）。</li>
</ul>

<div class="footer">Obsyc · 鱼塘自动钓鱼白线路线摆放说明 · 由 scripts/render_pond_fishing_guide.py 生成</div>
"""


def build_html() -> str:
    body = _section_overview_and_prep() + _section_examples_and_rules() + _section_usage_options_faq()
    return (
        '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        "<title>Obsyc 鱼塘自动钓鱼 · 白线路线摆放说明</title>"
        f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n"
    )


# --- Printing & PNG export ------------------------------------------------------------------------------------


def find_browser() -> str | None:
    candidates = [
        os.environ.get("OBSYC_PDF_BROWSER"),
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def print_pdf(html_path: Path, pdf_path: Path, browser: str) -> None:
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )


def _crop_white_png(png_path: Path, pad: int = 8) -> None:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
    if img is None:
        return
    mask = np.any(img < 252, axis=2)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return
    h, w = img.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    cv2.imwrite(str(png_path), img[y0:y1, x0:x1])


def _screenshot_snippet(snippet_html: str, out_png: Path, browser: str, viewport: str = "920,920") -> None:
    page = (
        '<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
        f"{CSS}\n"
        "html,body{background:#fff;margin:0;padding:10px;display:inline-block;}"
        ".legend{width:840px;}"
        "</style></head><body>"
        f"{snippet_html}</body></html>"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        html_path = tmp_dir / "fig.html"
        profile = tmp_dir / "profile"
        html_path.write_text(page, encoding="utf-8")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--force-device-scale-factor=2",
                f"--window-size={viewport}",
                f"--user-data-dir={profile}",
                f"--screenshot={out_png}",
                html_path.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    _crop_white_png(out_png)


def render_doc_images(browser: str, out_dir: Path = IMAGES_DIR) -> list[Path]:
    specs: list[tuple[str, str, str]] = [
        ("legend.png", _legend("zh"), "920,260"),
        ("legend-en.png", _legend("en"), "920,260"),
        (
            "shore-flush.png",
            grid_svg(
                SHORE_HALF_OFFSET,
                s=46,
                col_labels=("草地", "白线路", "0.5格", "鱼塘", "鱼影", "鱼塘", "鱼塘"),
                col_widths=SHORE_HALF_WIDTHS,
            ),
            "520,260",
        ),
        (
            "shore-flush-en.png",
            grid_svg(
                SHORE_HALF_OFFSET,
                s=46,
                col_labels=("Grass", "Line", "0.5", "Pond", "Fish", "Pond", "Pond"),
                col_widths=SHORE_HALF_WIDTHS,
                lang="en",
            ),
            "520,260",
        ),
        (
            "shore-gap1.png",
            grid_svg(
                SHORE_STEPPED_BACK,
                s=46,
                wrong=((0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (2, 3)),
                col_labels=("草地", "白线路", "1格", "0.5", "鱼塘", "鱼影", "鱼塘"),
                col_widths=SHORE_STEPPED_WIDTHS,
            ),
            "520,260",
        ),
        (
            "shore-gap1-en.png",
            grid_svg(
                SHORE_STEPPED_BACK,
                s=46,
                wrong=((0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (2, 3)),
                col_labels=("Grass", "Line", "1", "0.5", "Pond", "Fish", "Pond"),
                col_widths=SHORE_STEPPED_WIDTHS,
                lang="en",
            ),
            "520,260",
        ),
        (
            "example.png",
            grid_svg(
                MAIN_LOOP,
                s=34,
                marks=((11, 6, "1"), (4, 2, "2"), (1, 2, "3"), (4, 0, "4"), (5, 3, "5"), (5, 6, "6")),
            ),
            "560,560",
        ),
        (
            "example-en.png",
            grid_svg(
                MAIN_LOOP,
                s=34,
                marks=((11, 6, "1"), (4, 2, "2"), (1, 2, "3"), (4, 0, "4"), (5, 3, "5"), (5, 6, "6")),
                lang="en",
            ),
            "560,560",
        ),
        (
            "sunken-bridge.png",
            grid_svg(SUNKEN_AND_BRIDGE, s=40, marks=((1, 3, "A"), (3, 3, "B"), (5, 3, "C"))),
            "400,400",
        ),
        (
            "sunken-bridge-en.png",
            grid_svg(SUNKEN_AND_BRIDGE, s=40, marks=((1, 3, "A"), (3, 3, "B"), (5, 3, "C")), lang="en"),
            "400,400",
        ),
        ("loop.png", grid_svg(CLOSED_LOOP_SMALL, s=38), "420,340"),
        ("loop-en.png", grid_svg(CLOSED_LOOP_SMALL, s=38, lang="en"), "420,340"),
        ("turnaround.png", grid_svg(OPEN_TURNAROUND, s=36, marks=((0, 2, "折"), (3, 1, "Z"))), "420,380"),
        ("turnaround-en.png", grid_svg(OPEN_TURNAROUND, s=36, marks=((0, 2, "U"), (3, 1, "Z")), lang="en"), "420,380"),
        ("turn-z.png", grid_svg(ZBEND_SHORE, s=38, marks=((3, 1, "Z"),)), "360,360"),
        ("turn-z-en.png", grid_svg(ZBEND_SHORE, s=38, marks=((3, 1, "Z"),), lang="en"), "360,360"),
    ]
    mistake_slugs = [
        "mistake-fork",
        "mistake-line-gap",
        "mistake-road-wide",
        "mistake-too-far",
        "mistake-bridge",
        "mistake-white-furniture",
        "mistake-tree-crown",
        "mistake-pond-wide",
    ]
    for slug, (tz, _te, rows, wrong, _dz, _de) in zip(mistake_slugs, WRONG_CASES, strict=True):
        cw = (1.0, 1.0, 0.5, 1.0, 1.0) if tz == "白线离鱼塘太远" else None
        specs.append((f"{slug}.png", grid_svg(rows, s=36, wrong=wrong, col_widths=cw, lang="zh"), "360,360"))
        specs.append((f"{slug}-en.png", grid_svg(rows, s=36, wrong=wrong, col_widths=cw, lang="en"), "360,360"))

    def _job(item: tuple[str, str, str]) -> Path:
        name, snippet, viewport = item
        out_path = out_dir / name
        _screenshot_snippet(snippet, out_path, browser, viewport=viewport)
        return out_path

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(_job, specs))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="PDF path")
    parser.add_argument("--html-only", action="store_true", help="write the HTML next to the PDF and stop")
    parser.add_argument("--images", action="store_true", help="also render bilingual PNG figures for docs")
    args = parser.parse_args(argv)

    page = build_html()
    if args.html_only:
        out = args.out.with_suffix(".html")
        out.write_text(page, encoding="utf-8")
        print(out)
        return 0

    browser = find_browser()
    if browser is None:
        print("找不到 Edge / Chrome；设置 OBSYC_PDF_BROWSER 指向浏览器可执行文件。", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "pond-fishing-guide.html"
        html_path.write_text(page, encoding="utf-8")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print_pdf(html_path, args.out, browser)
    print(args.out)

    if args.images:
        files = render_doc_images(browser)
        print(f"Rendered {len(files)} PNG figures into {IMAGES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
