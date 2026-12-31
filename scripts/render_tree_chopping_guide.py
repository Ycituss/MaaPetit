"""Render the illustrated 自动砍树（白线路线）placement guide to PDF.

The page is plain HTML with inline SVG grids, printed to PDF by headless Microsoft Edge (or Chrome).

    python scripts/render_tree_chopping_guide.py
    python scripts/render_tree_chopping_guide.py --html-only   # write the HTML next to the PDF, skip printing

Grids are written as rows of one character per tile:

    .  草地            R  耕种土路 + 绿茵场白线      r  耕种土路，没印白线
    C  砍树点（原始沙土路）  T  树              B  灌木
    F  白色家具          S  起点（白线路）       E  终点（白线路）

White-line segments are drawn from each road tile's center toward its road neighbors, so corners and Z bends
come out of the layout itself.
"""
from __future__ import annotations

import argparse
import html
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "zh-cn" / "manual" / "features" / "tree-chopping-guide.pdf"

ROAD_TILES = set("RrSE")
LINED_TILES = set("RSE")

GRASS = "#cfe8b4"
GRASS_EDGE = "#b7d79a"
SOIL = "#6e4b30"
SOIL_FURROW = "#5c3d26"
SAND = "#e2c48c"
SAND_EDGE = "#c9a56a"
LINE = "#ffffff"
CROWN = "#4f9a3f"
CROWN_EDGE = "#3a7a2d"
TRUNK = "#7a5230"
BUSH = "#2f7d4a"
BUSH_EDGE = "#215c36"
WRONG = "#d63c3c"
ACCENT = "#2f6fd6"


# --- SVG grid -------------------------------------------------------------------------------------------------


def _tile(ch: str, x: float, y: float, s: float) -> list[str]:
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
    elif ch == "C":
        out.append(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="{SAND}" stroke="{SAND_EDGE}" stroke-width="1"/>')
        h = s / 2
        out.append(
            f'<path d="M{x + h} {y + 3} V{y + s - 3} M{x + 3} {y + h} H{x + s - 3}" stroke="{SAND_EDGE}" '
            f'stroke-width="1" fill="none"/>'
        )
    elif ch == "F":
        out.append(
            f'<rect x="{x + s * 0.28}" y="{y + s * 0.1}" width="{s * 0.44}" height="{s * 0.8}" rx="{s * 0.08}" '
            f'fill="#ffffff" stroke="#9aa7b4" stroke-width="1.5"/>'
        )
        for k in (0.3, 0.45, 0.6, 0.75):
            out.append(
                f'<line x1="{x + s * 0.3}" y1="{y + s * k}" x2="{x + s * 0.7}" y2="{y + s * k}" '
                f'stroke="#c3ccd6" stroke-width="1"/>'
            )
    return out


def _overlay(ch: str, x: float, y: float, s: float) -> list[str]:
    cx, cy = x + s / 2, y + s / 2
    if ch == "T":
        return [
            f'<circle cx="{cx}" cy="{cy}" r="{s * 0.47}" fill="{CROWN}" fill-opacity="0.88" stroke="{CROWN_EDGE}" stroke-width="1.5"/>',
            f'<circle cx="{cx}" cy="{cy}" r="{s * 0.13}" fill="{TRUNK}" stroke="#5a3a1f" stroke-width="1"/>',
        ]
    if ch == "B":
        r = s * 0.2
        return [
            f'<circle cx="{cx + dx * s}" cy="{cy + dy * s}" r="{r}" fill="{BUSH}" stroke="{BUSH_EDGE}" stroke-width="1"/>'
            for dx, dy in ((-0.14, 0.08), (0.14, 0.08), (0.0, -0.13))
        ]
    return []


def grid_svg(
    rows: list[str],
    s: float = 34,
    wrong: tuple[tuple[int, int], ...] = (),
    marks: tuple[tuple[int, int, str], ...] = (),
    col_labels: tuple[str, ...] = (),
    max_width: str | None = None,
) -> str:
    h, w = len(rows), max(len(r) for r in rows)
    grid = [r.ljust(w, ".") for r in rows]
    label_h = 22 if col_labels else 0
    pad = 6
    width, height = w * s + 2 * pad, h * s + 2 * pad + label_h
    parts: list[str] = []
    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            parts += _tile(ch, pad + j * s, pad + i * s, s)

    # The white line: center to each road neighbor's edge.
    lw = s * 0.16
    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            if ch not in LINED_TILES:
                continue
            cx, cy = pad + j * s + s / 2, pad + i * s + s / 2
            ends = []
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if not (0 <= ni < h and 0 <= nj < w) or grid[ni][nj] not in ROAD_TILES:
                    continue
                # An unprinted tile only cuts the line when the road goes on past it (a gap in the print);
                # beside the road (two tiles wide) it gets no stub.
                fi, fj = ni + di, nj + dj
                beyond = grid[fi][fj] if 0 <= fi < h and 0 <= fj < w else "."
                if grid[ni][nj] in LINED_TILES or beyond in ROAD_TILES:
                    ends.append((cx + dj * s / 2, cy + di * s / 2))
            if not ends:
                parts.append(f'<circle cx="{cx}" cy="{cy}" r="{lw / 2}" fill="{LINE}"/>')
            for ex, ey in ends:
                parts.append(
                    f'<line x1="{cx}" y1="{cy}" x2="{ex}" y2="{ey}" stroke="{LINE}" stroke-width="{lw}" stroke-linecap="round"/>'
                )

    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            parts += _overlay(ch, pad + j * s, pad + i * s, s)

    for i, row in enumerate(grid):
        for j, ch in enumerate(row):
            if ch in "SE":
                cx, cy = pad + j * s + s / 2, pad + i * s + s / 2
                color = ACCENT if ch == "S" else "#8a4bd6"
                parts.append(f'<circle cx="{cx}" cy="{cy}" r="{s * 0.3}" fill="{color}" stroke="#fff" stroke-width="2"/>')
                parts.append(
                    f'<text x="{cx}" y="{cy + s * 0.12}" text-anchor="middle" font-size="{s * 0.34}" '
                    f'font-weight="700" fill="#fff">{"起" if ch == "S" else "终"}</text>'
                )

    for i, j in wrong:
        x, y = pad + j * s, pad + i * s
        parts.append(
            f'<rect x="{x + 1.5}" y="{y + 1.5}" width="{s - 3}" height="{s - 3}" fill="none" stroke="{WRONG}" '
            f'stroke-width="3" stroke-dasharray="6 3"/>'
        )

    for i, j, text in marks:
        x, y = pad + j * s + s - 4, pad + i * s + 4
        parts.append(f'<circle cx="{x}" cy="{y}" r="9" fill="#f2a516" stroke="#fff" stroke-width="1.5"/>')
        parts.append(f'<text x="{x}" y="{y + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">{text}</text>')

    for j, text in enumerate(col_labels):
        if text:
            parts.append(
                f'<text x="{pad + j * s + s / 2}" y="{pad + h * s + 16}" text-anchor="middle" font-size="11" '
                f'fill="#333">{html.escape(text)}</text>'
            )

    style = f' style="max-width:{max_width}"' if max_width else ""
    return (
        f'<svg class="grid" viewBox="0 0 {width} {height}" width="{width}" height="{height}"{style} '
        f'xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, sans-serif">{"".join(parts)}</svg>'
    )


def _road_legend(s: float) -> str:
    """One road tile, the line running through it top to bottom."""
    return grid_svg(["r", "R", "r"], s=s)


# --- Layouts --------------------------------------------------------------------------------------------------

ONE_ROW = [
    "B..R..B",
    "BTCRCTB",
    "B..R..B",
]

MAIN = [
    "............",
    "......BBBBB.",
    ".......T.T..",
    ".......C.C..",
    ".....RRRRRE.",
    ".....R..C...",
    ".....R..T...",
    ".....R.BBB..",
    "..B..R......",
    "..BTCR......",
    "..B..R..B...",
    "..B..RCTB...",
    "..BTCR..B...",
    "..B..RCTB...",
    ".....S..B...",
]

CORNER = [
    "...........",
    "....RRRRRE.",
    "....R......",
    ".B..R......",
    ".BTCR......",
    ".B..R......",
    "....R......",
    "....S......",
]

ZBEND = [
    ".....E..",
    ".....R..",
    ".....R..",
    "....RR..",
    "....R...",
    "....R...",
    "....S...",
]

BUSH_CLOSE = [
    "BBB..",
    "BTB..",
    "BBB..",
]

WRONG_CASES: list[tuple[str, list[str], tuple[tuple[int, int], ...], str]] = [
    (
        "岔路",
        ["...R...", "...R...", "RRRRRRR", "...R...", "...S..."],
        ((2, 3),),
        "路上分出岔口，程序不知道往哪走。整条路只能是一条线。",
    ),
    (
        "首尾相连成一圈",
        ["RRRRR", "R...R", "R...R", "RRSRR"],
        ((0, 2),),
        "环形路没有尽头，任务停不下来。路要有头有尾。",
    ),
    (
        "白线断了 / 漏印",
        ["..E..", "..R..", "..r..", "..R..", "..S.."],
        ((2, 2),),
        "某一格忘了印「绿茵场」，走到这里会被当成尽头提前结束。",
    ),
    (
        "路铺了两格宽",
        ["..Rr.", "..Rr.", "..Rr.", "..Rr.", "..Sr."],
        ((0, 3), (1, 3), (2, 3), (3, 3), (4, 3)),
        "路只能一格宽，旁边多出来的土路会影响认路和找砍树点。",
    ),
    (
        "同侧砍树点挨在一起",
        ["..R..", "TCR..", "TCR..", "..R..", "..S.."],
        ((1, 1), (2, 1)),
        "同一侧两个砍树点之间至少空 1 格。",
    ),
    (
        "砍树点放在拐角旁",
        ["..T..", "..C..", "..RRE", "..R..", "..R..", "..S.."],
        ((1, 2),),
        "拐角那一格的旁边不要放砍树点，放到直路段上。",
    ),
    (
        "树没有紧贴砍树点",
        ["...R.", "T.CR.", "...R.", "...S."],
        ((1, 1),),
        "树干要紧挨砍树点外侧，中间不能空格；也不要把树直接种在路边。",
    ),
    (
        "路边放了白色家具",
        ["..R..", ".FR..", "..R..", "..S.."],
        ((1, 1),),
        "白色躺椅等家具晚上会被认成白线。路上和路边都不要放家具、装饰。",
    ),
]
# --- Page -----------------------------------------------------------------------------------------------------

CSS = """
@page { size: A4; margin: 14mm 15mm 16mm 15mm; }
* { box-sizing: border-box; }
body { font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; color: #1f2328;
       font-size: 10.5pt; line-height: 1.65; margin: 0; }
h1 { font-size: 22pt; margin: 0 0 4pt; letter-spacing: 0.5pt; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 2px solid #2f6fd6; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 4pt 0; }
ul, ol { margin: 4pt 0; padding-left: 18pt; }
li { margin: 2pt 0; }
.sub { color: #57606a; font-size: 10pt; }
.cover { border-left: 6px solid #2f6fd6; padding: 4pt 0 4pt 12pt; margin-bottom: 10pt; }
.key { background: #eef4ff; border: 1px solid #c9dafc; border-radius: 6px; padding: 8pt 12pt; margin: 8pt 0; }
.tip { background: #eefaf0; border: 1px solid #bfe3c6; border-radius: 6px; padding: 8pt 12pt; margin: 8pt 0; }
.warn { background: #fff4ec; border: 1px solid #f5cfb0; border-radius: 6px; padding: 8pt 12pt; margin: 8pt 0; }
.key b, .tip b, .warn b { color: #0b3d91; }
.warn b { color: #9a3b00; }
.tip b { color: #1d6b2e; }
figure { margin: 8pt 0; text-align: center; break-inside: avoid; }
figcaption { font-size: 9.5pt; color: #57606a; margin-top: 3pt; }
.row { display: flex; gap: 14pt; align-items: flex-start; break-inside: avoid; }
.row > .col { flex: 1; min-width: 0; }
.row.figs { justify-content: center; gap: 36pt; }
.row.figs figure { margin: 4pt 0; }
.legend { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6pt 10pt; margin: 6pt 0; break-inside: avoid; }
.legend .item { display: flex; align-items: center; gap: 6pt; font-size: 9.5pt; line-height: 1.35; }
.legend svg { flex: none; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 9.8pt; break-inside: avoid; }
th, td { border: 1px solid #d0d7de; padding: 4pt 6pt; text-align: left; vertical-align: top; }
th { background: #f3f5f8; }
.wrong-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10pt; }
.wrong { border: 1px solid #f0c4c4; border-radius: 6px; padding: 6pt; break-inside: avoid; text-align: center; }
.wrong h4 { margin: 0 0 4pt; font-size: 10pt; color: #b42318; }
.wrong h4::before { content: "✗ "; }
.wrong p { font-size: 8.8pt; line-height: 1.45; text-align: left; margin: 4pt 0 0; color: #3d444d; }
.check li { list-style: none; margin-left: -14pt; }
.check li::before { content: "☐ "; color: #2f6fd6; font-weight: 700; }
.steps > li { margin-bottom: 6pt; }
kbd { border: 1px solid #b6bec8; border-bottom-width: 2px; border-radius: 3px; padding: 0 4pt; font-size: 9pt;
      background: #f6f8fa; font-family: Consolas, monospace; }
.mark { display: inline-block; width: 15px; height: 15px; border-radius: 50%; background: #f2a516; color: #fff;
        font-size: 9.5px; font-weight: 700; text-align: center; line-height: 15px; vertical-align: 1px; }
.footer { margin-top: 18pt; font-size: 8.5pt; color: #8c959f; text-align: center; }
"""


def _legend() -> str:
    items = [
        (_road_legend(20), "<b>白线路</b><br>耕种土路 + 印花「绿茵场」"),
        (grid_svg(["C"], s=26), "<b>砍树点</b><br>原始沙土路"),
        (grid_svg(["T"], s=26), "<b>树</b><br>圆点是树干"),
        (grid_svg(["B"], s=26), "<b>灌木</b><br>放在树背后三格（可用水渠代替）"),
        (grid_svg(["S"], s=26), "<b>起点</b><br>人站在这格白线上"),
        (grid_svg(["E"], s=26), "<b>终点</b><br>白线的尽头"),
        (grid_svg(["."], s=26), "<b>草地 / 空地</b>"),
        (grid_svg(["."], s=26, wrong=((0, 0),)), "<b>红色虚线</b><br>错误的位置"),
    ]
    return '<div class="legend">' + "".join(
        f'<div class="item">{svg}<span>{text}</span></div>' for svg, text in items
    ) + "</div>"


def _wrong_cases() -> str:
    cells = []
    for title, rows, wrong, text in WRONG_CASES:
        cells.append(
            f'<div class="wrong"><h4>{html.escape(title)}</h4>{grid_svg(rows, s=22, wrong=wrong)}'
            f"<p>{html.escape(text)}</p></div>"
        )
    return '<div class="wrong-grid">' + "".join(cells) + "</div>"


def build_html() -> str:
    one_row = grid_svg(
        ONE_ROW,
        s=46,
        col_labels=("灌木", "树", "砍树点", "白线路", "砍树点", "树", "灌木"),
    )
    main = grid_svg(
        MAIN,
        s=34,
        marks=((14, 5, "1"), (12, 4, "2"), (12, 3, "3"), (12, 2, "4"), (4, 5, "5"), (4, 10, "6"), (12, 6, "7")),
    )
    corner = grid_svg(CORNER, s=28)
    zbend = grid_svg(ZBEND, s=28, marks=((3, 4, "Z"),))
    bush_v = grid_svg(["B..R", "BTCR", "B..R"], s=40, col_labels=("灌木", "树", "砍树点", "白线路"))
    bush_h = grid_svg(["BBB", ".T.", ".C.", "RRR"], s=40)

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Obsyc 自动砍树 · 白线路线摆放说明</title>
<style>{CSS}</style></head><body>

<div class="cover">
  <h1>自动砍树 · 白线路线摆放说明</h1>
  <div class="sub">Obsyc ·「自动砍树」任务 · 路线方案「耕种土路 + 绿茵场白线（推荐）」</div>
</div>

<p>自动砍树会沿着一条<b>印着白线的土路</b>一直往前走，把路两边的树逐棵砍倒并捡起木材，走到白线尽头自动结束。
白天、夜里都按白线认路，不需要调任何颜色；改过游戏日照（气象钟）的，在参数里填上自己的日出日落时间就行（第 9 节）。你要做的主要是一件事：<b>按下面的规则在家园里把路和树摆好</b>。</p>

<div class="key">
<b>一句话记住：</b>每一行从左到右是 <b>灌木 → 树 → 砍树点 → 白线路 → 砍树点 → 树 → 灌木</b>（只摆一边也可以）。
白线路一格宽、连续不断；砍树点紧贴路；树紧贴砍树点；树背后三格放灌木（也可以挖水渠代替）。
</div>

<h2>1. 图例</h2>
{_legend()}

<h2>2. 一行的结构</h2>
<figure>{one_row}<figcaption>路两侧各砍一棵树的一行（俯视）。树干离白线路正好隔 1 格（中间就是砍树点）。</figcaption></figure>
<ul>
  <li>角色沿白线走到与砍树点同一行时，会横着走上砍树点（树干挡着，不会走过头），按住攻击键连续挥斧，长按 <kbd>F</kbd> 捡木材，再退回白线上继续走。</li>
  <li>路的两侧在同一行可以各放一个砍树点；只放一侧也没问题。</li>
</ul>

<h2>3. 需要准备的东西</h2>
<table>
  <tr><th style="width:18%">用途</th><th style="width:34%">游戏里放什么</th><th>说明</th></tr>
  <tr><td><b>白线路</b></td><td>建造 → 路面「<b>耕种土路</b>」<br>建造 → 印花「<b>绿茵场</b>」</td>
      <td>先铺耕种土路，再在<b>每一格</b>路上印绿茵场，让白线沿着路中间连成一整条线。<b>白线是必须的</b>，程序靠它认路。</td></tr>
  <tr><td><b>砍树点</b></td><td>建造 → 路面「<b>原始沙土路</b>」</td>
      <td>每棵要砍的树对应一格，放在路和树干之间。</td></tr>
  <tr><td><b>树</b></td><td>要砍的树</td><td>种在砍树点外侧，紧挨着砍树点。</td></tr>
  <tr><td><b>灌木</b></td><td>灌木，或挖水渠</td><td>每棵树背后放三格，挡住木材不往后滚（推荐，见第 5 节）。不想放灌木的，这三格挖成水渠也可以。</td></tr>
  <tr><td><b>角色身上</b></td><td>斧头、便携食物</td><td>斧头会通过 <kbd>Tab</kbd> 工具轮盘自动换上；快捷栏放好食物，没力气时自动吃。</td></tr>
</table>

<h2>4. 完整示例</h2>
<div class="row">
  <div class="col" style="flex:0 0 auto">{main}</div>
  <div class="col">
    <p><span class="mark">1</span> <b>起点</b>：人站在白线路的第一格上，镜头转到白线朝屏幕上方，再开始任务。</p>
    <p><span class="mark">2</span> <b>砍树点</b>（原始沙土路）：左右紧贴白线路。</p>
    <p><span class="mark">3</span> <b>树</b>：紧贴砍树点外侧，树干离白线路正好隔 1 格。</p>
    <p><span class="mark">4</span> <b>灌木</b>：在树背后（远离路的一侧）紧挨着的三格：左后、正后、右后。</p>
    <p><span class="mark">5</span> <b>直角弯</b>：路可以 90° 转弯，白线跟着拐。转弯时镜头会自动转 90°，新的一段继续朝屏幕上方走。</p>
    <p><span class="mark">6</span> <b>终点</b>：白线的尽头。走到这里任务自动结束。</p>
    <p><span class="mark">7</span> 同一侧的两个砍树点之间<b>至少空 1 格</b>；两侧可以错开放，也可以放在同一行。</p>
    <p>转弯后的那段路同样可以两侧种树。注意拐角那一格的旁边不要放砍树点。</p>
  </div>
</div>

<h2>5. 树后面放灌木</h2>
<div class="row figs">
  <figure>{bush_v}<figcaption>路在树的右边：灌木放在树左边一列的三格</figcaption></figure>
  <figure>{bush_h}<figcaption>路在树的下边：灌木放在树上面一行的三格</figcaption></figure>
</div>
<div class="tip"><b>为什么要放：</b>树倒下后木材会散落在树的周围。如果树背后是空地，木材容易滚到树后面，
角色站在砍树点上捡不到。在<b>左后、正后、右后</b>这三格都放上灌木（或挖成水渠），木材就会留在路这一侧，捡起来更稳。</div>
<ul>
  <li>“后”指的是<b>远离白线路</b>的方向，三格都要紧挨着树：正后一格，加上它左右两格。</li>
  <li>灌木可以用<b>水渠</b>代替：把这三格挖成水渠，同样能挡住木材。</li>
  <li>同一侧相邻两棵树的灌木可以共用中间那一格。</li>
  <li>灌木只放在树背后，不要放到砍树点或白线路上。</li>
</ul>

<h2>6. 转弯</h2>
<div class="row figs">
  <figure>{corner}<figcaption>直角弯：白线在拐角那一格跟着拐</figcaption></figure>
  <figure>{zbend}<figcaption>Z 字弯：白线往旁边挪一格再接着往前</figcaption></figure>
</div>
<ul>
  <li><b>直角弯</b>：拐角那一格的白线也要拐过去，跟前后两段连起来。角色走到拐角会先对齐，再把镜头转 90°，新的一段继续朝屏幕上方走。</li>
  <li><b>Z 字弯</b>：路往旁边错开一格后继续朝同一个方向走，也能识别，角色会直接横跨到下一段。</li>
  <li>拐角和 Z 字弯附近<b>不要放砍树点</b>，把砍树点放到直路上。</li>
  <li>只能是一条路：不要有岔口，也不要首尾连成一圈。</li>
</ul>

<h2>7. 常见错误</h2>
{_wrong_cases()}
<div class="warn"><b>还要注意：</b>路上和路边不要放家具和装饰，尤其是白色的东西（躺椅、白色栅栏等），也尽量别让路紧挨着紫色的沙滩沙地。
起点前面一段路不要被树冠完全挡住。</div>

<h2>8. 开始运行</h2>
<ol class="steps">
  <li>在 Obsyc 左栏底部点「<b>添加任务</b> → 自动钓鱼、做菜与砍树」，加入并勾选「<b>自动砍树</b>」。
      「路线方案」保持默认的「耕种土路 + 绿茵场白线（推荐）」。</li>
  <li>确认背包里有斧头，快捷栏放好便携食物。</li>
  <li>进游戏，人站到<b>起点那一格的白线上</b>，把镜头大致转到<b>白线朝屏幕上方</b>，前面一段不要被树冠挡住。</li>
  <li>点「<b>开始任务</b>」（或按 <kbd>F10</kbd>）。之后不要动鼠标和键盘。</li>
</ol>
<p>运行时会自动切到俯视视角并沿白线前进，路过砍树点就上去砍树、捡木材，砍过的点不会重复砍。白线转弯时镜头跟着转。</p>
<p><b>任务会在这些情况停止：</b>走到白线尽头；游戏提示「联机生机值已耗尽」；没力气且没有食物可吃；手动点「停止任务」（或按 <kbd>F11</kbd>）。</p>

<h2>9. 参数</h2>
<table>
  <tr><th style="width:26%">选项</th><th style="width:22%">默认</th><th>说明</th></tr>
  <tr><td>路线方案</td><td>耕种土路 + 绿茵场白线（推荐）</td><td>本说明讲的就是这个方案。另一项「彩色地砖（旧方案）」之后会移除。</td></tr>
  <tr><td>游戏日照设置（日出 / 日落）</td><td>07:00 / 16:00</td><td>填游戏里「气象钟 → 日照」设的日出、日落时间，按服务器时间填。没改过就保持默认，见下方说明。</td></tr>
  <tr><td>挥斧长按总时长（秒）</td><td>3.5</td><td>每棵树按住攻击键的秒数，约 0.95 秒砍一下，3.5 秒砍 4 下。树还没倒就去捡时调大；树倒了还在空挥时调小。可填 1–15。</td></tr>
  <tr><td>饥饿值为 0 时自动吃食物</td><td>开启</td><td>没力气时自动按 <kbd>Z</kbd> 吃快捷栏食物，吃完补上剩下的挥斧时间；没有食物时安全停止。</td></tr>
</table>

<h3>日照设置怎么填</h3>
<p>白线和沙土砖的颜色随游戏里的光线变：午后偏橙，日落后变粉、变灰，入夜后发蓝。程序按<b>服务器时间（北京时间 UTC+8）</b>判断现在是白天、黄昏还是夜间，跟电脑的时区无关。</p>
<ul>
  <li>识别用的颜色范围，是在游戏默认日照设置下测出来的：<b>日出 07:00、日落 16:00</b>（白昼 9 小时、夜晚 15 小时）。按这个设置，太阳 17:00 左右完全落下，16:30 到 19:00 按黄昏认，之后按夜间认。</li>
  <li>日出日落时间每个玩家可以自己改（气象钟 → 日照）。改过的请把这两项填成自己的设置，例如日出 06:00、日落 18:00。程序会把白天按比例对到默认的 07:00–16:00 上，日落后的时间跟着日落一起平移。</li>
  <li>游戏里改的设置要到<b>次日 06:00 后</b>才生效。刚改完的当天，请先填原来的那组。</li>
  <li>游戏里白昼和夜晚都至少 6 小时。填错时（日落早于日出、白昼或夜晚不足 6 小时、时间写错），日志会提示，并按默认的 07:00 / 16:00 识别。</li>
</ul>

<h2>10. 遇到问题</h2>
<table>
  <tr><th style="width:30%">现象</th><th>怎么办</th></tr>
  <tr><td>提示「未在角色脚下找到白线」</td><td>人站到起点的白线上，把镜头转到白线朝屏幕上方后再开始。镜头偏得太多时认不出白线。</td></tr>
  <tr><td>走到一半就结束了</td><td>检查那里的白线是不是断了或漏印，路是不是被家具、装饰挡住。</td></tr>
  <tr><td>某棵树没砍</td><td>检查这个砍树点是否紧贴白线路、是否离拐角太近、和同侧上一个砍树点之间有没有空格。</td></tr>
  <tr><td>木材捡不全</td><td>在树背后三格放灌木或挖水渠（第 5 节）。</td></tr>
  <tr><td>傍晚或入夜时漏砍</td><td>确认「游戏日照设置」和游戏里气象钟的设置一致（第 9 节）。</td></tr>
  <tr><td>树没倒就走了 / 树倒了还在空挥</td><td>调大 / 调小「挥斧长按总时长」。</td></tr>
  <tr><td>漏砍、拐错弯等其他情况</td><td>「设置 → 调试」打开「开发模式」再跑一遍（会保存每一步看到的画面），然后用「设置 → 调试 → 导出日志」打包反馈。</td></tr>
</table>

<h2>11. 摆完自查</h2>
<ul class="check">
  <li>路面全是耕种土路，一格宽，从头到尾连续，没有岔口，不成环。</li>
  <li>每一格路都印了绿茵场，白线连成一整条，拐角处也拐过去了。</li>
  <li>每个砍树点（原始沙土路）都紧贴白线路，同侧两个之间至少空 1 格，不在拐角旁边。</li>
  <li>每棵树都紧贴砍树点外侧，树干离白线路正好隔 1 格。</li>
  <li>每棵树背后左后、正后、右后三格都放了灌木（或挖了水渠）。</li>
  <li>路上和路边没有家具、装饰和白色物件。</li>
  <li>带了斧头，快捷栏有食物。</li>
</ul>

<div class="footer">Obsyc · 自动砍树白线路线摆放说明 · 由 scripts/render_tree_chopping_guide.py 生成</div>
</body></html>
"""


# --- Printing -------------------------------------------------------------------------------------------------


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="PDF path")
    parser.add_argument("--html-only", action="store_true", help="write the HTML next to the PDF and stop")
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
        html_path = Path(tmp) / "tree-chopping-guide.html"
        html_path.write_text(page, encoding="utf-8")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print_pdf(html_path, args.out, browser)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
