"""Render a concise, mobile-friendly PNG release announcement card from CHANGELOG.md."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ICON = ROOT / "resource" / "icon.png"

SECTION_RE = re.compile(
    r"^## \[([^\]]+)\](?:[ \t]*-[ \t]*([^\n]*))?[ \t]*\n(.*?)(?=^## \[|\Z)",
    re.MULTILINE | re.DOTALL,
)
CATEGORY_RE = re.compile(r"^###\s+(.+?)\s*$")
BULLET_RE = re.compile(r"^\s*[-*+]\s+(.+?)\s*$")
MODULE_RE = re.compile(r"^[（(]([^）)]{1,24})[）)]\s*(.*)$")
HANDLE_RE = re.compile(r"(?:^|\s)(@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))(?=\s|$)")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")

NO_LINE_START = set("，。、；：！？）》】」』”’.,;:!?)]}%")

CATEGORY_SPECS = (
    ("feature", "新功能", ("新功能", "新增", "feat", "feature", "✨"), (15, 148, 118), (232, 248, 243)),
    ("improve", "优化", ("优化", "改进", "提升", "perf", "improve", "🚀"), (37, 123, 227), (234, 243, 255)),
    ("fix", "Bug 修复", ("修复", "bug", "fix", "🐛"), (217, 102, 62), (255, 240, 234)),
    ("refactor", "重构", ("重构", "refactor", "♻️", "♻"), (14, 116, 144), (230, 247, 250)),
    ("docs", "文档", ("文档", "doc", "📚"), (99, 102, 241), (238, 240, 255)),
    ("other", "其他变更", (), (71, 85, 105), (241, 245, 249)),
)


@dataclass
class ReleaseItem:
    module: str
    text: str
    full_text: str


@dataclass
class ReleaseCategory:
    key: str
    label: str
    accent: tuple[int, int, int]
    tint: tuple[int, int, int]
    items: list[ReleaseItem] = field(default_factory=list)


@dataclass
class ReleaseCardData:
    app_name: str
    subtitle: str
    site_url: str
    version: str
    date: str
    categories: list[ReleaseCategory]
    contributors: list[str]
    total_items: int
    omitted_items: int = 0


def _classify_category(heading: str) -> tuple[str, str, tuple[int, int, int], tuple[int, int, int]]:
    lower = heading.strip().lower()
    for key, label, keywords, accent, tint in CATEGORY_SPECS:
        if any(kw in lower for kw in keywords):
            return key, label, accent, tint
    last = CATEGORY_SPECS[-1]
    return last[0], last[1], last[3], last[4]


def _clean_markdown_inline(text: str) -> str:
    text = MD_LINK_RE.sub(r"\1", text)
    text = INLINE_CODE_RE.sub(r"\1", text)
    text = BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", text)
    return re.sub(r"\s+", " ", text).strip()


def condense_bullet(text: str, max_chars: int = 92) -> str:
    """Keep concise bullets verbatim and trim overly long ones at natural Chinese sentence boundaries."""
    cleaned = _clean_markdown_inline(text)
    if len(cleaned) <= max_chars:
        return cleaned

    # 1. Prefer the primary summary sentence before a semicolon if it is informative.
    semi = cleaned.find("；")
    if 24 <= semi <= max_chars:
        head = cleaned[:semi].rstrip("，、：:；; ")
        return head if head.endswith(("。", "！", "？")) else f"{head}。"

    # 2. If a colon introduces a detailed breakdown, keep lead + first clause (or lead if already complete).
    colon = cleaned.find("：")
    if 18 <= colon <= max_chars - 10:
        after = cleaned[colon + 1 :]
        best_end = None
        for sep in ("。", "；", "，"):
            idx = after.find(sep)
            if idx != -1 and colon + 1 + idx <= max_chars:
                best_end = colon + 1 + idx
                break
        if best_end is not None and best_end >= 32:
            head = cleaned[:best_end].rstrip("，、：:；; ")
            return head if head.endswith(("。", "！", "？")) else f"{head}。"
        if colon >= 26:
            head = cleaned[:colon].rstrip("，、：:；; ")
            return head if head.endswith(("。", "！", "？")) else f"{head}。"

    # 3. Otherwise cut at the rightmost natural punctuation before max_chars.
    window = cleaned[: max_chars + 1]
    for sep in ("。", "；", "！", "？"):
        idx = window.rfind(sep)
        if idx >= 28:
            return cleaned[: idx + 1]
    for sep in ("，", "：", "、"):
        idx = window.rfind(sep)
        if idx >= 36:
            return cleaned[:idx].rstrip("，、：:；; ") + "…"

    return cleaned[: max_chars - 1].rstrip("，、：:；; ") + "…"


def parse_changelog_section(
    changelog_text: str,
    version: str | None = None,
    *,
    app_name: str = "Obsyc",
    subtitle: str = "星布谷地自动化助手 · 更新公告",
    site_url: str = "obsyc.com",
    max_items: int = 14,
    max_chars_per_item: int = 92,
) -> ReleaseCardData:
    """Parse a single version section from CHANGELOG.md into structured card data."""
    target_version = version.lstrip("vV").strip() if version else None
    matched_version = ""
    matched_date = ""
    section_body = ""

    for m in SECTION_RE.finditer(changelog_text):
        sec_ver = m.group(1).strip()
        sec_date = (m.group(2) or "").strip()
        sec_body = m.group(3).strip()
        if not sec_body:
            continue
        if target_version is None:
            if sec_ver.lower() in ("待发布", "unreleased"):
                continue
            matched_version, matched_date, section_body = sec_ver, sec_date, sec_body
            break
        if sec_ver.lower() == target_version.lower():
            matched_version, matched_date, section_body = sec_ver, sec_date, sec_body
            break

    if not section_body:
        raise ValueError(f"CHANGELOG section not found for version: {version or 'latest'}")

    categories: list[ReleaseCategory] = []
    by_key: dict[str, ReleaseCategory] = {}
    contributors: list[str] = []
    seen_handles: set[str] = set()
    current_cat: ReleaseCategory | None = None

    for raw_line in section_body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cat_m = CATEGORY_RE.match(line)
        if cat_m:
            key, label, accent, tint = _classify_category(cat_m.group(1))
            if key not in by_key:
                cat = ReleaseCategory(key=key, label=label, accent=accent, tint=tint)
                by_key[key] = cat
                categories.append(cat)
            current_cat = by_key[key]
            continue

        bul_m = BULLET_RE.match(line)
        if not bul_m:
            continue
        if current_cat is None:
            key, label, accent, tint = _classify_category("其他变更")
            current_cat = ReleaseCategory(key=key, label=label, accent=accent, tint=tint)
            by_key[key] = current_cat
            categories.append(current_cat)

        content = bul_m.group(1).strip()
        for hm in HANDLE_RE.finditer(content):
            handle = hm.group(1)
            if handle.lower() not in seen_handles:
                seen_handles.add(handle.lower())
                contributors.append(handle)
        content = HANDLE_RE.sub("", content).strip()

        mod_m = MODULE_RE.match(content)
        if mod_m:
            module = mod_m.group(1).strip()
            body_text = mod_m.group(2).strip()
        else:
            module = ""
            body_text = content

        full_clean = _clean_markdown_inline(body_text)
        short_clean = condense_bullet(full_clean, max_chars=max_chars_per_item)
        if short_clean:
            current_cat.items.append(ReleaseItem(module=module, text=short_clean, full_text=full_clean))

    categories = [c for c in categories if c.items]
    total_items = sum(len(c.items) for c in categories)
    omitted = 0

    if total_items > max_items:
        # Preserve representation across categories while capping total rows cleanly.
        kept = 0
        for cat in categories:
            remaining_cats = sum(1 for c in categories if c is not cat and c.items)
            budget = max(1, max_items - kept - (1 if remaining_cats and kept == 0 else 0))
            if len(cat.items) > budget:
                omitted += len(cat.items) - budget
                cat.items = cat.items[:budget]
            kept += len(cat.items)
            if kept >= max_items:
                break
        # Drop any overflow items in trailing categories beyond max_items.
        running = 0
        trimmed: list[ReleaseCategory] = []
        for cat in categories:
            if running >= max_items:
                omitted += len(cat.items)
                continue
            allow = max_items - running
            if len(cat.items) > allow:
                omitted += len(cat.items) - allow
                cat.items = cat.items[:allow]
            running += len(cat.items)
            if cat.items:
                trimmed.append(cat)
        categories = trimmed

    return ReleaseCardData(
        app_name=app_name,
        subtitle=subtitle,
        site_url=site_url,
        version=matched_version,
        date=matched_date,
        categories=categories,
        contributors=contributors,
        total_items=total_items,
        omitted_items=omitted,
    )


def _find_cjk_font(bold: bool = False) -> str | None:
    candidates = (
        [
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
        if bold
        else [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            return path
    # Fallback search across standard Linux font dirs
    for base in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")):
        if not base.is_dir():
            continue
        patterns = ("*NotoSansCJK*Bold*.ttc", "*NotoSansSC*Bold*.otf", "*NotoSansCJK*.ttc") if bold else (
            "*NotoSansCJK*Regular*.ttc", "*NotoSansSC*Regular*.otf", "*NotoSansCJK*.ttc", "*wqy*.ttc",
        )
        for pat in patterns:
            found = next(base.rglob(pat), None)
            if found is not None:
                return str(found)
    return None


def _wrap_text(draw, text: str, font, max_width: int, first_line_indent: int = 0) -> list[str]:
    lines: list[str] = []
    cur = ""
    limit = max(80, max_width - first_line_indent)
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Keep ASCII words/numbers together so English words and versions don't break mid-token.
        if ch.isascii() and (ch.isalnum() or ch in "._-/:"):
            j = i + 1
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] in "._-/:"):
                j += 1
            token = text[i:j]
            i = j
        else:
            token = ch
            i += 1

        candidate = cur + token
        if cur and draw.textlength(candidate, font=font) > limit:
            if token in NO_LINE_START and len(token) == 1:
                lines.append(candidate)
                cur = ""
            else:
                lines.append(cur.rstrip())
                cur = token.lstrip()
            limit = max_width
        else:
            cur = candidate
    if cur:
        lines.append(cur.rstrip())
    return lines or [""]


def _draw_vertical_gradient(img, top_rgb: tuple[int, int, int], mid_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]):
    from PIL import ImageDraw

    w, h = img.size
    draw = ImageDraw.Draw(img)
    half = max(1, h // 2)
    for y in range(h):
        if y <= half:
            t = y / half
            c = tuple(int(top_rgb[k] + (mid_rgb[k] - top_rgb[k]) * t) for k in range(3))
        else:
            t = (y - half) / max(1, h - half)
            c = tuple(int(mid_rgb[k] + (bot_rgb[k] - mid_rgb[k]) * t) for k in range(3))
        draw.line([(0, y), (w, y)], fill=(*c, 255))


def _draw_category_icon(draw, kind: str, cx: int, cy: int, color: tuple[int, int, int]):
    if kind == "feature":
        # Four-point sparkle star
        pts = [
            (cx, cy - 9), (cx + 2.5, cy - 2.5),
            (cx + 9, cy), (cx + 2.5, cy + 2.5),
            (cx, cy + 9), (cx - 2.5, cy + 2.5),
            (cx - 9, cy), (cx - 2.5, cy - 2.5),
        ]
        draw.polygon(pts, fill=color)
    elif kind == "improve":
        # Upward chevron / boost arrow
        draw.line([(cx, cy + 7), (cx, cy - 6)], fill=color, width=3)
        draw.line([(cx - 6, cy - 1), (cx, cy - 7), (cx + 6, cy - 1)], fill=color, width=3, joint="curve")
    elif kind == "fix":
        # Crisp shield / checkmark
        draw.line([(cx - 7, cy + 1), (cx - 2, cy + 6), (cx + 7, cy - 5)], fill=color, width=3, joint="curve")
    elif kind == "refactor":
        # Twin curved cycle arcs
        bbox = [cx - 7, cy - 7, cx + 7, cy + 7]
        draw.arc(bbox, start=205, end=345, fill=color, width=2)
        draw.polygon([(cx + 7, cy - 2), (cx + 3, cy - 5), (cx + 7, cy - 6)], fill=color)
        draw.arc(bbox, start=25, end=165, fill=color, width=2)
        draw.polygon([(cx - 7, cy + 2), (cx - 3, cy + 5), (cx - 7, cy + 6)], fill=color)
    else:
        # Rounded dot / document bar
        draw.rounded_rectangle([cx - 6, cy - 7, cx + 6, cy + 7], radius=2, outline=color, width=2)
        draw.line([(cx - 3, cy - 2), (cx + 3, cy - 2)], fill=color, width=2)
        draw.line([(cx - 3, cy + 2), (cx + 2, cy + 2)], fill=color, width=2)


def render_release_card(
    data: ReleaseCardData,
    output_path: Path,
    *,
    icon_path: Path | None = DEFAULT_ICON,
) -> Path:
    """Render ReleaseCardData to a crisp high-DPI PNG image."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    reg_path = _find_cjk_font(bold=False)
    if not reg_path:
        raise RuntimeError("No CJK font found on system (install fonts-noto-cjk on Linux or Microsoft YaHei on Windows)")
    bold_path = _find_cjk_font(bold=True) or reg_path

    f_title = ImageFont.truetype(bold_path, 38)
    f_sub = ImageFont.truetype(reg_path, 20)
    f_ver = ImageFont.truetype(bold_path, 26)
    f_date = ImageFont.truetype(reg_path, 18)
    f_stat = ImageFont.truetype(bold_path, 18)
    f_cat = ImageFont.truetype(bold_path, 23)
    f_mod = ImageFont.truetype(bold_path, 19)
    f_body = ImageFont.truetype(reg_path, 22)
    f_foot_b = ImageFont.truetype(bold_path, 20)
    f_foot = ImageFont.truetype(reg_path, 18)

    width = 1040
    outer_pad = 36
    card_x0 = outer_pad
    card_x1 = width - outer_pad
    card_w = card_x1 - card_x0
    inner_pad = 42
    content_x0 = card_x0 + inner_pad
    content_x1 = card_x1 - inner_pad
    content_w = content_x1 - content_x0

    # Measure pass on a tiny scratch canvas to compute exact dynamic height.
    scratch = Image.new("RGBA", (10, 10))
    mdraw = ImageDraw.Draw(scratch)

    header_h = 178
    line_h = 33
    item_gap = 14
    cat_gap = 26
    cat_header_h = 44

    # Pre-layout every category & item.
    laid_out: list[tuple[ReleaseCategory, list[tuple[str, int, list[str], int]]]] = []
    body_h = 26
    for cat in data.categories:
        body_h += cat_header_h + 12
        cat_rows = []
        for item in cat.items:
            mod_pill_w = 0
            if item.module:
                mod_pill_w = int(mdraw.textlength(item.module, font=f_mod)) + 24 + 10
            text_indent = mod_pill_w
            bullet_w = 24
            lines = _wrap_text(mdraw, item.text, f_body, content_w - bullet_w - 28, first_line_indent=text_indent)
            row_h = max(44, len(lines) * line_h + 22)
            cat_rows.append((item.module, mod_pill_w, lines, row_h))
            body_h += row_h + item_gap
        body_h += cat_gap - item_gap
        laid_out.append((cat, cat_rows))

    omitted_h = 42 if data.omitted_items > 0 else 0
    footer_h = 98 if data.contributors else 78
    card_h = header_h + body_h + omitted_h + footer_h
    height = outer_pad * 2 + card_h

    # Base gradient canvas
    canvas = Image.new("RGBA", (width, height), (235, 245, 255, 255))
    _draw_vertical_gradient(canvas, (226, 242, 255), (242, 245, 255), (255, 244, 241))

    # Subtle decorative pastel glow orbs
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse([-120, -120, 360, 360], fill=(120, 198, 255, 70))
    gdraw.ellipse([width - 340, -90, width + 140, 390], fill=(170, 178, 255, 65))
    gdraw.ellipse([width - 380, height - 340, width + 120, height + 140], fill=(252, 180, 176, 65))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=48))
    canvas = Image.alpha_composite(canvas, glow)

    # Soft card drop shadow
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [card_x0, outer_pad + 10, card_x1, outer_pad + card_h + 10],
        radius=28,
        fill=(37, 65, 110, 30),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))
    canvas = Image.alpha_composite(canvas, shadow)

    # Card base
    draw = ImageDraw.Draw(canvas)
    card_y0 = outer_pad
    card_y1 = outer_pad + card_h
    draw.rounded_rectangle([card_x0, card_y0, card_x1, card_y1], radius=28, fill=(255, 255, 255, 255))

    # Hero header soft wash (clipped to top rounded corners via mask)
    hero_layer = Image.new("RGBA", (card_w, header_h), (236, 246, 255, 255))
    _draw_vertical_gradient(hero_layer, (230, 244, 255), (240, 245, 255), (249, 251, 255))
    hero_mask = Image.new("L", (card_w, header_h), 0)
    hmdraw = ImageDraw.Draw(hero_mask)
    hmdraw.rounded_rectangle([0, 0, card_w, header_h + 28], radius=28, fill=255)
    canvas.paste(hero_layer, (card_x0, card_y0), hero_mask)

    # Crisp subtle header bottom divider + outer card border
    draw = ImageDraw.Draw(canvas)
    draw.line([(card_x0, card_y0 + header_h), (card_x1, card_y0 + header_h)], fill=(224, 235, 248, 255), width=2)
    draw.rounded_rectangle([card_x0, card_y0, card_x1, card_y1], radius=28, outline=(214, 228, 245, 255), width=2)

    # App icon
    icon_size = 86
    icon_x = content_x0
    icon_y = card_y0 + 30
    if icon_path and icon_path.is_file():
        icon_img = Image.open(icon_path).convert("RGBA").resize((icon_size, icon_size), Image.Resampling.LANCZOS)
        imask = Image.new("L", (icon_size, icon_size), 0)
        ImageDraw.Draw(imask).rounded_rectangle([0, 0, icon_size, icon_size], radius=20, fill=255)
        draw.rounded_rectangle(
            [icon_x - 3, icon_y - 3, icon_x + icon_size + 3, icon_y + icon_size + 3],
            radius=22,
            fill=(255, 255, 255, 255),
            outline=(206, 226, 248, 255),
            width=2,
        )
        canvas.paste(icon_img, (icon_x, icon_y), imask)
        title_x = icon_x + icon_size + 22
    else:
        title_x = content_x0

    draw = ImageDraw.Draw(canvas)
    draw.text((title_x, card_y0 + 30), data.app_name, font=f_title, fill=(30, 41, 59, 255))
    draw.text((title_x, card_y0 + 82), data.subtitle, font=f_sub, fill=(91, 107, 130, 255))

    # Version pill + date (top right)
    ver_label = data.version if data.version.startswith(("v", "V", "待")) else f"v{data.version}"
    ver_w = int(draw.textlength(ver_label, font=f_ver)) + 40
    ver_h = 46
    ver_x1 = content_x1
    ver_x0 = ver_x1 - ver_w
    ver_y0 = card_y0 + 30
    draw.rounded_rectangle([ver_x0, ver_y0, ver_x1, ver_y0 + ver_h], radius=23, fill=(47, 140, 230, 255))
    draw.text(((ver_x0 + ver_x1) / 2, ver_y0 + ver_h / 2), ver_label, font=f_ver, fill=(255, 255, 255, 255), anchor="mm")
    if data.date:
        date_w = int(draw.textlength(data.date, font=f_date))
        draw.text((ver_x1 - date_w - 4, ver_y0 + ver_h + 10), data.date, font=f_date, fill=(100, 116, 139, 255))

    # Compact category count chips at bottom of hero header
    chip_x = content_x0
    chip_y = card_y0 + 130
    chip_h = 32
    for cat in data.categories:
        chip_text = f"{cat.label} {len(cat.items)}"
        cw = int(draw.textlength(chip_text, font=f_stat)) + 28
        draw.rounded_rectangle([chip_x, chip_y, chip_x + cw, chip_y + chip_h], radius=16, fill=(*cat.tint, 255))
        draw.text((chip_x + cw / 2, chip_y + chip_h / 2), chip_text, font=f_stat, fill=(*cat.accent, 255), anchor="mm")
        chip_x += cw + 12

    # Body sections
    y = card_y0 + header_h + 26
    for cat, rows in laid_out:
        # Category header bar
        badge_w = int(draw.textlength(cat.label, font=f_cat)) + 56
        draw.rounded_rectangle([content_x0, y, content_x0 + badge_w, y + cat_header_h], radius=14, fill=(*cat.tint, 255))
        _draw_category_icon(draw, cat.key, content_x0 + 22, y + cat_header_h // 2, cat.accent)
        draw.text((content_x0 + 40, y + cat_header_h / 2), cat.label, font=f_cat, fill=(*cat.accent, 255), anchor="lm")
        # Subtle rule extending to right edge
        draw.line(
            [(content_x0 + badge_w + 16, y + cat_header_h // 2), (content_x1, y + cat_header_h // 2)],
            fill=(232, 239, 248, 255),
            width=2,
        )
        y += cat_header_h + 12

        for module, mod_pill_w, lines, row_h in rows:
            # Subtle item container with left accent bar
            draw.rounded_rectangle(
                [content_x0, y, content_x1, y + row_h],
                radius=14,
                fill=(249, 251, 254, 255),
                outline=(235, 241, 249, 255),
                width=1,
            )
            # Accent bar on left
            draw.rounded_rectangle(
                [content_x0 + 12, y + 12, content_x0 + 16, y + row_h - 12],
                radius=2,
                fill=(*cat.accent, 210),
            )
            text_x = content_x0 + 28
            text_y = y + 11

            if module:
                pill_w = mod_pill_w - 10
                pill_y0 = text_y + 1
                pill_y1 = text_y + 30
                draw.rounded_rectangle(
                    [text_x, pill_y0, text_x + pill_w, pill_y1],
                    radius=8,
                    fill=(*cat.tint, 255),
                )
                draw.text(
                    (text_x + pill_w / 2, (pill_y0 + pill_y1) / 2),
                    module,
                    font=f_mod,
                    fill=(*cat.accent, 255),
                    anchor="mm",
                )

            for idx, line in enumerate(lines):
                lx = text_x + (mod_pill_w if idx == 0 else 0)
                draw.text((lx, text_y + idx * line_h + 15), line, font=f_body, fill=(38, 49, 68, 255), anchor="lm")

            y += row_h + item_gap
        y += cat_gap - item_gap

    if data.omitted_items > 0:
        note = f"另有 {data.omitted_items} 项细节更新，完整日志请查看 GitHub Release 或官网"
        nw = int(draw.textlength(note, font=f_foot))
        draw.text(((width - nw) // 2, y + 2), note, font=f_foot, fill=(100, 116, 139, 255))
        y += omitted_h

    # Footer
    foot_y0 = card_y1 - footer_h
    draw.line([(content_x0, foot_y0), (content_x1, foot_y0)], fill=(228, 236, 246, 255), width=2)
    draw.text((content_x0, foot_y0 + 18), f"打开 {data.app_name} 检查更新即可自动升级", font=f_foot_b, fill=(30, 41, 59, 255))
    site_text = f"官网与手册：{data.site_url}"
    sw = int(draw.textlength(site_text, font=f_foot))
    draw.text((content_x1 - sw, foot_y0 + 20), site_text, font=f_foot, fill=(47, 140, 230, 255))

    if data.contributors:
        contrib_str = "本次贡献：" + "  ".join(data.contributors[:6])
        if len(data.contributors) > 6:
            contrib_str += f" 等 {len(data.contributors)} 位"
        draw.text((content_x0, foot_y0 + 52), contrib_str, font=f_foot, fill=(100, 116, 139, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, format="PNG", optimize=True)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changelog", type=Path, default=ROOT / "CHANGELOG.md")
    parser.add_argument("--version", default="", help="Target version in CHANGELOG.md (default: interface.json version)")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    parser.add_argument("--icon", type=Path, default=DEFAULT_ICON)
    parser.add_argument("--app-name", default="Obsyc")
    parser.add_argument("--subtitle", default="星布谷地自动化助手 · 更新公告")
    parser.add_argument("--site-url", default="obsyc.com")
    parser.add_argument("--max-items", type=int, default=14)
    parser.add_argument("--max-chars", type=int, default=92)
    args = parser.parse_args(argv)

    version = args.version.strip()
    if not version and (ROOT / "interface.json").is_file():
        version = str(json.loads((ROOT / "interface.json").read_text(encoding="utf-8-sig")).get("version", "")).strip()

    changelog_text = args.changelog.read_text(encoding="utf-8-sig")
    data = parse_changelog_section(
        changelog_text,
        version or None,
        app_name=args.app_name,
        subtitle=args.subtitle,
        site_url=args.site_url,
        max_items=args.max_items,
        max_chars_per_item=args.max_chars,
    )
    out = render_release_card(data, args.output, icon_path=args.icon)
    print(f"Rendered release card {out} (v{data.version}, {sum(len(c.items) for c in data.categories)}/{data.total_items} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
