"""Render a concise, mobile-friendly single-image PNG release announcement card from CHANGELOG.md."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ICON = ROOT / "resource" / "icon.png"

SECTION_RE = re.compile(
    r"^## \[([^\]]+)\](?:[ \t]*-[ \t]*([^\n]*))?[ \t]*\n(.*?)(?=^## \[|\Z)",
    re.MULTILINE | re.DOTALL,
)
CATEGORY_RE = re.compile(r"^###\s+(.+?)\s*$")
BULLET_RE = re.compile(r"^\s*[-*+]\s+(.+?)\s*$")
MODULE_RE = re.compile(r"^[（(]([^）)]{1,24})[）)]\s*(.*)$")
PAREN_HANDLES_RE = re.compile(
    r"[（(]\s*(@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})(?:\s*[,、/&+\s]\s*@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))*)\s*[）)]"
)
HANDLE_TOKEN_RE = re.compile(r"@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
HANDLE_RE = re.compile(r"(?:^|(?<=[\s，。、；：！？）》】」』.,;:!?)\]]))(@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))(?=$|[\s，。、；：！？（《【「『.,;:!?(\[])")
ISSUE_REF_PARENS_RE = re.compile(r"\s*[（(]\s*#\d+(?:\s*[,，、/&+\s]\s*#\d+)*\s*[）)]")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")

NO_LINE_START = set("，。、；：！？）》】」』”’.,;:!?)]}%…")
NO_LINE_END = set("（([【《「『“‘")

CATEGORY_SPECS = (
    ("feature", "新功能", ("新功能", "新增", "feat", "feature", "✨"), (15, 148, 118), (232, 248, 243)),
    ("improve", "优化", ("优化", "改进", "提升", "perf", "improve", "🚀"), (37, 123, 227), (234, 243, 255)),
    ("fix", "Bug 修复", ("修复", "bug", "fix", "🐛"), (217, 102, 62), (255, 240, 234)),
    ("refactor", "重构", ("重构", "refactor", "♻️", "♻"), (14, 116, 144), (230, 247, 250)),
    ("docs", "文档", ("文档", "doc", "📚"), (99, 102, 241), (238, 240, 255)),
    ("other", "其他变更", (), (71, 85, 105), (241, 245, 249)),
)
SECONDARY_CATEGORY_KEYS = {"refactor", "docs"}
CATEGORY_WEIGHTS = {
    "feature": 1.35,
    "improve": 0.95,
    "fix": 1.05,
    "other": 0.80,
    "refactor": 0.70,
    "docs": 0.50,
}


@dataclass
class ReleaseItem:
    module: str
    text: str
    full_text: str
    extra_in_module: int = 0


@dataclass
class CategoryStat:
    key: str
    label: str
    total_count: int
    accent: tuple[int, int, int]
    tint: tuple[int, int, int]


@dataclass
class ReleaseCategory:
    key: str
    label: str
    accent: tuple[int, int, int]
    tint: tuple[int, int, int]
    items: list[ReleaseItem] = field(default_factory=list)
    total_count: int = 0
    omitted_count: int = 0
    omitted_modules: list[tuple[str, int]] = field(default_factory=list)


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
    category_totals: list[CategoryStat] = field(default_factory=list)
    folded_categories: list[tuple[str, int]] = field(default_factory=list)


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


def _extract_handles_and_clean(raw_bullet: str, contributors: list[str], seen_handles: set[str]) -> str:
    def _record(handle: str) -> None:
        key = handle.lower()
        if key not in seen_handles:
            seen_handles.add(key)
            contributors.append(handle)

    def _replace_paren(match: re.Match[str]) -> str:
        for h in HANDLE_TOKEN_RE.findall(match.group(1)):
            _record(h)
        return ""

    cleaned = PAREN_HANDLES_RE.sub(_replace_paren, raw_bullet)
    for hm in HANDLE_RE.finditer(cleaned):
        _record(hm.group(1))
    cleaned = HANDLE_RE.sub("", cleaned).strip()
    cleaned = ISSUE_REF_PARENS_RE.sub("", cleaned).strip()
    return cleaned


def _strip_unclosed_tail_paren(snippet: str) -> str:
    """If truncation leaves an unclosed `（...` or `(...` parenthetical clause, trim cleanly before it."""
    for open_ch, close_ch in (("（", "）"), ("(", ")")):
        last_open = snippet.rfind(open_ch)
        if last_open >= 14 and close_ch not in snippet[last_open:]:
            return snippet[:last_open].rstrip("，、：:；; ")
    return snippet


def condense_bullet(text: str, max_chars: int = 92) -> str:
    """Keep concise bullets verbatim and trim overly long ones at natural Chinese sentence boundaries."""
    cleaned = _clean_markdown_inline(text)
    if len(cleaned) <= max_chars:
        return cleaned

    # 0. If an overflowing parenthetical note `（...` starts after a solid lead sentence, drop the trailing note.
    window_probe = cleaned[: max_chars + 1]
    trimmed_before_paren = _strip_unclosed_tail_paren(window_probe)
    if trimmed_before_paren != window_probe and len(trimmed_before_paren) >= 18:
        return trimmed_before_paren if trimmed_before_paren.endswith(("。", "！", "？")) else f"{trimmed_before_paren}。"

    # 1. Prefer the primary summary sentence before a semicolon if it is informative.
    semi = cleaned.find("；")
    if 16 <= semi <= max_chars:
        head = _strip_unclosed_tail_paren(cleaned[:semi]).rstrip("，、：:；; ")
        return head if head.endswith(("。", "！", "？")) else f"{head}。"

    # 2. If a colon introduces a detailed breakdown, keep lead + first clause (or lead if already complete).
    colon = cleaned.find("：")
    if 14 <= colon <= max_chars - 8:
        after = cleaned[colon + 1 :]
        best_end = None
        for sep in ("。", "；", "，"):
            idx = after.find(sep)
            if idx != -1 and colon + 1 + idx <= max_chars:
                best_end = colon + 1 + idx
                break
        if best_end is not None and best_end >= 22:
            head = _strip_unclosed_tail_paren(cleaned[:best_end]).rstrip("，、：:；; ")
            return head if head.endswith(("。", "！", "？")) else f"{head}。"
        if colon >= 16:
            head = _strip_unclosed_tail_paren(cleaned[:colon]).rstrip("，、：:；; ")
            return head if head.endswith(("。", "！", "？")) else f"{head}。"

    # 3. Otherwise cut at the rightmost natural punctuation before max_chars.
    window = cleaned[: max_chars + 1]
    for sep in ("。", "；", "！", "？"):
        idx = window.rfind(sep)
        if idx >= 18:
            return cleaned[: idx + 1]
    for sep in ("，", "：", "、"):
        idx = window.rfind(sep)
        if idx >= 20:
            head = _strip_unclosed_tail_paren(cleaned[:idx]).rstrip("，、：:；; ")
            return head + "…"

    raw_cut = cleaned[: max_chars - 1]
    if len(cleaned) >= max_chars and cleaned[max_chars - 1].isascii() and (cleaned[max_chars - 1].isalnum() or cleaned[max_chars - 1] in "._-/:"):
        # Avoid slicing in the middle of an ASCII identifier or file path when possible.
        j = len(raw_cut)
        while j > 0 and raw_cut[j - 1].isascii() and (raw_cut[j - 1].isalnum() or raw_cut[j - 1] in "._-/:"):
            j -= 1
        if j >= 20:
            raw_cut = raw_cut[:j]
    head = _strip_unclosed_tail_paren(raw_cut).rstrip("，、：:；; ")
    return head + "…"


def _split_pool_budget(pool: list[ReleaseCategory], budget: int) -> dict[str, int]:
    if budget <= 0 or not pool:
        return {c.key: 0 for c in pool}
    total = sum(len(c.items) for c in pool)
    if total <= budget:
        return {c.key: len(c.items) for c in pool}
    if budget < len(pool):
        return {c.key: (1 if idx < budget else 0) for idx, c in enumerate(pool)}

    if budget >= 6 * len(pool):
        floor_each = 4
    elif budget >= 3 * len(pool):
        floor_each = 2
    else:
        floor_each = 1

    alloc = {c.key: min(len(c.items), floor_each) for c in pool}
    remaining = budget - sum(alloc.values())
    scores = {
        c.key: CATEGORY_WEIGHTS.get(c.key, 1.0) * math.sqrt(len(c.items))
        for c in pool
    }

    while remaining > 0:
        expandable = [c for c in pool if alloc[c.key] < len(c.items)]
        if not expandable:
            break
        score_sum = sum(scores[c.key] for c in expandable) or float(len(expandable))
        quotas: list[tuple[float, int, str]] = []
        gained_any = 0
        for idx, c in enumerate(expandable):
            cap = len(c.items) - alloc[c.key]
            exact = remaining * (scores[c.key] / score_sum)
            whole = min(cap, int(math.floor(exact)))
            alloc[c.key] += whole
            gained_any += whole
            if alloc[c.key] < len(c.items):
                quotas.append((exact - math.floor(exact), -idx, c.key))
        remaining -= gained_any
        if remaining <= 0 or not quotas:
            break
        quotas.sort(reverse=True)
        if gained_any == 0:
            take = min(remaining, len(quotas))
            for _, _, key in quotas[:take]:
                alloc[key] += 1
            remaining -= take
        else:
            take = min(remaining, len(quotas))
            for _, _, key in quotas[:take]:
                alloc[key] += 1
            remaining -= take

    # In 2-column layout (budget >= 12), pair up odd truncated categories into even counts when possible.
    if budget >= 12:
        odd_keys = [
            c.key for c in pool
            if alloc[c.key] % 2 == 1 and floor_each < alloc[c.key] < len(c.items)
        ]
        while len(odd_keys) >= 2:
            hi_key = odd_keys.pop(0)
            lo_key = odd_keys.pop(-1)
            alloc[hi_key] += 1
            alloc[lo_key] -= 1

    return alloc


def _allocate_category_budgets(categories: list[ReleaseCategory], max_items: int) -> dict[str, int]:
    cap = max(1, max_items)
    total = sum(len(c.items) for c in categories)
    if total <= cap:
        return {c.key: len(c.items) for c in categories}

    primary = [c for c in categories if c.key not in SECONDARY_CATEGORY_KEYS]
    secondary = [c for c in categories if c.key in SECONDARY_CATEGORY_KEYS]
    primary_total = sum(len(c.items) for c in primary)

    if primary and primary_total >= cap:
        alloc = _split_pool_budget(primary, cap)
        for c in secondary:
            alloc[c.key] = 0
        return alloc

    if primary:
        alloc = {c.key: len(c.items) for c in primary}
        sec_alloc = _split_pool_budget(secondary, cap - primary_total)
        alloc.update(sec_alloc)
        return alloc

    return _split_pool_budget(secondary, cap)


def _select_diverse_items(
    items: list[ReleaseItem],
    budget: int,
) -> tuple[list[ReleaseItem], list[tuple[str, int]]]:
    """Select representative items across distinct modules via round-robin so one module never monopolizes a section."""
    if budget <= 0:
        mod_counts: dict[str, int] = {}
        for it in items:
            if it.module:
                mod_counts[it.module] = mod_counts.get(it.module, 0) + 1
        omitted_mods = sorted(mod_counts.items(), key=lambda kv: -kv[1])
        return [], omitted_mods

    if len(items) <= budget:
        return list(items), []

    buckets: dict[str, list[tuple[int, ReleaseItem]]] = {}
    first_seen: dict[str, int] = {}
    for idx, item in enumerate(items):
        bkey = item.module if item.module else "__untagged__"
        if bkey not in buckets:
            buckets[bkey] = []
            first_seen[bkey] = idx
        buckets[bkey].append((idx, item))

    def _bucket_sort_key(bkey: str) -> tuple[int, int]:
        size = len(buckets[bkey])
        effective = max(1, size // 3) if bkey == "__untagged__" else size
        return (-effective, first_seen[bkey])

    ordered_keys = sorted(buckets.keys(), key=_bucket_sort_key)
    cursors = {k: 0 for k in ordered_keys}
    picked: list[tuple[int, ReleaseItem]] = []

    while len(picked) < budget:
        progressed = False
        for bkey in ordered_keys:
            pos = cursors[bkey]
            if pos < len(buckets[bkey]):
                picked.append(buckets[bkey][pos])
                cursors[bkey] = pos + 1
                progressed = True
                if len(picked) >= budget:
                    break
        if not progressed:
            break

    # Group picked items by first appearance of their module so same-module items stay adjacent and ordered naturally.
    picked.sort(key=lambda pair: (first_seen[pair[1].module or "__untagged__"], pair[0]))
    selected = [
        ReleaseItem(module=it.module, text=it.text, full_text=it.full_text)
        for _, it in picked
    ]

    shown_by_mod: dict[str, int] = {}
    last_by_mod: dict[str, ReleaseItem] = {}
    for it in selected:
        if it.module:
            shown_by_mod[it.module] = shown_by_mod.get(it.module, 0) + 1
            last_by_mod[it.module] = it

    omitted_modules: list[tuple[str, int, int]] = []
    for bkey, entries in buckets.items():
        if bkey == "__untagged__":
            continue
        omitted_n = len(entries) - shown_by_mod.get(bkey, 0)
        if omitted_n > 0:
            omitted_modules.append((bkey, omitted_n, first_seen[bkey]))
            if bkey in last_by_mod:
                last_by_mod[bkey].extra_in_module = omitted_n

    omitted_modules.sort(key=lambda t: (-t[1], t[2]))
    return selected, [(name, cnt) for name, cnt, _ in omitted_modules]


def parse_changelog_section(
    changelog_text: str,
    version: str | None = None,
    *,
    app_name: str = "Obsyc",
    subtitle: str = "星布谷地自动化助手 · 更新公告",
    site_url: str = "obsyc.com",
    max_items: int = 24,
    max_chars_per_item: int = 58,
) -> ReleaseCardData:
    """Parse a single version section from CHANGELOG.md into curated, module-diverse card data."""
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
                by_key[key] = ReleaseCategory(key=key, label=label, accent=accent, tint=tint)
            current_cat = by_key[key]
            continue

        bul_m = BULLET_RE.match(line)
        if not bul_m:
            continue
        if current_cat is None:
            key, label, accent, tint = _classify_category("其他变更")
            if key not in by_key:
                by_key[key] = ReleaseCategory(key=key, label=label, accent=accent, tint=tint)
            current_cat = by_key[key]

        content = _extract_handles_and_clean(bul_m.group(1).strip(), contributors, seen_handles)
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

    spec_order = {spec[0]: idx for idx, spec in enumerate(CATEGORY_SPECS)}
    raw_categories = sorted(
        (c for c in by_key.values() if c.items),
        key=lambda c: spec_order.get(c.key, 99),
    )
    for cat in raw_categories:
        cat.total_count = len(cat.items)

    category_totals = [
        CategoryStat(
            key=cat.key,
            label=cat.label,
            total_count=cat.total_count,
            accent=cat.accent,
            tint=cat.tint,
        )
        for cat in raw_categories
    ]
    total_items = sum(cat.total_count for cat in raw_categories)
    budgets = _allocate_category_budgets(raw_categories, max_items)

    curated_categories: list[ReleaseCategory] = []
    folded_categories: list[tuple[str, int]] = []
    shown_total = 0

    for cat in raw_categories:
        budget = budgets.get(cat.key, 0)
        if budget <= 0:
            folded_categories.append((cat.label, cat.total_count))
            continue
        selected, omitted_mods = _select_diverse_items(cat.items, budget)
        cat.items = selected
        cat.omitted_count = max(0, cat.total_count - len(selected))
        cat.omitted_modules = omitted_mods
        if cat.items:
            curated_categories.append(cat)
            shown_total += len(cat.items)

    return ReleaseCardData(
        app_name=app_name,
        subtitle=subtitle,
        site_url=site_url,
        version=matched_version,
        date=matched_date,
        categories=curated_categories,
        contributors=contributors,
        total_items=total_items,
        omitted_items=max(0, total_items - shown_total),
        category_totals=category_totals,
        folded_categories=folded_categories,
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
        if ch.isascii() and (ch.isalnum() or ch in "._-/:@#"):
            j = i + 1
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] in "._-/:@#"):
                j += 1
            token = text[i:j]
            if draw.textlength(token, font=font) > limit:
                token = ch
                i += 1
            else:
                i = j
        else:
            token = ch
            i += 1

        if not cur and lines and len(token) == 1 and token in NO_LINE_START:
            lines[-1] += token
            continue

        candidate = cur + token
        if cur and draw.textlength(candidate, font=font) > limit:
            if token in NO_LINE_START and len(token) == 1:
                lines.append(candidate)
                cur = ""
            elif len(cur) > 1 and cur[-1] in NO_LINE_END:
                lines.append(cur[:-1].rstrip())
                cur = cur[-1] + token.lstrip()
            else:
                lines.append(cur.rstrip())
                cur = token.lstrip()
            limit = max_width
        else:
            cur = candidate
    if cur:
        lines.append(cur.rstrip())
    return lines or [""]


def _fit_single_line(draw, text: str, font, max_width: int) -> str:
    clean = text.strip()
    if not clean or draw.textlength(clean, font=font) <= max_width:
        return clean
    lo, hi = 0, len(clean)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(clean[:mid].rstrip() + "…", font=font) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return (clean[:lo].rstrip("，、·:： ") + "…") if lo > 0 else "…"


def _format_category_omitted_note(cat: ReleaseCategory) -> str:
    if cat.omitted_count <= 0:
        return ""
    sep = " " if cat.label and cat.label[0].isascii() else ""
    label = f"{sep}{cat.label}"
    if cat.omitted_modules:
        top = " · ".join(f"{name}({cnt})" for name, cnt in cat.omitted_modules[:7])
        tail = f" 等 {len(cat.omitted_modules)} 个模块" if len(cat.omitted_modules) > 7 else " 等模块"
        return f"其余 {cat.omitted_count} 项{label}涵盖：{top}{tail}"
    return f"另有 {cat.omitted_count} 项{label}细节，详见完整更新日志"


def _format_footer_omitted_note(data: ReleaseCardData) -> str:
    shown = sum(len(c.items) for c in data.categories)
    if data.folded_categories:
        folded = "、".join(f"{label} {cnt} 项" for label, cnt in data.folded_categories)
        return f"另含 {folded} · 完整 {data.total_items} 项更新日志可在软件内「检查更新」或 GitHub Release 查看"
    if data.omitted_items > 0:
        return f"上图精选 {shown} / {data.total_items} 项核心更新 · 完整日志可在软件内「检查更新」或 GitHub Release 查看"
    return ""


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
        pts = [
            (cx, cy - 9), (cx + 2.5, cy - 2.5),
            (cx + 9, cy), (cx + 2.5, cy + 2.5),
            (cx, cy + 9), (cx - 2.5, cy + 2.5),
            (cx - 9, cy), (cx - 2.5, cy - 2.5),
        ]
        draw.polygon(pts, fill=color)
    elif kind == "improve":
        draw.line([(cx, cy + 7), (cx, cy - 6)], fill=color, width=3)
        draw.line([(cx - 6, cy - 1), (cx, cy - 7), (cx + 6, cy - 1)], fill=color, width=3, joint="curve")
    elif kind == "fix":
        draw.line([(cx - 7, cy + 1), (cx - 2, cy + 6), (cx + 7, cy - 5)], fill=color, width=3, joint="curve")
    elif kind == "refactor":
        bbox = [cx - 7, cy - 7, cx + 7, cy + 7]
        draw.arc(bbox, start=205, end=345, fill=color, width=2)
        draw.polygon([(cx + 7, cy - 2), (cx + 3, cy - 5), (cx + 7, cy - 6)], fill=color)
        draw.arc(bbox, start=25, end=165, fill=color, width=2)
        draw.polygon([(cx - 7, cy + 2), (cx - 3, cy + 5), (cx - 7, cy + 6)], fill=color)
    else:
        draw.rounded_rectangle([cx - 6, cy - 7, cx + 6, cy + 7], radius=2, outline=color, width=2)
        draw.line([(cx - 3, cy - 2), (cx + 3, cy - 2)], fill=color, width=2)
        draw.line([(cx - 3, cy + 2), (cx + 2, cy + 2)], fill=color, width=2)


@dataclass
class _CellSpec:
    x_offset: int
    width: int
    pill_text: str
    pill_box_w: int
    lines: list[str]
    height: int


@dataclass
class _CategoryLayout:
    category: ReleaseCategory
    sub_label: str
    rows: list[tuple[int, list[_CellSpec]]]
    omitted_note: str


def _measure_cell(mdraw, item: ReleaseItem, cell_w: int, f_mod, f_body, line_h: int) -> _CellSpec:
    pill_text = ""
    mod_indent = 0
    if item.module:
        pill_text = f"{item.module} +{item.extra_in_module}" if item.extra_in_module > 0 else item.module
        mod_indent = int(mdraw.textlength(pill_text, font=f_mod)) + 22 + 10
    lines = _wrap_text(mdraw, item.text, f_body, cell_w - 44, first_line_indent=mod_indent)
    row_h = max(42, len(lines) * line_h + 20)
    return _CellSpec(
        x_offset=0,
        width=cell_w,
        pill_text=pill_text,
        pill_box_w=mod_indent,
        lines=lines,
        height=row_h,
    )


def _measure_chips(
    mdraw,
    data: ReleaseCardData,
    content_w: int,
    f_stat,
) -> list[list[tuple[str, int, tuple[int, int, int], tuple[int, int, int]]]]:
    stats = data.category_totals or [
        CategoryStat(c.key, c.label, c.total_count or len(c.items), c.accent, c.tint)
        for c in data.categories
    ]
    raw_chips: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = [
        (f"共 {data.total_items} 项更新", (30, 41, 59), (223, 233, 246)),
    ]
    for st in stats:
        raw_chips.append((f"{st.label} {st.total_count}", st.accent, st.tint))

    rows: list[list[tuple[str, int, tuple[int, int, int], tuple[int, int, int]]]] = [[]]
    cur_x = 0
    for label, accent, tint in raw_chips:
        cw = int(mdraw.textlength(label, font=f_stat)) + 26
        if rows[-1] and cur_x + cw > content_w:
            rows.append([])
            cur_x = 0
        rows[-1].append((label, cw, accent, tint))
        cur_x += cw + 10
    return rows


def _measure_categories(
    mdraw,
    data: ReleaseCardData,
    content_w: int,
    two_col: bool,
    col_gap: int,
    f_mod,
    f_body,
    f_note,
    line_h: int,
    item_gap: int,
    cat_gap: int,
    cat_header_h: int,
) -> tuple[list[_CategoryLayout], int]:
    col_w = (content_w - col_gap) // 2 if two_col else content_w
    layouts: list[_CategoryLayout] = []
    body_h = 24

    for cat in data.categories:
        body_h += cat_header_h + 12
        rows: list[tuple[int, list[_CellSpec]]] = []
        items = cat.items
        i = 0
        while i < len(items):
            if two_col and i + 1 < len(items):
                left = _measure_cell(mdraw, items[i], col_w, f_mod, f_body, line_h)
                right = _measure_cell(mdraw, items[i + 1], col_w, f_mod, f_body, line_h)
                pair_h = max(left.height, right.height)
                left.x_offset = 0
                left.height = pair_h
                right.x_offset = col_w + col_gap
                right.height = pair_h
                rows.append((pair_h, [left, right]))
                body_h += pair_h + item_gap
                i += 2
            else:
                single = _measure_cell(mdraw, items[i], content_w, f_mod, f_body, line_h)
                single.x_offset = 0
                rows.append((single.height, [single]))
                body_h += single.height + item_gap
                i += 1

        raw_note = _format_category_omitted_note(cat)
        fitted_note = _fit_single_line(mdraw, raw_note, f_note, content_w - 36) if raw_note else ""
        if fitted_note:
            body_h += 36 + item_gap

        sub_label = ""
        if cat.omitted_count > 0:
            sub_label = f"精选 {len(cat.items)} / 共 {cat.total_count} 项"
        elif data.omitted_items > 0:
            sub_label = f"共 {len(cat.items)} 项"

        body_h += cat_gap - item_gap
        layouts.append(_CategoryLayout(category=cat, sub_label=sub_label, rows=rows, omitted_note=fitted_note))

    return layouts, body_h


def _draw_hero_section(
    canvas,
    draw,
    data: ReleaseCardData,
    chip_rows: list[list[tuple[str, int, tuple[int, int, int], tuple[int, int, int]]]],
    *,
    card_x0: int,
    card_x1: int,
    card_y0: int,
    card_y1: int,
    header_h: int,
    content_x0: int,
    content_x1: int,
    icon_path: Path | None,
    f_title,
    f_sub,
    f_ver,
    f_date,
    f_stat,
) -> None:
    from PIL import Image, ImageDraw

    card_w = card_x1 - card_x0
    hero_layer = Image.new("RGBA", (card_w, header_h), (236, 246, 255, 255))
    _draw_vertical_gradient(hero_layer, (230, 244, 255), (240, 245, 255), (249, 251, 255))
    hero_mask = Image.new("L", (card_w, header_h), 0)
    ImageDraw.Draw(hero_mask).rounded_rectangle([0, 0, card_w, header_h + 28], radius=28, fill=255)
    canvas.paste(hero_layer, (card_x0, card_y0), hero_mask)

    draw.line([(card_x0, card_y0 + header_h), (card_x1, card_y0 + header_h)], fill=(224, 235, 248, 255), width=2)
    draw.rounded_rectangle([card_x0, card_y0, card_x1, card_y1], radius=28, outline=(214, 228, 245, 255), width=2)

    icon_size = 84
    icon_x = content_x0
    icon_y = card_y0 + 28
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

    draw.text((title_x, card_y0 + 28), data.app_name, font=f_title, fill=(30, 41, 59, 255))
    draw.text((title_x, card_y0 + 80), data.subtitle, font=f_sub, fill=(91, 107, 130, 255))

    ver_label = data.version if data.version.startswith(("v", "V", "待")) else f"v{data.version}"
    ver_w = int(draw.textlength(ver_label, font=f_ver)) + 40
    ver_h = 46
    ver_x1 = content_x1
    ver_x0 = ver_x1 - ver_w
    ver_y0 = card_y0 + 28
    draw.rounded_rectangle([ver_x0, ver_y0, ver_x1, ver_y0 + ver_h], radius=23, fill=(47, 140, 230, 255))
    draw.text(((ver_x0 + ver_x1) / 2, ver_y0 + ver_h / 2), ver_label, font=f_ver, fill=(255, 255, 255, 255), anchor="mm")
    if data.date:
        date_w = int(draw.textlength(data.date, font=f_date))
        draw.text((ver_x1 - date_w - 4, ver_y0 + ver_h + 10), data.date, font=f_date, fill=(100, 116, 139, 255))

    chip_y = card_y0 + 128
    chip_h = 32
    for row in chip_rows:
        chip_x = content_x0
        for label, cw, accent, tint in row:
            draw.rounded_rectangle([chip_x, chip_y, chip_x + cw, chip_y + chip_h], radius=16, fill=(*tint, 255))
            draw.text((chip_x + cw / 2, chip_y + chip_h / 2), label, font=f_stat, fill=(*accent, 255), anchor="mm")
            chip_x += cw + 10
        chip_y += chip_h + 8


def _draw_body_sections(
    draw,
    layouts: list[_CategoryLayout],
    *,
    start_y: int,
    content_x0: int,
    content_x1: int,
    cat_header_h: int,
    line_h: int,
    item_gap: int,
    cat_gap: int,
    f_cat,
    f_sub_cat,
    f_mod,
    f_body,
    f_note,
) -> int:
    y = start_y
    for layout in layouts:
        cat = layout.category
        badge_w = int(draw.textlength(cat.label, font=f_cat)) + 56
        draw.rounded_rectangle([content_x0, y, content_x0 + badge_w, y + cat_header_h], radius=14, fill=(*cat.tint, 255))
        _draw_category_icon(draw, cat.key, content_x0 + 22, y + cat_header_h // 2, cat.accent)
        draw.text((content_x0 + 40, y + cat_header_h / 2), cat.label, font=f_cat, fill=(*cat.accent, 255), anchor="lm")

        rule_x0 = content_x0 + badge_w + 16
        if layout.sub_label:
            draw.text((rule_x0, y + cat_header_h / 2), layout.sub_label, font=f_sub_cat, fill=(100, 116, 139, 255), anchor="lm")
            rule_x0 += int(draw.textlength(layout.sub_label, font=f_sub_cat)) + 16

        if rule_x0 < content_x1 - 20:
            draw.line([(rule_x0, y + cat_header_h // 2), (content_x1, y + cat_header_h // 2)], fill=(232, 239, 248, 255), width=2)
        y += cat_header_h + 12

        for row_h, cells in layout.rows:
            for cell in cells:
                cx0 = content_x0 + cell.x_offset
                cx1 = cx0 + cell.width
                draw.rounded_rectangle(
                    [cx0, y, cx1, y + row_h],
                    radius=13,
                    fill=(249, 251, 254, 255),
                    outline=(235, 241, 249, 255),
                    width=1,
                )
                draw.rounded_rectangle(
                    [cx0 + 11, y + 11, cx0 + 15, y + row_h - 11],
                    radius=2,
                    fill=(*cat.accent, 210),
                )
                text_x = cx0 + 25
                text_y = y + 10

                if cell.pill_text:
                    pill_w = cell.pill_box_w - 10
                    pill_y0 = text_y + 1
                    pill_y1 = text_y + 28
                    draw.rounded_rectangle([text_x, pill_y0, text_x + pill_w, pill_y1], radius=8, fill=(*cat.tint, 255))
                    draw.text(
                        (text_x + pill_w / 2, (pill_y0 + pill_y1) / 2),
                        cell.pill_text,
                        font=f_mod,
                        fill=(*cat.accent, 255),
                        anchor="mm",
                    )

                for idx, line in enumerate(cell.lines):
                    lx = text_x + (cell.pill_box_w if idx == 0 else 0)
                    draw.text((lx, text_y + idx * line_h + 14), line, font=f_body, fill=(38, 49, 68, 255), anchor="lm")

            y += row_h + item_gap

        if layout.omitted_note:
            draw.rounded_rectangle(
                [content_x0, y, content_x1, y + 36],
                radius=10,
                fill=(*cat.tint, 135),
                outline=(*cat.accent, 55),
                width=1,
            )
            draw.text((content_x0 + 16, y + 18), f"+  {layout.omitted_note}", font=f_note, fill=(71, 85, 105, 255), anchor="lm")
            y += 36 + item_gap

        y += cat_gap - item_gap
    return y


def render_release_card(
    data: ReleaseCardData,
    output_path: Path,
    *,
    icon_path: Path | None = DEFAULT_ICON,
) -> Path:
    """Render ReleaseCardData to a crisp high-DPI single-image PNG announcement card."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    reg_path = _find_cjk_font(bold=False)
    if not reg_path:
        raise RuntimeError("No CJK font found on system (install fonts-noto-cjk on Linux or Microsoft YaHei on Windows)")
    bold_path = _find_cjk_font(bold=True) or reg_path

    shown_count = sum(len(c.items) for c in data.categories)
    two_col = shown_count > 10

    width = 1360 if two_col else 1040
    outer_pad = 32 if two_col else 36
    inner_pad = 40 if two_col else 42
    col_gap = 20
    card_x0 = outer_pad
    card_x1 = width - outer_pad
    content_x0 = card_x0 + inner_pad
    content_x1 = card_x1 - inner_pad
    content_w = content_x1 - content_x0

    f_title = ImageFont.truetype(bold_path, 38)
    f_sub = ImageFont.truetype(reg_path, 20)
    f_ver = ImageFont.truetype(bold_path, 26)
    f_date = ImageFont.truetype(reg_path, 18)
    f_stat = ImageFont.truetype(bold_path, 17 if two_col else 18)
    f_cat = ImageFont.truetype(bold_path, 22 if two_col else 23)
    f_sub_cat = ImageFont.truetype(reg_path, 17)
    f_mod = ImageFont.truetype(bold_path, 17 if two_col else 19)
    f_body = ImageFont.truetype(reg_path, 20 if two_col else 22)
    f_note = ImageFont.truetype(reg_path, 17)
    f_foot_b = ImageFont.truetype(bold_path, 20)
    f_foot = ImageFont.truetype(reg_path, 18)

    line_h = 30 if two_col else 33
    item_gap = 12 if two_col else 14
    cat_gap = 24 if two_col else 26
    cat_header_h = 42 if two_col else 44

    scratch = Image.new("RGBA", (10, 10))
    mdraw = ImageDraw.Draw(scratch)

    chip_rows = _measure_chips(mdraw, data, content_w, f_stat)
    header_h = 136 + len(chip_rows) * 40

    layouts, body_h = _measure_categories(
        mdraw,
        data,
        content_w,
        two_col,
        col_gap,
        f_mod,
        f_body,
        f_note,
        line_h,
        item_gap,
        cat_gap,
        cat_header_h,
    )

    raw_footer_note = _format_footer_omitted_note(data)
    footer_note = _fit_single_line(mdraw, raw_footer_note, f_foot, content_w) if raw_footer_note else ""
    omitted_h = 42 if footer_note else 0
    footer_h = 98 if data.contributors else 76
    card_h = header_h + body_h + omitted_h + footer_h
    height = outer_pad * 2 + card_h

    canvas = Image.new("RGBA", (width, height), (235, 245, 255, 255))
    _draw_vertical_gradient(canvas, (226, 242, 255), (242, 245, 255), (255, 244, 241))

    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse([-120, -120, 360, 360], fill=(120, 198, 255, 70))
    gdraw.ellipse([width - 340, -90, width + 140, 390], fill=(170, 178, 255, 65))
    gdraw.ellipse([width - 380, height - 340, width + 120, height + 140], fill=(252, 180, 176, 65))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=48))
    canvas = Image.alpha_composite(canvas, glow)

    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [card_x0, outer_pad + 10, card_x1, outer_pad + card_h + 10],
        radius=28,
        fill=(37, 65, 110, 30),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))
    canvas = Image.alpha_composite(canvas, shadow)

    draw = ImageDraw.Draw(canvas)
    card_y0 = outer_pad
    card_y1 = outer_pad + card_h
    draw.rounded_rectangle([card_x0, card_y0, card_x1, card_y1], radius=28, fill=(255, 255, 255, 255))

    _draw_hero_section(
        canvas,
        draw,
        data,
        chip_rows,
        card_x0=card_x0,
        card_x1=card_x1,
        card_y0=card_y0,
        card_y1=card_y1,
        header_h=header_h,
        content_x0=content_x0,
        content_x1=content_x1,
        icon_path=icon_path,
        f_title=f_title,
        f_sub=f_sub,
        f_ver=f_ver,
        f_date=f_date,
        f_stat=f_stat,
    )

    draw = ImageDraw.Draw(canvas)
    y = _draw_body_sections(
        draw,
        layouts,
        start_y=card_y0 + header_h + 24,
        content_x0=content_x0,
        content_x1=content_x1,
        cat_header_h=cat_header_h,
        line_h=line_h,
        item_gap=item_gap,
        cat_gap=cat_gap,
        f_cat=f_cat,
        f_sub_cat=f_sub_cat,
        f_mod=f_mod,
        f_body=f_body,
        f_note=f_note,
    )

    if footer_note:
        nw = int(draw.textlength(footer_note, font=f_foot))
        draw.text(((width - nw) // 2, y + 2), footer_note, font=f_foot, fill=(100, 116, 139, 255))

    foot_y0 = card_y1 - footer_h
    draw.line([(content_x0, foot_y0), (content_x1, foot_y0)], fill=(228, 236, 246, 255), width=2)
    draw.text((content_x0, foot_y0 + 18), f"打开 {data.app_name} 检查更新即可自动升级", font=f_foot_b, fill=(30, 41, 59, 255))
    site_text = f"官网与手册：{data.site_url}"
    sw = int(draw.textlength(site_text, font=f_foot))
    draw.text((content_x1 - sw, foot_y0 + 20), site_text, font=f_foot, fill=(47, 140, 230, 255))

    if data.contributors:
        max_show = 8 if two_col else 6
        contrib_str = "本次贡献：" + "  ".join(data.contributors[:max_show])
        if len(data.contributors) > max_show:
            contrib_str += f" 等 {len(data.contributors)} 位"
        contrib_str = _fit_single_line(draw, contrib_str, f_foot, content_w)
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
    parser.add_argument("--max-items", type=int, default=24)
    parser.add_argument("--max-chars", type=int, default=58)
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
