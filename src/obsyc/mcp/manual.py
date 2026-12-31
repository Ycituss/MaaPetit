import re

import obsyc.mcp.shared as shared
from .shared import ToolError, read_json


_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _parse_markdown_headings(text):
    """提取首个一级标题与所有二级标题分节，跳过 fenced code block 内的井号注释。"""
    lines = text.splitlines(keepends=True)
    fence_char = ""
    fence_len = 0
    h1 = ""
    h2_starts = []
    for idx, line in enumerate(lines):
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            if not fence_char:
                fence_char, fence_len = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and line[fence.end():].strip() == "":
                fence_char, fence_len = "", 0
            continue
        if fence_char:
            continue
        if not h1 and line.startswith("# ") and not line.startswith("## "):
            h1 = line[2:].strip()
        elif line.startswith("## ") and not line.startswith("### "):
            h2_starts.append((idx, line[3:].strip()))
    sections = []
    for pos, (start, heading) in enumerate(h2_starts):
        end = h2_starts[pos + 1][0] if pos + 1 < len(h2_starts) else len(lines)
        sections.append((heading, "".join(lines[start:end])))
    return h1, sections


def _iter_nav_items(items):
    for item in items or []:
        yield item
        yield from _iter_nav_items(item.get("children"))


def _slug_from_manual_path(path, docs_zh):
    rel = path.relative_to(docs_zh).as_posix()
    if rel.endswith("/README.md"):
        return rel[: -len("/README.md")]
    if rel == "README.md":
        return ""
    return rel[:-3] if rel.endswith(".md") else rel


def _load_structured_manual_pages():
    docs_zh = shared.ROOT / "docs" / "zh-cn"
    manual_dir = docs_zh / "manual"
    if not manual_dir.is_dir():
        return []
    ordered = []
    seen = set()
    nav_path = shared.ROOT / "docs" / "nav.json"
    if nav_path.is_file():
        nav = read_json(nav_path)
        for group in nav.get("sections", []):
            if group.get("id") != "manual":
                continue
            for item in _iter_nav_items(group.get("items")):
                rel_file = item.get("file")
                if not rel_file:
                    continue
                target = (docs_zh / rel_file).resolve()
                if not target.is_file() or not target.is_relative_to(docs_zh.resolve()):
                    continue
                seen.add(target)
                title_map = item.get("title")
                title = title_map.get("zh-cn") if isinstance(title_map, dict) else None
                ordered.append((target, item.get("slug") or _slug_from_manual_path(target, docs_zh), title))
    # README.md 固定排在同目录最前，避免 Windows 大小写不敏感与 POSIX 字典序差异
    remaining = sorted(
        manual_dir.rglob("*.md"),
        key=lambda p: (p.relative_to(manual_dir).parent.as_posix().casefold(),
                       0 if p.name.casefold() == "readme.md" else 1,
                       p.name.casefold()),
    )
    for path in remaining:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        ordered.append((resolved, _slug_from_manual_path(path, docs_zh), None))
    pages = []
    root_resolved = shared.ROOT.resolve()
    for path, slug, nav_title in ordered:
        text = path.read_text(encoding="utf-8-sig")
        h1, h2_sections = _parse_markdown_headings(text)
        stem = path.parent.name if path.name.lower() == "readme.md" else path.stem
        rel_source = path.relative_to(root_resolved).as_posix()
        rel_doc = path.relative_to(docs_zh.resolve()).as_posix().removesuffix(".md")
        pages.append({
            "slug": slug,
            "rel_doc": rel_doc,
            "stem": stem,
            "source": rel_source,
            "title": nav_title or h1 or slug,
            "h1": h1,
            "content": text,
            "h2_sections": h2_sections,
        })
    return pages


def _match_text(candidates, key, *, prefix):
    for candidate in candidates:
        if not candidate:
            continue
        folded = candidate.casefold()
        if (folded.startswith(key) if prefix else folded == key):
            return True
    return False


def _read_legacy_manual(wanted):
    # 同时兼容单测只 patch ROOT 或只 patch MANUAL 两种方式
    manual_path = shared.MANUAL if shared.MANUAL != shared._DEFAULT_MANUAL else shared.ROOT / "docs" / "manual.md"
    if not manual_path.is_file():
        raise ToolError(f"未找到用户手册文件：{manual_path}")
    text = manual_path.read_text(encoding="utf-8-sig")
    _, sections = _parse_markdown_headings(text)
    titles = [heading for heading, _ in sections]
    if not wanted:
        return {"sections": titles}
    key = wanted.casefold()
    for prefix in (False, True):
        for heading, body in sections:
            folded = heading.casefold()
            if (folded.startswith(key) if prefix else folded == key):
                return {"content": body, "source": "docs/manual.md"}
    raise ToolError(f"手册没有章节「{wanted}」。现有章节：{titles}")


def read_manual(args):
    raw_wanted = args.get("section")
    if raw_wanted is not None and not isinstance(raw_wanted, str):
        raise ToolError("section 需要是字符串。")
    wanted = (raw_wanted or "").strip()
    pages = _load_structured_manual_pages()
    if not pages:
        return _read_legacy_manual(wanted)

    flat_sections = []
    seen_labels = set()
    page_index = []
    for page in pages:
        h2_titles = [heading for heading, _ in page["h2_sections"]]
        page_index.append({"slug": page["slug"], "title": page["title"], "sections": h2_titles})
        for label in (page["title"], *h2_titles):
            if label and label not in seen_labels:
                seen_labels.add(label)
                flat_sections.append(label)

    if not wanted:
        return {"sections": flat_sections, "pages": page_index}

    slug_key = wanted.strip("/").removesuffix(".md").casefold()
    raw_key = wanted.casefold()
    # 按 slug/文件名 -> 页面标题/一级标题 -> 二级标题三级顺序，每级均先精确后前缀匹配
    if slug_key:
        for prefix in (False, True):
            for page in pages:
                short_slug = page["slug"].removeprefix("manual/")
                candidates = (page["slug"], short_slug, page["rel_doc"], page["stem"])
                if _match_text(candidates, slug_key, prefix=prefix):
                    return {
                        "slug": page["slug"],
                        "title": page["title"],
                        "source": page["source"],
                        "content": page["content"],
                    }
    for prefix in (False, True):
        for page in pages:
            if _match_text((page["title"], page["h1"]), raw_key, prefix=prefix):
                return {
                    "slug": page["slug"],
                    "title": page["title"],
                    "source": page["source"],
                    "content": page["content"],
                }
    for prefix in (False, True):
        for page in pages:
            for heading, body in page["h2_sections"]:
                if _match_text((heading,), raw_key, prefix=prefix):
                    return {
                        "slug": page["slug"],
                        "title": page["title"],
                        "section": heading,
                        "source": page["source"],
                        "content": body,
                    }
    raise ToolError(f"手册没有章节「{wanted}」。可用章节：{flat_sections}")
