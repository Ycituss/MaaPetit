"""Sync gameta.gg item ID -> Simplified Chinese and 6-locale market name tables.

Builds:
1. ``client/src/data/gametaItemNames.json`` (embedded by Rust ``obsyc-aggregator`` via ``include_str!``)
   mapping numeric gameta.gg item IDs to Simplified Chinese names from ``data/zh-hans/mcnames.json``.
2. ``client/src/data/aggregator/locales/{en,zh-TW,ja,ko}.json`` mapping Simplified Chinese names
   to official English, Traditional Chinese, Japanese, and Korean market item names.
3. Merges missing official Vietnamese names from ``data/vi/mcnames.json`` into
   ``client/src/data/aggregatorViNames.json`` while preserving existing BWIKI/CN entries.

4. The shared shop attribute catalog from BWiki and GameTA market data.

Chunk hashes change on every gameta deploy; current chunk paths are discovered dynamically
from gameta's entry JS bundles.

Usage: uv run --no-project python scripts/sync_gameta_item_names.py
"""

from __future__ import annotations

from html.parser import HTMLParser
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".build" / "gameta"
OUTPUT = ROOT / "client" / "src" / "data" / "gametaItemNames.json"
VI_OUTPUT = ROOT / "client" / "src" / "data" / "aggregatorViNames.json"
LOCALES_DIR = ROOT / "client" / "src" / "data" / "aggregator" / "locales"
BASE = "https://gameta.gg/petit-planet"

# Maps gameta Nuxt data path key -> output locale file name (under LOCALES_DIR)
GAMETA_LOCALE_PATHS: dict[str, tuple[str, str]] = {
    "en": ("../data/mcnames.json", f"{BASE}/"),
    "zh-TW": ("../data/zh-hant/mcnames.json", f"{BASE}/zh-hant/"),
    "ja": ("../data/ja/mcnames.json", f"{BASE}/ja/"),
    "ko": ("../data/ko/mcnames.json", f"{BASE}/ko/"),
    "vi": ("../data/vi/mcnames.json", f"{BASE}/vi/"),
}
ZH_HANS_DATA_PATH = "../data/zh-hans/mcnames.json"
# Locales that legitimately share identical Hanzi/Kanji spellings with Simplified Chinese.
KEEP_IDENTICAL_LOCALES = frozenset({"zh-TW", "ja"})


def fetch(path: str, cache_name: str, refresh: bool = False) -> str:
    cached = CACHE / cache_name
    if refresh or not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(f"{BASE}/{path}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            cached.write_bytes(response.read())
    return cached.read_text(encoding="utf-8", errors="replace")


def discover_mcnames_chunks(refresh: bool = False) -> dict[str, str]:
    """Find hashed Nuxt JS chunks for all ``mcnames.json`` locale files."""
    page = fetch("furniture/", "en-furniture.html", refresh=refresh)
    chunks: dict[str, str] = {}
    for entry in dict.fromkeys(re.findall(r"/petit-planet/_nuxt/([A-Za-z0-9_.-]+\.js)", page)):
        source = fetch(f"_nuxt/{entry}", f"js/{entry}", refresh=refresh)
        for data_path, chunk in re.findall(
            r'"(\.\./data/(?:[A-Za-z0-9_-]+/)?mcnames\.json)":\(\)=>\w+\(\(\)=>import\(`\./([A-Za-z0-9_.-]+\.js)`',
            source,
        ):
            chunks[str(data_path)] = str(chunk)
    if ZH_HANS_DATA_PATH not in chunks:
        raise RuntimeError("Could not locate gameta zh-hans/mcnames Nuxt chunk")
    return chunks


def discover_mcnames_chunk(refresh: bool = False) -> str:
    """Find the hashed Nuxt JS chunk for ``../data/zh-hans/mcnames.json``."""
    return discover_mcnames_chunks(refresh=refresh)[ZH_HANS_DATA_PATH]


def parse_mcnames(source: str) -> dict[str, str]:
    """Parse ``{1101:`手工图桌`, 5e4:`杂草`, ...}`` or quoted entries from an mcnames chunk."""
    pairs: dict[str, str] = {}
    for raw_id, backtick_name, quoted_name in re.findall(
        r"""(?:^|[{,])\s*"?(\d+(?:[eE]\d+)?)"?\s*:\s*(?:`([^`]+)`|"([^"]+)")""",
        source,
    ):
        name = (backtick_name or quoted_name).strip()
        if name:
            item_id = str(int(float(raw_id)))
            pairs[item_id] = name
    if not pairs:
        raise ValueError("Parsed 0 item entries from gameta mcnames chunk")
    return dict(sorted(pairs.items(), key=lambda kv: int(kv[0])))


def build_zh_to_locale_map(
    zh_by_id: dict[str, str],
    target_by_id: dict[str, str],
    *,
    keep_identical: bool = False,
) -> dict[str, str]:
    """Join numeric IDs against Simplified Chinese names.

    Drops untranslated Chinese stubs (`localized == zh_name`) for non-Hanzi locales,
    while preserving valid homographs for locales that legitimately share characters
    with Simplified Chinese (such as ``zh-TW`` and ``ja``).
    """
    mapped: dict[str, str] = {}
    for item_id, zh_name in zh_by_id.items():
        localized = target_by_id.get(item_id, "").strip()
        if not localized or (not keep_identical and localized == zh_name):
            continue
        if zh_name not in mapped:
            mapped[zh_name] = localized
    return dict(sorted(mapped.items(), key=lambda kv: kv[0]))


class ShopTags(HTMLParser):
    """Read structured filter values, never infer colours from item names."""

    def __init__(self, category: str):
        super().__init__()
        self.category = category
        self.rows: dict[str, list[str]] = {}

    def handle_starttag(self, tag, attrs):
        if tag != "tr":
            return
        data = dict(attrs)
        name = data.get("data-name")
        if not name:
            return
        sub, kind, level, colors, materials, style = (
            (data.get(f"data-param{i}") or "").strip().replace(",", "、") for i in range(1, 7)
        )
        quality = {"1": "白色", "3": "蓝色", "4": "紫色", "5": "金色", "6": "奇迹"}.get(level, "")
        self.rows[name.strip()] = [
            self.category, sub, kind, colors, materials, style if self.category == "服饰" else "", quality,
        ]


def sync_shop_catalog(names: dict[str, str]) -> None:
    """Combine BWiki's furniture/clothing filters with the GameTA market directory."""
    rows = {}
    for category in ("家具", "服饰"):
        url = "https://wiki.biligame.com/xbgd/" + urllib.parse.quote(category + "筛选")
        parser = ShopTags(category)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as response:
            parser.feed(response.read().decode("utf-8"))
        if not parser.rows:
            raise ValueError(f"No shop attributes found for {category}")
        rows.update(parser.rows)

    market = json.loads(fetch("data/planets/zh-hans.json", "shop-zh-hans.json", refresh=True))
    for item_id, (name, _, kind) in market["items"].items():
        if not kind:
            continue
        canonical = names.setdefault(item_id, name)
        sub = market["kinds"][kind][0]
        if kind in {"b10", "b12", "b16"}:
            category = "种子"
        elif kind.startswith(("f", "k")) or kind == "b100":
            category = "家具"
        elif kind.startswith("w"):
            category = "服饰"
        else:
            category = "杂货"
        tags = rows.setdefault(canonical, [category, sub, "", "", "", "", ""])
        if not tags[2] and kind == "w5":
            tags[2] = sub
        if kind == "b25":
            tags[1:3] = ["其他", "礼包"]
        if canonical == "色彩罐头":
            tags[2] = "染色剂"

    output = LOCALES_DIR.parent / "shopCatalog.json"
    with output.open("w", encoding="utf-8", newline="\n") as out:
        out.write("{\n")
        for index, (name, tags) in enumerate(sorted(rows.items())):
            if index:
                out.write(",\n")
            out.write("  " + json.dumps(name, ensure_ascii=False) + ": " + json.dumps(tags, ensure_ascii=False))
        out.write("\n}\n")


def main() -> None:
    chunks = discover_mcnames_chunks()
    zh_chunk = chunks[ZH_HANS_DATA_PATH]
    zh_by_id = parse_mcnames(fetch(f"_nuxt/{zh_chunk}", f"js/{zh_chunk}"))
    sync_shop_catalog(zh_by_id)
    OUTPUT.write_text(
        json.dumps(zh_by_id, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {len(zh_by_id)} gameta item names to {OUTPUT.relative_to(ROOT)} (chunk: {zh_chunk})")

    LOCALES_DIR.mkdir(parents=True, exist_ok=True)
    for locale, (data_path, source_url) in GAMETA_LOCALE_PATHS.items():
        chunk = chunks.get(data_path)
        if not chunk:
            raise RuntimeError(f"Could not locate gameta mcnames chunk for {locale} ({data_path})")
        target_by_id = parse_mcnames(fetch(f"_nuxt/{chunk}", f"js/{chunk}"))
        mapped = build_zh_to_locale_map(
            zh_by_id,
            target_by_id,
            keep_identical=locale in KEEP_IDENTICAL_LOCALES,
        )

        if locale == "vi":
            existing_names: dict[str, str] = {}
            existing_source = source_url
            if VI_OUTPUT.exists():
                existing = json.loads(VI_OUTPUT.read_text(encoding="utf-8"))
                raw_names = existing.get("names", {})
                if isinstance(raw_names, dict):
                    existing_names = {str(k): str(v) for k, v in raw_names.items() if k and v}
                if isinstance(existing.get("source"), str) and existing["source"]:
                    existing_source = existing["source"]
            merged = dict(sorted({**mapped, **existing_names}.items(), key=lambda kv: kv[0]))
            VI_OUTPUT.write_text(
                json.dumps({"source": existing_source, "names": merged}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                f"Merged {len(mapped)} gameta vi names into {VI_OUTPUT.relative_to(ROOT)} "
                f"(total: {len(merged)}, chunk: {chunk})"
            )
            continue

        out_path = LOCALES_DIR / f"{locale}.json"
        out_path.write_text(
            json.dumps({"source": source_url, "names": mapped}, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"Wrote {len(mapped)} {locale} market names to {out_path.relative_to(ROOT)} (chunk: {chunk})")


if __name__ == "__main__":
    main()
