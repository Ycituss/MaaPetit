# Documentation Guidelines

Obsyc's `docs/` directory serves four consumers from a single source tree: readers browsing Markdown on GitHub, offline docs bundled in the portable Windows release zip, the official static documentation site at [https://www.ycitus.cn](https://www.ycitus.cn) (`Obsyc-website`), and the local AI setup tool `read_manual` in `src/obsyc/mcp/`.

## Three-Tier Directory Layout

Each locale directory (`docs/zh-cn/` and `docs/en-us/`) separates end-user instructions, machine schemas, and contributor guides:

```text
docs/
├── README.md                    # Bilingual entry point & full directory map
├── nav.json                     # Canonical navigation tree, titles & legacy anchor map
├── manual.md                    # Compact legacy Chinese redirect index -> zh-cn/manual/
├── manual.en.md                 # Compact legacy English redirect index -> en-us/manual/
├── images/                      # Shared screenshots & icon assets (13 PNG files)
├── zh-cn/                       # Simplified Chinese documentation (/docs/...)
│   ├── README.md
│   ├── manual/                  # User Manual (including manual/features/*)
│   ├── protocol/                # Interface, Pipeline/Model, and MCP specifications
│   └── develop/                 # Architecture, Build, Custom Agent, CI, Contributing, Docs
└── en-us/                       # English documentation (/en/docs/...)
    ├── README.md
    ├── manual/
    ├── protocol/
    └── develop/
```

## Strict `zh-cn` / `en-us` Parity & `docs/nav.json`

1. **1:1 file mirroring**: Every `.md` file inside `docs/zh-cn/` must have an exact counterpart at the identical relative path inside `docs/en-us/`, with zero orphan files in either locale. On `https://www.ycitus.cn`, clicking the language switcher navigates directly between `/docs/<slug>/` and `/en/docs/<slug>/`.
2. **Single source of navigation (`docs/nav.json`)**:
   - Adding, renaming, or reordering a page requires updating `docs/nav.json` (`sections[].items`, plus optional nested `children`).
   - Every item defines `slug` (URL path segment under `/docs/` and `/en/docs/`), `file` (relative path inside `docs/zh-cn/` and `docs/en-us/`), bilingual `title`, and bilingual `description`.
   - Each page's top `# ` H1 heading should match its `title` in `docs/nav.json`.
   - `legacyManualAnchors` in `docs/nav.json` maps historical `/manual/#<hash>` and `/manual/en/#<hash>` fragments to their new multi-page routes so existing bookmarks and community links redirect without 404s.

## Pure GFM Markdown (Why Raw HTML Is Banned)

> [!WARNING]
> Never place raw HTML tags (such as `<div>`, `<details>`, `<summary>`, `<br>`, `<img>`, `<table>`, or `<span>`) outside backticks inside `docs/zh-cn/**` or `docs/en-us/**`.

The website builder (`build.mjs` in `Obsyc-website`) configures `marked` to pass all raw HTML tokens through `escapeHtml()` to prevent build-time XSS injection. Any raw HTML block in `docs/{zh-cn,en-us}/**` will render as escaped literal tags on the live website instead of HTML elements, and `tests/test_docs_and_mcp.py` will fail CI.

Use standard GitHub Flavored Markdown constructs instead:

- **Callouts**: GitHub-style blockquotes (`> [!NOTE]`, `> [!TIP]`, `> [!IMPORTANT]`, `> [!WARNING]`, `> [!CAUTION]`). Do not nest or stack consecutive alert blocks without intervening text.
- **Tables & code**: Pipe tables and fenced code blocks with explicit language identifiers (`json`, `powershell`, `python`, `text`).
- **Links**: Standard relative Markdown links (`[Architecture](architecture.md)` or `[Interface & Task Schema](../protocol/interface-schema.md)`). `build.mjs` automatically rewrites inter-doc `.md` links to clean `/docs/.../` or `/en/docs/.../` trailing-slash URLs (preserving `#anchor` fragments) and rewrites repo-root file links (such as `../../../LICENSE`) to GitHub `blob/main/` URLs.
- **Root README exception**: Only root `README.md` and `README.en.md` (which are rendered on GitHub rather than compiled as doc articles by `build.mjs`) use HTML `<details>` blocks for collapsible screenshot galleries.

## Screenshot Conventions (`docs/images/`)

- Store all documentation images once in `docs/images/` using lowercase kebab-case PNG filenames (for example, `fishing-coastal.png`, `crop-workbench.png`, `settings-appearance.png`). Pages with five or more figures get their own subdirectory `docs/images/<feature>/`, where filenames may drop the feature prefix (for example, `docs/images/tree-chopping/legend.png`). Exception: diagrams with text baked into the image (legend, route layout, wrong-layout examples) must ship one file per language, unsuffixed for Chinese and `-en` for English (for example, `tree-chopping/legend.png` and `tree-chopping/legend-en.png`), since a Chinese-labelled diagram cannot serve English readers.
- Reference images with exact relative paths from the current Markdown file:
  - From `docs/{zh-cn,en-us}/README.md`: `../images/<name>.png`
  - From `docs/{zh-cn,en-us}/manual/*.md`: `../../images/<name>.png`
  - From `docs/{zh-cn,en-us}/manual/features/*.md`: `../../../images/<name>.png`
- Always provide descriptive alt text (`![Coastal patrol fishing interface](../../../images/fishing-coastal.png)`). `build.mjs` rewrites `docs/images/<name>.png` to `/assets/<name>.png`, wraps standalone images in lightbox-zoomable `<figure>` captions, and applies subtle dark-mode eye-comfort dimming to light screenshots (`overview-dark.png` is automatically excluded).
- Mask or crop out player UIDs (bottom-right corner of the game viewport) and personal chat names before committing any capture.

## Writing Style & Encoding Rules

- **Encoding & line endings**: Save every Markdown and JSON file as **UTF-8 without BOM** using **LF (`\n`)** line endings only.
- **Punctuation & typography**:
  - Do not use em-dashes in prose in either Chinese or English; use commas, colons, periods, or parentheses instead.
  - Use straight ASCII quotes (`"` and `'`) in English files rather than curly quotes.
  - Do not put emojis in headings or bullet prefixes inside `docs/zh-cn/**` or `docs/en-us/**`.
  - In Chinese UI guides, wrap button and menu paths in corner brackets (`「设置 -> 通用」`) and wrap keys, config identifiers, CLI flags, and file paths in inline backticks.
- **Direct technical prose**: State facts, defaults, exact option keys, and troubleshooting steps directly. Cut throat-clearing intros (such as `"It is worth noting that..."`), marketing buzzwords, negative parallelisms (`"It is not X, it is Y"`), and chatbot sign-offs. Never document unmerged draft PRs as shipped features.

## Automated Validation (`tests/test_docs_and_mcp.py`)

Before committing documentation edits, run:

```powershell
uv run --frozen pytest tests/test_docs_and_mcp.py -v
```

`tests/test_docs_and_mcp.py` verifies:

1. `docs/nav.json` parses cleanly, every listed `file` exists under both `docs/zh-cn/` and `docs/en-us/`, and no unlisted orphan `.md` files exist in either locale directory.
2. Every relative link and image path across `README.md`, `README.en.md`, `ai/README.md`, and `docs/**/*.md` (outside fenced code blocks and inline code spans) points to an existing file, and every `#anchor` fragment matches a real heading slug computed with GitHub/website rules.
3. Inline backticked source file and repository directory paths across `README.md`, `README.en.md`, `AGENTS.md`, `DESIGN.md`, `ai/README.md`, and `docs/**/*.md` resolve to existing files or directories (excluding allowlisted tutorial placeholders), and the deprecated `ai/mcp_server.py` shim is not documented as an active entry point.
4. Every file under `docs/{zh-cn,en-us}/**/*.md` is UTF-8 without BOM and free of raw HTML block tags.
5. `src/obsyc/mcp/`'s `read_manual` tool resolves chapters across `docs/zh-cn/manual/` by slug, page title, and `## ` section heading, and preserves its `docs/manual.md` single-file fallback.
