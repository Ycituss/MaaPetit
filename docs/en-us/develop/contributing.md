# Contributing & PR Guide

Contributions for bug fixes, game patch updates, UI fixes, and bilingual docs are welcome. Before proposing or implementing new features, check the [Permanent Non-Goals Statement](non-goals.md) to make sure your change does not cross project boundaries. Focused pull requests tested in-game get reviewed much faster.

## Claim Issues Early to Avoid Duplicate Work

Before starting implementation, please coordinate briefly so multiple contributors do not end up fixing the same issue in parallel:

1. **Check existing work**: Review the target issue comments and open PRs first to make sure nobody is already working on it.
2. **Leave a claim comment or open a Draft PR**: If the issue is unclaimed, comment on the issue to claim it (maintainers will help set the Assignee when possible) or open a **Draft PR** linked to the issue as a placeholder. For new features without an issue, please open an issue or Draft PR outlining your approach first.
3. **Release if you step away**: If you no longer have time to finish, leave a quick note on the issue so another contributor can pick it up.

## Fork & Branch Workflow

1. Fork `architect9331/Obsyc` and create a focused topic branch off `main` (for example, `fix/fishing-bite-roi` or `docs/hdr-troubleshooting`).
2. Keep each pull request scoped to **one logical change**. Do not bundle unrelated formatting sweeps, dependency bumps, or opportunistic refactors into a feature or bug-fix PR.
3. Never commit personal AI editor instructions or workspace scratch files (`AGENTS.override.md`, `AGENTS.local.md`, `CLAUDE*.md`, `GEMINI*.md`, `SKILL.md`, `.claude/`, `.cursor/`, `.codex/`, `.mcp.json`, `.build/`, `artifacts/`). `scripts/release.py` explicitly excludes local helper patterns; root `AGENTS.md` is the repository's shared public development guide, and `ai/` is reserved solely for Obsyc's shipped user setup MCP server.

## Version, Lockfile & Localization Rules

- **Do not bump release tags or edit `CHANGELOG.md` directly in feature PRs**: Leave `interface.json` `version`, release tags, and `CHANGELOG.md` untouched in ordinary pull requests to avoid single-line merge conflicts across parallel PRs. Instead, add a standalone fragment file under `changelog.d/<short-slug>.<feat|opt|fix|refactor|docs>.md` (internal refactors may use `.refactor.md` for changelog attribution; pure test or CI/template tweaks do not need one) containing one or more single-level `- ` bullets ending with `@your-github-id` (no markdown headings inside the file; see `changelog.d/README.md`). Automated `workflow_dispatch` release runs assemble fragments into `CHANGELOG.md`, clean up consumed files, and handle version bumping and tag creation.
- **Three-file client version parity**: Whenever client versions are updated, `client/package.json`, `client/src-tauri/Cargo.toml`, and `client/src-tauri/tauri.conf.json` must match identically (`python scripts/release.py check` enforces this).
- **Zero unnecessary runtime bloat**: Do not add heavyweight Python packages (`onnxruntime`, `torch`, `pillow`, etc.) to `[project].dependencies` without maintainer discussion (dev/release-only tooling belongs in `[dependency-groups]`). Use `agent/ort_ctypes.py` against ObsycFramework's bundled `onnxruntime_obs.dll` and OpenCV/NumPy primitives already locked in `pyproject.toml` / `uv.lock`. If a dependency or OCR model change is approved, update `pyproject.toml`, `uv.lock`, `.python-version` / `build/runtime.lock.json`, `build/resource-models.lock.json`, and `THIRD_PARTY_NOTICES.md` in the same commit.
- **Bilingual parity**:
  - Any new or modified task/option label in `tasks/*.json` or `options/*.json` must update both `resource/i18n/zh_cn.json` and `resource/i18n/en_us.json`.
  - Any documentation change under `docs/zh-cn/` must be mirrored at the matching path under `docs/en-us/` (see [Documentation Guidelines](documentation-guidelines.md)).

## Pre-PR Verification & In-Game Testing

Run all applicable automated checks locally before opening your pull request. Section 5 of [`AGENTS.md`](../../../AGENTS.md) in the repository root lists them by what you changed:

```powershell
# Always run manifest, hash, i18n, docs, and unit tests
uv run --frozen python scripts/release.py check
uv run --frozen ty check
uv run --frozen pytest

# Run when modifying client/src/ (attach screenshots of the built UI in the PR)
cd client && pnpm install --frozen-lockfile && pnpm test && pnpm run build

# Run when modifying client/src-tauri/
cargo clippy --manifest-path client/src-tauri/Cargo.toml --workspace --all-targets --locked -- -D warnings
cargo test --manifest-path client/src-tauri/Cargo.toml --workspace --locked
```

Whenever a PR touches `client/src/` frontend code, you must attach screenshots of the built UI in the PR description, in the light and the dark theme. If nothing visible changed, write `no-ui-change: <reason>` on a line of its own instead.

### Mandatory In-Game Verification

Unit tests and runtime import checks confirm code structure and offline vision math, **not** live game behavior. Changes touching `agent/`, `resource/pipeline/`, `resource/image/`, `tasks/`, `options/`, or `client/src-tauri/crates/system/hdr/` must be tested against a live Petit Planet client on Windows.

In your PR description, state clearly:

1. **What changed** and why.
2. **Automated checks executed** (exact commands passed).
3. **In-game verification performed** (resolution and `GameDisplayProfile` such as `1920x1080` `Windowed16x9` or `Fullscreen16x10`, HDR mode `auto`/`force`/`off` if capture-related, and edge cases tested).
4. **Unexecuted checks**: if you could not test a specific resolution, HDR monitor setup, or hardware path, mark it explicitly as not executed rather than assuming it works.

## Licensing & Attribution

By submitting a pull request, you agree to license your code contributions under **GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)**, matching root `LICENSE`.

- Obsyc is free, open-source software; commercial reselling or paid bundling is strictly prohibited.
- Do not copy code or binary models from incompatible licenses. Third-party assets, templates, or models with permissive or LGPL terms must be documented in `THIRD_PARTY_NOTICES.md` and `licenses/`.
- Redact player UIDs and personal account identifiers from all committed test fixtures and documentation screenshots.

## Developer Community

- **Developer & contributor QQ group**: `1136899996` (architecture discussion, vision model coordination, and PR reviews).
- **Player feedback QQ groups**: Group 1 `1131051992`, Group 2 `1139251633`, Group 3 `1129074063`, Group 4 `1140330401`, Group 5 `633120135`.
- **Issue tracker**: [GitHub Issues](https://github.com/Ycituss/Obsyc/issues).
