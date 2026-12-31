# Testing, CI & Release

CI selects checks by changed paths. Release packaging starts separately via `workflow_dispatch` on `main` or `release/*`.

## Test Scope and Organization

- **Prioritize high-risk behavior.** Check backward compatibility for `interface.json` and local configuration, MCP protocol compliance, UID masking in screenshots, and boundary values for pure algorithms and mathematical conversions. For a bug fix, reproduce the original failure with a minimal case and verify that it fails before the fix and passes afterward.
- **Assert observable outcomes.** Avoid testing private `_helper` functions, internal fields, static copy, or styles solely to increase coverage. For example, check that the pixels in the UID area of the exported screenshot are black. Mock external dependencies only as needed and avoid mocking chains of internal calls. Assert call order only when the protocol requires it.
- **Group cases by domain.** Extend an existing domain test file first. Avoid creating a small file for every PR. Combine cases that differ only in inputs and expected values with `pytest.mark.parametrize` or `it.each`. When adding a distinct domain or when a file grows unwieldy, split tests along clear domain boundaries.

## Local Verification Commands

### 1. Manifest, Lockfile & Syntax Gate

Run from the repository root with Python `3.11+`:

```powershell
uv run --frozen python scripts/release.py check
```

`verify_source()` validates all of the following in a couple of seconds:

- `uv.lock` is in sync with `pyproject.toml` (`uv lock --check --offline --no-cache`).
- `client/package.json`, `client/src-tauri/tauri.conf.json`, and `client/src-tauri/Cargo.toml` share the exact same client version string.
- Every OCR file in `build/resource-models.lock.json` (`det.onnx`, `rec.onnx`, `keys.txt`) matches its pinned byte size and SHA-256 hash.
- Every fragment in `interface.json` `import` and every locale dictionary in `interface.json` `languages` exists on disk.
- Every changelog fragment in `changelog.d/` matches `<short-slug>.<feat|opt|fix|refactor|docs>.md` and contains valid single-level `- ` bullet entries.
- Every tracked `.json` file (excluding JSONC `tsconfig*.json`) parses cleanly, every `.py` file passes `compile()`, and no tracked source file reaches GitHub's `100 MiB` limit.

### 2. Python Unit Test Suite (`pytest`)

Sync the locked Python environment with `uv` (automatically provisions CPython `3.12.10` and all pinned runtime + dev/test packages from `uv.lock`) and run `pytest`:

```powershell
uv run --frozen ty check
uv run --frozen pytest
```

Key test modules under `tests/`:

- `test_docs_and_mcp.py`: checks `docs/nav.json` schema, 1:1 `docs/zh-cn/` and `docs/en-us/` file parity, all relative Markdown links/images and GitHub-slug `#anchor` targets, UTF-8 without BOM, absence of raw HTML block tags in `docs/{zh-cn,en-us}/**`, and `src/obsyc/mcp/` `read_manual` multi-file and single-file fallback paths.
- `test_i18n_integrity.py`: checks translation key parity across `interface.json`, `tasks/*.json`, `options/*.json`, and `resource/i18n/*.json`; the community-maintained `vi_vn.json` and client locale files `client/src/i18n/locales/vi-VN.ts` and `client/src/i18n/locales/notifications/vi-VN.ts` are exempt from strict key parity and only checked for orphan keys, placeholders, and stray Chinese text.
- `test_coastal_ai.py`, `test_fishing_and_gold.py`, `test_fishing_hardening.py`, `test_fishing_pr_nav_enhancements.py`, `test_fishing_stats.py`: tests `ort_ctypes` v2 session safety, golden-rim targeting, `M`-map coastal return, smooth 180-degree turns, and radiant catch dialogue parsing.
- `test_cooking_vision.py`, `test_safe_eat_precheck.py`, `test_eat_and_popups.py`, `test_pickup_filter.py`, `test_resident_assist.py`, `test_rhythm_vision.py`: tests purple/gold ingredient protection, unobstructed `Z` food precheck, pickup filters, and Resident Assist vision logic.
- `test_assist_stories.py`: what Resident Assist does, as the player sees it: what is on the screen, and what is pressed when. The whole assist is played a made-up game (`tests/assist_stories/`), so these tests change with what it does and not with how it is written. When you change it and mean to leave what it does as it is, `uv run --frozen python -m tests.assist_stories --against upstream/main` plays 3,000 more stories to your version and to the one before and shows where they first go apart. `test_assist_kinds.py` keeps its kinds of help apart from each other and says what one more has forgotten.
- `test_rhythm_dsp.py`, `test_rhythm_audio.py`, `test_rhythm_audio_runtime.py`, `test_rhythm_charts.py`, `test_rhythm_chart_tracker.py`, `test_rhythm_song_card.py`: tests the NumPy DSP against stored SciPy reference outputs, the audio templates, streaming detection and round splitting, audio sessions on a fake capture (pre-roll, silence for lost audio, detector thread shutdown) without an audio device, the shipped chart library with its model, format checks and the debug UI's chart I/O, chart locking, tempo groups and grid fitting on simulated LISTEN bars, and reading the song card's title and level.
- `test_display_profiles.py`, `test_hdr_controller_compat.py`, `test_config_and_window.py`, `test_daily_clock.py`, `test_release_cache.py`, `test_telemetry.py`: tests `16:9` / `16:10` viewport normalization, `custom+hwnd` HDR compatibility, release client cache validation, and telemetry redaction.
- `test_game_audio.py`: tests the shared game audio capture without opening an audio device: resampling, the block timeline and cursors, plus WASAPI call order and reference counts through fake COM objects (the COM tests run on Windows only).

### 3. Frontend & Rust Client Checks

```powershell
# TypeScript typecheck + Vite production bundle (client/dist)
Push-Location client
pnpm install --frozen-lockfile
pnpm test
pnpm run build
Pop-Location

# Rust compile check & unit tests (including cross-platform crates/system/hdr/src/ math tests)
Push-Location client/src-tauri
cargo check --locked
cargo test --locked
Pop-Location
```

`pnpm test` first checks the types of the handbook and cooking tests (those listed in `client/tests/tsconfig.json`; the others are not checked yet), then runs tests matching `tests/**/*.test.ts` as configured in `client/vitest.config.ts`. To run one file, use `pnpm vitest run tests/<file>`. CI runs tests and builds in `client-checks`, and runs `uv run --frozen ty check` and pytest in `python-checks`. On every change `preflight` runs `test_ci_filters.py` and `test_framework_docs.py`: when a file changes that the code or the tests of a language read, its checks have to run, and the names in the framework docs have to be in the code. For docs changes, `preflight` also runs `test_docs_and_mcp.py` to check navigation, links and heading anchors in both languages.

### Island timeline and Windows baseline

Diagnostics are off by default. Set `$env:OBSYC_ISLAND_DIAGNOSTICS = '1'` before launching the desktop host. After exiting, run `Remove-Item Env:OBSYC_ISLAND_DIAGNOSTICS` and restart to disable. The timeline in `debug/island-timeline.jsonl` under the data directory is overwritten on startup, rotates at 4 MiB and keeps one backup. The 1024-entry queue drops samples instead of waiting on disk. Analyze it locally and check redaction before sharing. Run `uv run --no-project python scripts/island_baseline.py --timeline debug/island-timeline.jsonl --source island` with the actual path, or use `--source stats` for the statistics page.

Same-machine UTC microseconds are joined by process-local anonymous session and revision. `recognition` starts catch recognition (including any dialogue wait), `confirmed` marks confirmation, `written` follows successful persistence, `sent` precedes serialization, `receive` marks Rust ingestion, `commit` marks React layout commit and `frame` is the next animation callback, not proof of GPU presentation. Only matched stages contribute; missing stages are `null`. Negative deltas are invalid. Check clock adjustments, drops and truncation separately. `host.duplicate` includes stale events; `host.gap` includes a first revision above 1. `recovery` includes fallback polls and `read` counts logical refreshes, not file opens. Hidden windows, selection changes or coalescing may account for missing commits; these are not necessarily transport losses.

Build the native replay executable from the repository root. It uses a temporary ledger without connecting to the game. Use a fresh output directory per run. The Win32 replay checks final, duplicate and out-of-order events, hiding and reopening, read counts, draw counts and single-process samples. Use `--ledger-only` to skip the popup. Native replay does not produce a React timeline.

```powershell
uv sync --frozen
cargo build --manifest-path client/src-tauri/Cargo.toml --release --locked --example island_baseline --features island-replay
$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { "client/src-tauri/target" }
$exe = Join-Path $target 'release/examples/island_baseline.exe'
uv run --frozen --with psutil==7.2.2 --with pywin32==312 python scripts/island_baseline.py --exe $exe --seconds 8 --repeat 3 --out .build/island-rust
uv run --frozen --with psutil==7.2.2 --with pywin32==312 python scripts/island_baseline.py --exe $exe --ledger-only --seconds 8 --repeat 3 --out .build/island-ledger
```

## GitHub Actions Workflows (`.github/workflows/`)

| Workflow File | Trigger | Runner(s) | Purpose |
| --- | --- | --- | --- |
| `ci.yml` | `push` & `pull_request` on `main` | `ubuntu-24.04`, `windows-2022` | Runs `preflight`, path-filtered `python-checks` / `client-checks` / `rust-checks`, and aggregates them into the single required `CI Gate` check |
| `antispam-guard.yml` | `issue_comment` or `pull_request_review_comment` created or edited | `ubuntu-24.04` | Checks and removes malicious comments |
| `build-linux.yml` | `workflow_call` or `workflow_dispatch` | `ubuntu-24.04` | Builds a portable `.tar.gz`; attaches it to the GitHub Release with `release_tag`, otherwise keeps it as a workflow artifact |
| `pr-frontend-screenshot.yml` | `pull_request` on `main` (including body edits & labels) | `ubuntu-24.04` | Runs `.github/scripts/pr_frontend_screenshot_check.py` with read-only permissions to verify non-draft PRs touching `client/src/` or `client/index.html` include UI screenshots in the PR description (excludes test-only files; supports `no-ui-change: <reason>` or the `no-screenshot-needed` label) |
| `tracking-issue-sync.yml` | `issues` events, `push` on `main`, or `workflow_dispatch` | `ubuntu-24.04` | Runs `.github/scripts/tracking_issue_sync.py` to keep tracking issue checklists and native sub-issues synchronized without `pull_request_target` |
| `issue-triage-commands.yml` | `issue_comment` created on non-PR issues | `ubuntu-24.04` | Handles `/close` and `/reopen` triage commands from allowlisted maintainers on issues |
| `build-windows.yml` | `workflow_dispatch` on `main` or `release/*` | `ubuntu-24.04`, `windows-2022` | Finalizes `CHANGELOG.md` & versions (`prepare`), builds Windows x64 packages (`build`), creates tag/delta patches/GitHub Release (`publish`), and calls Linux packaging and conditional mirror sync |
| `sync-update-mirrors.yml` | `workflow_call` or `workflow_dispatch` | `ubuntu-24.04` | Uploads full zip, `.patch.zip` files, checksums, and `releases.json` to SourceForge when `sourceforge_project` is configured |
| `mirrorchyan_release.yml` | `workflow_dispatch` (triggered by `publish`) | `ubuntu-24.04` | Uploads `Obsyc-v*-win-x86_64.zip` to MirrorChyan (`rid: Obsyc`) on `architect9331/Obsyc` |
| `mirrorchyan_release_note.yml` | Automatically on release edits (`release: edited`) or via `workflow_dispatch` (by `publish` or manually) | `ubuntu-24.04` | Syncs release notes for the published tag to MirrorChyan |

## Release Automation & `CHANGELOG.md`

Once publication is confirmed, `publish` invokes `gh workflow run` twice with the same tag to dispatch the MirrorChyan package and release-note workflows. The downstream `linux` job automatically calls `build-linux.yml` to attach the Linux `.tar.gz` built from the prepared commit. The `mirrors` job automatically calls `sync-update-mirrors.yml` only when `prepare` detects a configured `sourceforge_project`.

Ordinary commits and pull requests run CI but never build release installers. During day-to-day development, record user-facing changes as individual fragment files under `changelog.d/` (existing entries under `## [待发布]` in `CHANGELOG.md` remain supported and are merged automatically).

When ready to cut a release on `main` or a stabilization `release/*` branch (so `main` can continue accepting feature PRs during beta soak testing), trigger `Build Windows x64`:

```powershell
gh workflow run build-windows.yml --ref main
# Optional: cut or promote a stable release on a dedicated release/* branch
gh workflow run build-windows.yml --ref release/0.2.5 -f version=0.2.5
```

### How `scripts/publish_release.py` Manages Versions

1. **No-op guard**: If `changelog.d/` has no fragments, `CHANGELOG.md` has no entries under `## [待发布]`, and the top versioned heading is already published on GitHub Releases, `prepare` sets `should_build=false` and skips compilation.
2. **Fragment assembly & automatic version bump**: When `changelog.d/` fragments or `## [待发布]` entries exist, `prepare` merges them by category into `CHANGELOG.md` (inserting a new `## [<version>] - YYYY-MM-DD` section above the latest published version when needed), deletes consumed fragments, increments the patch version in `interface.json` (for example `0.9.5` -> `0.9.6`), bumps the three client version files (`client/package.json`, `client/src-tauri/Cargo.toml`, `client/src-tauri/tauri.conf.json`) if `client/` or compile-time embedded manifests changed since the latest published ancestor tag, and commits and pushes to the active release branch (`main` or `release/*`).
3. **Beta-to-stable promotion rollup**: When targeting a stable version (such as `-f version=0.2.5`, without a `-beta`/`-rc` suffix) and `CHANGELOG.md` starts with contiguous prerelease sections for that version (such as `0.2.5-beta.2` and `0.2.5-beta.1`), `prepare` automatically rolls up those prerelease sections together with any new pending fragments into the new `## [0.2.5]` section (preserving historical beta sections below), enabling one-click promotion even with zero new fragments.
4. **Retry merging**: If a previous run finalized a version heading on the release branch but failed during compilation or upload, the next run merges any new `changelog.d/` fragments or `## [待发布]` bullets by category into that unpublished version heading instead of creating duplicate version numbers.
5. **Major/minor releases**: Either rename the top `CHANGELOG.md` heading to `## [0.10.0]` beforehand or pass `-f version=minor` / `-f version=0.10.0` to `workflow_dispatch`.
6. **Tagging & integrity verification**: After `build` succeeds on `windows-2022`, `publish` creates tag `v{version}` pointing to the exact prepared commit SHA, rewrites relative `docs/...` links in release notes to GitHub blob URLs, uploads all archives and SHA-256 manifests, verifies remote asset hashes on GitHub, and marks the release as a pre-release.
7. **Failure safety**: If `publish` fails midway, the incomplete GitHub Release stays in **draft** state. You can re-run the failed `publish` job on the same workflow run to resume uploading from the identical commit. If an existing tag or draft belongs to a different commit SHA, `publish` halts rather than moving tags or mixing artifacts across commits.
8. **Keeping what this version saves**: `prepare` runs `scripts/saved_files.py`, which copies whatever is written in a new way since the last release from the shared cases into `tests/fixtures/saved/v<version>/`. Players have such files from then on, and the tests of every later version have to read them with nothing lost. The folder is only ever added to: CI reports a changed file of an earlier release. For a release without the workflow, run `python scripts/saved_files.py v<version>` by hand and commit it with the version numbers.

## Incremental Delta Updates (`scripts/incremental.py`)

During `publish`, `scripts/incremental.py` hashes every individual file inside `Obsyc-v{version}-win-x86_64.zip` and emits:

- `Obsyc-v{version}-update.json`: per-file SHA-256 manifest retaining file inventories for the **10 most recent baseline versions** (bootstrapped from the previous version's full runtime zip on first adoption, then chained forward from the prior manifest).
- `Obsyc-v{target}-from-v{base}.patch.zip`: direct delta archive from each retained baseline version to `{target}`. If a delta archive is greater than or equal to the full runtime zip in size, only the full zip is published.
- `Obsyc-v{version}-SHA256SUMS.txt`: covers the full runtime zip, source zip, `update.json` manifest, and every `.patch.zip` file.

On the user's machine, the desktop updater matches its local `interface.json` version against available `.patch.zip` entries, verifies local baseline file hashes, changed files, and deletion lists before applying, backs up replaced paths for atomic rollback on error, preserves `config/` and user account state, and writes the new project version last. If baseline verification fails or no direct patch applies, the updater automatically downloads the full runtime zip. Legacy clients continue downloading the full Windows zip until upgraded once.

## Update Mirrors & Dynamic Speed Switching

Mirror configuration lives in `build/update-mirrors.json` (embedded into the Rust client at compile time and read by release scripts):

```json
{
  "repository": "architect9331/Obsyc",
  "github_proxies": [],
  "sourceforge_project": null
}
```

### Client Download Racing & Failover Rules

- **Pre-download probe**: For update packages larger than `1 MiB` with a published SHA-256 digest, the client races GitHub and configured GH-Proxy nodes concurrently before starting the full download, reading at most `512 KiB` per mirror with a `6-second` timeout. A GH-Proxy node wins if it measures **at least 20% faster** than GitHub. GitHub requests honor the user's system/configured network proxy; mirror nodes connect directly. (GitHub PAT tokens, if configured, are sent **only** to the GitHub API.)
- **Mid-download re-evaluation**: Every `15 seconds` during download, the client checks transfer throughput. It switches mirrors mid-flight only if the candidate mirror measured **at least 50% faster** and, after accounting for re-downloading already transferred bytes, is projected to save **at least 25% of remaining time**.
- **Unmeasured & stalled fallbacks**: Unmeasured fallback mirrors trigger a switch if throughput stays below `8 KiB/s` continuously for `30 seconds` while total progress is under `25%`. Connection timeouts, `20 seconds` with zero data, file-size mismatches, or final SHA-256 mismatches also trigger immediate failover to the next mirror.
- **SourceForge final fallback**: SourceForge never participates in pre-download speed races; it serves as the last-resort binary fallback, while version metadata queries try configured endpoints sequentially.

### Configuring SourceForge Mirror Sync

When `build/update-mirrors.json` sets `"sourceforge_project"` to a non-null project slug, `sync-update-mirrors.yml` runs `scripts/sync_update_mirrors.py sourceforge` over SSH to mirror the full runtime zip, delta `.patch.zip` files, and checksums, writing root `releases.json` only after every binary asset upload succeeds (source archives and per-file `update.json` manifests stay on GitHub):

1. Create the SourceForge project, register an upload SSH public key, and configure repository variable `SOURCEFORGE_USERNAME` plus secrets `SOURCEFORGE_SSH_KEY` and `SOURCEFORGE_KNOWN_HOSTS` (verified against official `frs.sourceforge.net` host key fingerprints).
2. Before shipping a client with `"sourceforge_project"` enabled, seed the current release manually with `python scripts/sync_update_mirrors.py sourceforge --tag v{version}` and verify public `releases.json` and asset downloads.
3. If mirror upload fails after a GitHub Release succeeds, re-run `Sync update mirrors` independently without rebuilding binaries. Older historical folders on SourceForge can be pruned as needed while keeping the current version directory and root `releases.json`.

### Windows native island comparison

Windows uses native Rust business and debug islands. Repeated Direct2D failures degrade to a read-only GDI summary. Capture protection failures hide the popup.

Alternate ledger-only and native window runs with a shared synthetic clock and check four metrics at each visible checkpoint. Startup and recovery include IPC and do not measure presentation latency. Measure idle wakeups separately using ETW.

```powershell
uv run --frozen --with psutil==7.2.2 --with pywin32==312 python scripts/island_baseline.py --exe $exe --compare --seconds 8 --repeat 3 --out .build/island-compare
```

Each run stores the Windows version, per-phase process samples and `ledger_checks` in `samples.json`. `cpu_core_pct` uses one CPU core as 100% and `switches_per_s` counts context switches per second. The output root contains `summary.json` with results across runs by mode. Ledger-only runs report ledger checks only. Use `--timeline` to analyze existing timelines without replay.
