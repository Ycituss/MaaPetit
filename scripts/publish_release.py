"""Publish verified build artifacts as a GitHub prerelease using only stdlib and gh."""
from __future__ import annotations

import argparse
from collections.abc import Collection
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import tomllib
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from changelog_fragments import CANONICAL_HEADINGS, FRAGMENTS_DIR, collect_fragments
from incremental import HISTORY_LIMIT, archive_files, build_updates, parse_semver_key, validate_snapshot
from release import CLIENT_EMBEDDED_INPUTS, expected_client_version, re_version, verify_source
import saved_files

ROOT = Path(__file__).resolve().parents[1]
BEIJING_TZ = timezone(timedelta(hours=8))
VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?")
SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
RELEASE_BRANCH_RE = re.compile(r"^refs/heads/(release/[0-9A-Za-z._/-]+)$")
SECTION_RE = re.compile(
    r"^## \[([^\]]+)\](?:[ \t]*-[ \t]*([^\n]*))?[ \t]*\n(.*?)(?=^## \[|\Z)",
    re.MULTILINE | re.DOTALL,
)
UNRELEASED_HEADERS = {"待发布", "unreleased"}
RELEASE_FILES = (
    "CHANGELOG.md",
    "interface.json",
    "client/package.json",
    "client/src-tauri/Cargo.toml",
    "client/src-tauri/Cargo.lock",
)


def _require_str(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected string for {context}, got {type(value).__name__}")
    return value


def api(path: str, method: str = "GET", data=None, *, missing_ok: bool = False):
    request = urllib.request.Request(
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        data=None if data is None else json.dumps(data).encode("utf-8"),
        method=method,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if missing_ok and error.code == 404:
            return None
        raise RuntimeError(f"GitHub {method} {path} failed: HTTP {error.code}") from error


def find_release(tag: str, *, fetch=None):
    # List authenticated releases so interrupted drafts are included as well.
    getter = fetch or api
    page = 1
    while True:
        releases = getter(f"releases?per_page=100&page={page}")
        for release in releases:
            if release["tag_name"] == tag:
                return release
        if len(releases) < 100:
            return None
        page += 1


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def previous_baselines(version: str) -> list[dict[str, Any]]:
    # Bootstrap once from the last full archive. Subsequent releases carry the
    # rolling file manifests (supporting both stable and -beta/-rc prereleases),
    # so CI need not download ten historical runtimes.
    current = parse_semver_key(version)
    if current is None:
        return []
    versions = [
        (key, release)
        for tag, release in published_releases().items()
        if (key := parse_semver_key(tag)) is not None and key < current
    ]
    if not versions:
        return []
    previous = max(versions, key=lambda item: item[0])[1]
    tag = previous["tag_name"]
    prefix = f"Obsyc-{tag}"
    assets = {asset["name"]: asset for asset in previous["assets"]}
    manifest_name = f"{prefix}-update.json"
    name = manifest_name if manifest_name in assets else f"{prefix}-win-x86_64.zip"
    if name not in assets:
        report(f"No runtime baseline for {tag}; publishing a full package and initial file manifest.")
        return []
    folder = ROOT / ".build" / "incremental" / tag
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gh", "release", "download", tag, "--repo", os.environ["GITHUB_REPOSITORY"],
                    "--pattern", name, "--dir", str(folder), "--clobber"], check=True)
    downloaded = folder / name
    if assets[name].get("digest") != f"sha256:{digest(downloaded)}":
        raise ValueError(f"Baseline asset checksum mismatch: {name}")
    if name == manifest_name:
        manifest = json.loads(downloaded.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("version") != tag.removeprefix("v"):
            raise ValueError("Baseline manifest does not match its release")
        snapshots = [validate_snapshot(manifest),
                     *(validate_snapshot(item) for item in manifest.get("baselines", []))]
        unique = {
            item["version"]: (key, item)
            for item in snapshots
            if (key := parse_semver_key(item["version"])) is not None and key < current
        }
        return [
            item
            for _, item in sorted(unique.values(), key=lambda pair: pair[0], reverse=True)
        ][:HISTORY_LIMIT]
    return [{"version": tag.removeprefix("v"), "files": archive_files(downloaded)}]


def add_incremental_packages(version: str, packages: dict[str, str]):
    runtime = ROOT / "artifacts" / f"Obsyc-v{version}-win-x86_64.zip"
    extra = build_updates(runtime, version, previous_baselines(version), ROOT / "artifacts")
    sums = ROOT / "artifacts" / f"Obsyc-v{version}-SHA256SUMS.txt"
    for path in extra:
        packages[path.name] = digest(path)
    sums.write_text("".join(f"{checksum}  {name}\n" for name, checksum in sorted(packages.items())
                            if name != sums.name), encoding="utf-8")
    packages[sums.name] = digest(sums)


def verify_packages(version: str) -> dict[str, str]:
    prefix = f"Obsyc-v{version}"
    names = [f"{prefix}-win-x86_64.zip", f"{prefix}-source.zip"]
    sums = ROOT / "artifacts" / f"{prefix}-SHA256SUMS.txt"
    entries: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError("Invalid or duplicate SHA256SUMS entry")
        sha_hex, _, filename = line.partition("  ")
        if filename in entries:
            raise ValueError("Invalid or duplicate SHA256SUMS entry")
        entries[filename] = sha_hex
    optional = f"{prefix}-win-x86_64-setup.exe"
    if not set(names).issubset(entries) or not set(entries).issubset({*names, optional}):
        raise ValueError("SHA256SUMS must contain runtime/source archives and only the optional NSIS installer")
    for name in entries:
        if digest(ROOT / "artifacts" / name) != entries[name]:
            raise ValueError(f"Package checksum mismatch: {name}")
    entries[sums.name] = digest(sums)
    return entries


def ensure_tag(tag: str, sha: str):
    reference = api(f"git/ref/tags/{tag}", missing_ok=True)
    if reference is None:
        api("git/refs", "POST", {"ref": f"refs/tags/{tag}", "sha": sha})
        return
    target = reference["object"]
    while target["type"] == "tag":
        target = api(f"git/tags/{target['sha']}")["object"]
    if target["type"] != "commit" or target["sha"] != sha:
        raise ValueError(f"Existing tag {tag} does not point to this build; refusing to move it")


def report(message: str):
    print(message, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(message + "\n")


DOWNLOAD_SECTION_START = "<!-- OBSYC-DOWNLOAD-TABLE:START -->"
DOWNLOAD_SECTION_END = "<!-- OBSYC-DOWNLOAD-TABLE:END -->"
DOWNLOAD_SECTION_RE = re.compile(
    rf"{re.escape(DOWNLOAD_SECTION_START)}.*?{re.escape(DOWNLOAD_SECTION_END)}",
    re.DOTALL,
)
REFRESH_RETRY_DELAYS = (2.0, 4.0)
TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
TRANSIENT_HTTP_RE = re.compile(r"\bHTTP (429|500|502|503|504)\b")


def _shields_segment(text: str) -> str:
    escaped = text.replace("-", "--").replace("_", "__").replace(" ", "_")
    return urllib.parse.quote(escaped, safe="_.-")


def _badge(label: str, message: str, color: str, logo: str | None = None) -> str:
    encoded_label = _shields_segment(label)
    encoded_message = _shields_segment(message)
    query = f"?logo={urllib.parse.quote(logo, safe='')}&logoColor=white" if logo else ""
    return f"https://img.shields.io/badge/{encoded_label}-{encoded_message}-{color}{query}"


def _download_badge(label: str, message: str, color: str, logo: str | None, url: str) -> str:
    alt = f"{label} {message}"
    return f"[![{alt}]({_badge(label, message, color, logo)})]({url})"


def _pending_badge(label: str, message: str, logo: str | None = None) -> str:
    alt = f"{label} {message}"
    return f"![{alt}]({_badge(label, message, 'lightgrey', logo)})"


def _is_transient_api_error(error: BaseException) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in TRANSIENT_HTTP_CODES
    if isinstance(error, (urllib.error.URLError, TimeoutError)):
        return True
    cause = error.__cause__
    if isinstance(cause, urllib.error.HTTPError) and cause.code in TRANSIENT_HTTP_CODES:
        return True
    return isinstance(error, RuntimeError) and TRANSIENT_HTTP_RE.search(str(error)) is not None


def _api_with_retry(path: str, method: str = "GET", data=None, *, missing_ok: bool = False):
    for attempt in range(len(REFRESH_RETRY_DELAYS) + 1):
        try:
            return api(path, method=method, data=data, missing_ok=missing_ok)
        except Exception as error:
            if attempt >= len(REFRESH_RETRY_DELAYS) or not _is_transient_api_error(error):
                raise
            time.sleep(REFRESH_RETRY_DELAYS[attempt])


def render_download_section(
    version: str,
    tag: str,
    sha: str | None = None,
    *,
    assets: Collection[str] | None = None,
) -> str:
    repo = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{os.environ['GITHUB_REPOSITORY']}"
    doc_ref = urllib.parse.quote(sha or tag, safe="/")
    macos_guide = f"{repo}/blob/{doc_ref}/docs/zh-cn/manual/macos.md"
    dl_base = f"{repo}/releases/download/{urllib.parse.quote(tag, safe='')}/"
    prefix = f"Obsyc-v{version}"

    def dl_url(filename: str) -> str:
        return dl_base + urllib.parse.quote(filename, safe="")

    installer = f"{prefix}-win-x86_64-setup.exe"
    win_zip = f"{prefix}-win-x86_64.zip"
    mac_dmg = f"{prefix}-macos-aarch64.dmg"
    mac_zip = f"{prefix}-macos-aarch64.zip"
    linux_tar = f"{prefix}-linux-x86_64.tar.gz"

    if assets is None:
        # Backward compatibility for callers that do not pass an explicit asset list:
        # only assume the always-built Windows portable archive, never optional/async installers.
        has_installer = False
        has_win_zip = True
        has_mac_dmg = False
        has_mac_zip = False
        has_linux_tar = False
    else:
        has_installer = installer in assets
        has_win_zip = win_zip in assets
        has_mac_dmg = mac_dmg in assets
        has_mac_zip = mac_zip in assets
        has_linux_tar = linux_tar in assets

    win_badges: list[str] = []
    if has_installer:
        win_badges.append(_download_badge("Setup", "x64", "1f6feb", None, dl_url(installer)))
    if has_win_zip:
        win_badges.append(_download_badge("Portable", "x64", "56b4d3", None, dl_url(win_zip)))
    if not win_badges:
        win_badges.append(_pending_badge("x64", "待上传"))

    if has_installer and has_win_zip:
        win_note = "推荐安装包（支持后台静默更新）；便携包解压即用"
    elif has_installer:
        win_note = "推荐安装包（支持后台静默更新）"
    elif has_win_zip:
        win_note = "便携包，完整解压到独立文件夹运行"
    else:
        win_note = "待上传"

    mac_badges: list[str] = []
    if has_mac_dmg:
        mac_badges.append(_download_badge("DMG", "Apple Silicon", "000000", "apple", dl_url(mac_dmg)))
    if has_mac_zip:
        mac_badges.append(_download_badge("ZIP", "Apple Silicon", "2ea043", "apple", dl_url(mac_zip)))
    if not mac_badges:
        mac_badges.append(_pending_badge("Apple Silicon", "待上传", "apple"))
    mac_note = f"仅 Apple Silicon，DMG 拖入应用程序目录（[macOS 指南]({macos_guide})）"

    linux_badges: list[str] = []
    if has_linux_tar:
        linux_badges.append(_download_badge("Tar.gz", "x64", "e95420", "linux", dl_url(linux_tar)))
    if not linux_badges:
        linux_badges.append(_pending_badge("x64", "待上传", "linux"))
    linux_note = "便携包，解压后运行 `./Obsyc.sh`"

    lines = [
        DOWNLOAD_SECTION_START,
        "### 下载指引",
        "",
        "| 系统 | 下载 | 说明 |",
        "| --- | --- | --- |",
        f"| Windows | {'<br>'.join(win_badges)} | {win_note} |",
        f"| macOS | {'<br>'.join(mac_badges)} | {mac_note} |",
        f"| Linux | {'<br>'.join(linux_badges)} | {linux_note} |",
        "",
        "> 底部附件中 `*.patch.zip`、`*-update.json` 仅供软件内自动更新使用，请勿手动下载。",
        "",
        DOWNLOAD_SECTION_END,
    ]
    return "\n".join(lines)


def release_notes(version: str, tag: str, sha: str, *, assets: Collection[str] | None = None) -> str:
    changelog = ROOT / "CHANGELOG.md"
    if not changelog.is_file():
        return _require_str(
            api("releases/generate-notes", "POST", {
                "tag_name": tag, "target_commitish": sha,
            })["body"],
            "GitHub generated release notes body",
        )
    match = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## |\Z)",
        changelog.read_text(encoding="utf-8-sig"), re.MULTILINE | re.DOTALL,
    )
    if match is None or not match[1].strip():
        raise ValueError(f"CHANGELOG.md has no release notes for {version}")
    # Relative links in repository documentation need a commit URL on Releases.
    body = match[1].strip()
    repo = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{os.environ['GITHUB_REPOSITORY']}"
    base = f"{repo}/blob/{sha}/"
    body = re.sub(r"(\]\()(docs/[^)]+)(\))", lambda m: m[1] + base + m[2] + m[3], body)
    download_notice = render_download_section(version, tag, sha, assets=assets)
    return f"{download_notice}\n\n{body}"


def refresh_release_notes(tag: str) -> bool:
    """Refresh the OS download badge table on an existing GitHub Release from its uploaded assets."""
    release = _api_with_retry(f"releases/tags/{urllib.parse.quote(tag, safe='')}", missing_ok=True)
    if release is None:
        release = find_release(tag, fetch=_api_with_retry)
    if release is None:
        raise ValueError(f"Release {tag} not found")
    existing_body = release.get("body") or ""
    if not DOWNLOAD_SECTION_RE.search(existing_body):
        write_outputs(refreshed="false")
        report(f"Release {tag} has no download table markers; leaving its body unchanged.")
        return False
    assets: set[str] = set()
    page = 1
    while True:
        batch = _api_with_retry(f"releases/{release['id']}/assets?per_page=100&page={page}")
        for asset in batch:
            if asset.get("state") == "uploaded" and isinstance(asset.get("name"), str):
                assets.add(asset["name"])
        if len(batch) < 100:
            break
        page += 1
    version = tag.removeprefix("v")
    raw_sha = release.get("target_commitish")
    sha = raw_sha if isinstance(raw_sha, str) and raw_sha else None
    section = render_download_section(version, tag, sha, assets=assets)
    updated_body = DOWNLOAD_SECTION_RE.sub(lambda _: section, existing_body, count=1)
    if updated_body == existing_body:
        write_outputs(refreshed="false")
        report(f"Release {tag} download table is already up to date.")
        return False
    _api_with_retry(f"releases/{release['id']}", "PATCH", {"body": updated_body})
    write_outputs(refreshed="true")
    report(f"Refreshed download table on {tag} ({len(assets)} uploaded asset(s)).")
    return True


def write_outputs(**values: str):
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as stream:
            for key, value in values.items():
                stream.write(f"{key}={value}\n")


def check_actions_branch() -> str:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise ValueError("This publisher must run in GitHub Actions")
    if os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch":
        raise ValueError("Only manual builds may publish releases")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    raw_default_branch = event.get("repository", {}).get("default_branch")
    default_branch = raw_default_branch if isinstance(raw_default_branch, str) and raw_default_branch else "main"
    ref = os.environ.get("GITHUB_REF", "")
    if ref == f"refs/heads/{default_branch}":
        return default_branch
    match = RELEASE_BRANCH_RE.fullmatch(ref)
    if match:
        branch = ref.removeprefix("refs/heads/")
        if ".." not in branch and not branch.endswith("/") and "//" not in branch:
            return branch
    raise ValueError("Only the default branch or release/* branches may publish releases")


def published_releases() -> dict[str, dict[str, Any]]:
    published = {}
    page = 1
    while True:
        releases = api(f"releases?per_page=100&page={page}")
        for release in releases:
            tag = release["tag_name"]
            if not release["draft"] and tag.startswith("v"):
                published[tag.removeprefix("v")] = release
        if len(releases) < 100:
            return published
        page += 1


def latest_published_semver(published: dict[str, dict[str, Any]]) -> str | None:
    candidates = [
        (tuple(map(int, version.split("."))), version)
        for version in published
        if SEMVER_RE.fullmatch(version)
    ]
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def latest_published_ancestor(published: dict[str, dict[str, Any]], target_version: str) -> str | None:
    target_key = parse_semver_key(target_version)
    if target_key is None:
        return None
    candidates = sorted(
        (
            (key, version)
            for version in published
            if (key := parse_semver_key(version)) is not None and key < target_key
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    for _, version in candidates:
        tag_ref = f"refs/tags/v{version}"
        check = subprocess.run(
            ["git", "merge-base", "--is-ancestor", tag_ref, "HEAD"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if check.returncode == 0:
            return version
    return None


def collect_prerelease_notes(
    sections: list[re.Match[str]],
    target_version: str,
    *,
    start_index: int = 0,
) -> tuple[list[str], str]:
    """Roll up contiguous prerelease changelog sections (e.g. 0.2.5-beta.*) for a stable release."""
    if SEMVER_RE.fullmatch(target_version) is None:
        return [], ""
    prefix = f"{target_version}-"
    matched: list[re.Match[str]] = []
    for section in sections[start_index:]:
        if section.group(1).strip().startswith(prefix):
            matched.append(section)
        else:
            break
    if not matched:
        return [], ""
    rolled = ""
    headers: list[str] = []
    for section in reversed(matched):
        headers.append(section.group(1).strip())
        body = section.group(3)
        if has_notes(body):
            rolled = merge_notes(rolled, body) if rolled else merge_notes("", body)
    return headers, rolled


def bump_semver(base: str, rule: str) -> str:
    match = SEMVER_RE.fullmatch(base)
    if match is None:
        raise ValueError(f"Cannot auto-increment non-standard version: {base}")
    major, minor, patch = map(int, match.groups())
    if rule == "major":
        return f"{major + 1}.0.0"
    if rule == "minor":
        return f"{major}.{minor + 1}.0"
    if rule == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unsupported version bump rule: {rule}")


def has_notes(body: str) -> bool:
    return any(
        line.strip() and not line.lstrip().startswith("#")
        for line in body.splitlines()
    )


def merge_notes(existing: str, pending: str) -> str:
    """Append pending notes to an unpublished section, merging same ### categories."""
    def split(body: str) -> tuple[str, dict[str, str]]:
        preamble_lines: list[str] = []
        categories: dict[str, str] = {}
        current_heading: str | None = None
        current_lines: list[str] = []

        def flush() -> None:
            if current_heading is None:
                return
            content = "\n".join(current_lines).strip()
            categories[current_heading] = "\n".join(filter(None, (categories.get(current_heading, ""), content)))

        for line in body.strip("\n").splitlines():
            if line.startswith("### "):
                flush()
                current_heading = line.strip()
                current_lines = []
            elif current_heading is None:
                preamble_lines.append(line)
            else:
                current_lines.append(line)
        flush()
        return "\n".join(preamble_lines).strip(), categories

    def dedupe_lines(existing_text: str, added_text: str) -> str:
        seen: set[str] = set()
        lines: list[str] = []
        for chunk in (existing_text, added_text):
            for raw_line in chunk.splitlines():
                key = raw_line.strip()
                if not key:
                    continue
                if key not in seen:
                    seen.add(key)
                    lines.append(raw_line.rstrip())
        return "\n".join(lines)

    old_preamble, merged = split(existing)
    new_preamble, additions = split(pending)
    for heading, content in additions.items():
        merged[heading] = dedupe_lines(merged.get(heading, ""), content)
    ordered_headings = [
        *[heading for heading in CANONICAL_HEADINGS if heading in merged],
        *[heading for heading in merged if heading not in CANONICAL_HEADINGS],
    ]
    blocks = [text for text in (old_preamble, new_preamble) if text]
    blocks += [
        f"{heading}\n\n{merged[heading]}" if merged[heading] else heading
        for heading in ordered_headings
    ]
    return "\n\n".join(blocks) + "\n\n"


def replace_once(path: Path, old: str, new: str):
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r} in {path}")
    updated = text.replace(old, new, 1).replace("\n", newline)
    path.write_bytes(updated.encode("utf-8"))


CLIENT_CHANGE_PATHS = ("client", *CLIENT_EMBEDDED_INPUTS)


def sync_cargo_workspace_version(target_version: str) -> None:
    if not re_version(target_version):
        raise ValueError(f"Invalid Cargo workspace version: {target_version!r}")

    cargo_toml = ROOT / "client/src-tauri/Cargo.toml"
    manifest = tomllib.loads(cargo_toml.read_text(encoding="utf-8-sig"))
    workspace_pkg = manifest.get("workspace", {}).get("package", {})
    current_ws_ver = _require_str(
        workspace_pkg.get("version") if isinstance(workspace_pkg, dict) else None,
        "client/src-tauri/Cargo.toml [workspace.package].version",
    )
    updated = False
    if current_ws_ver != target_version:
        replace_once(
            cargo_toml,
            f'[workspace.package]\nversion = "{current_ws_ver}"\n',
            f'[workspace.package]\nversion = "{target_version}"\n',
        )
        updated = True

    cargo_lock = ROOT / "client/src-tauri/Cargo.lock"
    lock = tomllib.loads(cargo_lock.read_text(encoding="utf-8-sig"))
    packages = lock.get("package", [])
    if not isinstance(packages, list):
        raise ValueError("client/src-tauri/Cargo.lock must contain a [[package]] array")
    local_packages = [pkg for pkg in packages if isinstance(pkg, dict) and not pkg.get("source")]
    if not local_packages:
        raise ValueError("client/src-tauri/Cargo.lock has no local workspace packages")
    for pkg in local_packages:
        name = _require_str(pkg.get("name"), "client/src-tauri/Cargo.lock package name")
        version = _require_str(pkg.get("version"), f"client/src-tauri/Cargo.lock {name} version")
        if version != target_version:
            replace_once(
                cargo_lock,
                f'[[package]]\nname = "{name}"\nversion = "{version}"\n',
                f'[[package]]\nname = "{name}"\nversion = "{target_version}"\n',
            )
            updated = True

    if updated:
        report(f"Synced Cargo workspace version to {target_version}")


def maybe_bump_client_version(last_published: str | None):
    if not last_published:
        return
    last_tag = f"v{last_published}"
    verify_tag = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{last_tag}"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if verify_tag.returncode != 0:
        return
    diff = subprocess.run(
        ["git", "diff", "--quiet", f"refs/tags/{last_tag}..HEAD", "--", *CLIENT_CHANGE_PATHS],
        cwd=ROOT,
    )
    if diff.returncode == 0:
        return
    tag_pkg_raw = subprocess.check_output(
        ["git", "show", f"refs/tags/{last_tag}:client/package.json"],
        cwd=ROOT, text=True, encoding="utf-8",
    )
    tag_client_version = json.loads(tag_pkg_raw)["version"]
    current_client_version = expected_client_version(ROOT)
    if current_client_version != tag_client_version:
        return
    match = re.fullmatch(r"(.*?\.)(\d+)", current_client_version)
    if match is None:
        raise ValueError(f"Cannot auto-increment client version: {current_client_version}")
    new_client_version = f"{match.group(1)}{int(match.group(2)) + 1}"
    replace_once(
        ROOT / "client/package.json",
        f'  "version": "{current_client_version}",\n',
        f'  "version": "{new_client_version}",\n',
    )
    report(f"Incremented client version: {current_client_version} -> {new_client_version}")


def prepare_release():
    target_branch = check_actions_branch()
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    input_version = os.environ.get("INPUT_VERSION", "").strip()
    if input_version and input_version not in {"patch", "minor", "major"} and not VERSION_RE.fullmatch(input_version):
        raise ValueError(f"Invalid target version or bump rule: {input_version}")

    changelog_path = ROOT / "CHANGELOG.md"
    changelog_raw = changelog_path.read_bytes()
    changelog_newline = "\r\n" if b"\r\n" in changelog_raw else "\n"
    changelog_text = changelog_raw.decode("utf-8-sig").replace("\r\n", "\n")
    sections = list(SECTION_RE.finditer(changelog_text))
    if not sections:
        raise ValueError("CHANGELOG.md has no version sections")

    published = published_releases()
    last_published = latest_published_semver(published)
    interface_version = json.loads((ROOT / "interface.json").read_text(encoding="utf-8-sig"))["version"]
    if not isinstance(interface_version, str) or not VERSION_RE.fullmatch(interface_version):
        raise ValueError("Invalid project version in interface.json")

    first = sections[0]
    header = first.group(1).strip()
    date_part = (first.group(2) or "").strip()
    body = first.group(3)
    is_unreleased = header.lower() in UNRELEASED_HEADERS
    fragment_paths, fragment_notes = collect_fragments(ROOT)
    has_fragments = bool(fragment_paths)
    prepend_new_section = False
    rolled_prereleases: list[str] = []

    def resolve_next_version() -> str:
        base_version = last_published or interface_version
        if input_version in {"patch", "minor", "major"}:
            return bump_semver(base_version, input_version)
        if input_version:
            return input_version
        if interface_version not in published:
            return interface_version
        return bump_semver(base_version, "patch")

    if is_unreleased:
        combined_body = (
            merge_notes(body, fragment_notes)
            if has_notes(body) and has_fragments
            else (fragment_notes if has_fragments else body)
        )
        if not has_notes(combined_body):
            candidate = resolve_next_version() if input_version else ""
            prerelease_headers: list[str] = []
            prerelease_notes = ""
            if candidate:
                prerelease_headers, prerelease_notes = collect_prerelease_notes(sections, candidate, start_index=1)
            if prerelease_headers and has_notes(prerelease_notes):
                rolled_prereleases = prerelease_headers
                combined_body = prerelease_notes
                target_version = candidate
            else:
                if input_version:
                    raise ValueError("CHANGELOG.md [待发布] section and changelog.d/ have no release notes")
                write_outputs(should_build="false", sha=head_sha, version="")
                report("CHANGELOG.md [待发布] section and changelog.d/ are empty; skipping build.")
                return
        else:
            target_version = resolve_next_version()
    else:
        if not VERSION_RE.fullmatch(header):
            raise ValueError(f"Invalid top version heading in CHANGELOG.md: [{header}]")
        if header in published:
            if has_fragments:
                prepend_new_section = True
                combined_body = fragment_notes
                target_version = resolve_next_version()
            else:
                candidate = resolve_next_version() if input_version else ""
                prerelease_headers_pub: list[str] = []
                prerelease_notes = ""
                if candidate:
                    prerelease_headers_pub, prerelease_notes = collect_prerelease_notes(sections, candidate, start_index=0)
                if prerelease_headers_pub and has_notes(prerelease_notes):
                    prepend_new_section = True
                    rolled_prereleases = prerelease_headers_pub
                    combined_body = prerelease_notes
                    target_version = candidate
                else:
                    if input_version:
                        raise ValueError(
                            f"v{header} is already published; add changelog fragments under {FRAGMENTS_DIR}/ "
                            "or release notes under ## [待发布] in CHANGELOG.md first"
                        )
                    write_outputs(should_build="false", sha=head_sha, version="")
                    report(
                        f"Latest changelog version v{header} is already published and there are no pending notes "
                        f"in {FRAGMENTS_DIR}/ or [待发布]; skipping build."
                    )
                    return
        else:
            combined_body = (
                merge_notes(body, fragment_notes)
                if has_notes(body) and has_fragments
                else (fragment_notes if has_fragments else body)
            )
            if not has_notes(combined_body):
                raise ValueError(f"CHANGELOG.md has no release notes for {header}")
            base_version = last_published or interface_version
            if input_version in {"patch", "minor", "major"}:
                target_version = bump_semver(base_version, input_version)
            elif input_version:
                target_version = input_version
            else:
                target_version = header

    if target_version in published:
        raise ValueError(f"Target version v{target_version} is already published")

    if not rolled_prereleases:
        prerelease_start = 0 if prepend_new_section else 1
        prerelease_headers, prerelease_notes = collect_prerelease_notes(
            sections, target_version, start_index=prerelease_start
        )
        if prerelease_headers and has_notes(prerelease_notes):
            rolled_prereleases = prerelease_headers
            combined_body = merge_notes(prerelease_notes, combined_body)

    bjt_today = datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")
    if prepend_new_section:
        duplicates = [section for section in sections if section.group(1).strip() == target_version]
        if duplicates:
            raise ValueError(f"CHANGELOG.md already has a section for {target_version}")
        updated = (
            changelog_text[:first.start()]
            + f"## [{target_version}] - {bjt_today}\n\n"
            + combined_body
            + changelog_text[first.start():]
        )
        changelog_path.write_bytes(updated.replace("\n", changelog_newline).encode("utf-8"))
        if rolled_prereleases and fragment_paths:
            report(
                f"Promoted {', '.join(rolled_prereleases)} and assembled {len(fragment_paths)} fragment(s) "
                f"from {FRAGMENTS_DIR}/ into v{target_version}."
            )
        elif rolled_prereleases:
            report(f"Promoted {', '.join(rolled_prereleases)} notes into stable v{target_version}.")
        else:
            report(f"Assembled {len(fragment_paths)} fragment(s) from {FRAGMENTS_DIR}/ into v{target_version}.")
    else:
        # A previous run may have finalized and pushed this version, then failed
        # before publishing. Its section was never released, so pending notes join
        # it instead of creating a second heading for the same version.
        duplicates = [section for section in sections[1:] if section.group(1).strip() == target_version]
        if duplicates and not (is_unreleased and len(duplicates) == 1 and duplicates[0] is sections[1]):
            raise ValueError(f"CHANGELOG.md already has a section for {target_version}")
        if duplicates:
            unpublished = sections[1]
            merged = (
                changelog_text[:first.start()]
                + f"## [{target_version}] - {bjt_today}\n\n"
                + merge_notes(unpublished.group(3), combined_body)
                + changelog_text[unpublished.end():]
            )
            changelog_path.write_bytes(merged.replace("\n", changelog_newline).encode("utf-8"))
            report(f"Merged pending notes into unpublished v{target_version} section.")
        elif has_fragments or rolled_prereleases:
            effective_date = (
                date_part
                if (not is_unreleased and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_part))
                else bjt_today
            )
            updated = (
                changelog_text[:first.start()]
                + f"## [{target_version}] - {effective_date}\n\n"
                + combined_body
                + changelog_text[first.end():]
            )
            changelog_path.write_bytes(updated.replace("\n", changelog_newline).encode("utf-8"))
            if rolled_prereleases:
                report(f"Promoted {', '.join(rolled_prereleases)} with pending notes into v{target_version}.")
            else:
                report(f"Assembled {len(fragment_paths)} fragment(s) from {FRAGMENTS_DIR}/ into v{target_version}.")
        else:
            effective_date = (
                date_part
                if (not is_unreleased and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_part))
                else bjt_today
            )
            new_heading = f"## [{target_version}] - {effective_date}"
            line_end = changelog_text.find("\n", first.start())
            old_heading = changelog_text[first.start():line_end]
            if old_heading != new_heading:
                updated_changelog = (
                    changelog_text[:first.start()]
                    + new_heading
                    + changelog_text[line_end:]
                ).replace("\n", changelog_newline)
                changelog_path.write_bytes(updated_changelog.encode("utf-8"))

    for path in fragment_paths:
        path.unlink()

    if interface_version != target_version:
        replace_once(
            ROOT / "interface.json",
            f'  "version": "{interface_version}",\n',
            f'  "version": "{target_version}",\n',
        )

    client_baseline = latest_published_ancestor(published, target_version) or last_published
    maybe_bump_client_version(client_baseline)
    sync_cargo_workspace_version(expected_client_version(ROOT))
    # What this version saves, players have from now on: every later one is held to reading it.
    saved_files.keep(f"v{target_version}", ROOT)
    verify_source()
    release_notes(target_version, f"v{target_version}", head_sha)

    stage_paths = [
        *RELEASE_FILES,
        *([FRAGMENTS_DIR] if (ROOT / FRAGMENTS_DIR).exists() or fragment_paths else []),
        *([saved_files.SAVED] if (ROOT / saved_files.SAVED).exists() else []),
    ]
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *stage_paths], cwd=ROOT, text=True,
    ).strip()
    if status:
        subprocess.run(["git", "add", "-A", "--", *stage_paths], cwd=ROOT, check=True)
        subprocess.run(
            [
                "git",
                "-c", "user.name=github-actions[bot]",
                "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                "commit", "-m", f"chore(release): v{target_version}",
            ],
            cwd=ROOT, check=True,
        )
        subprocess.run(["git", "push", "origin", f"HEAD:refs/heads/{target_branch}"], cwd=ROOT, check=True)
        head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        report(f"Finalized and pushed release commit for v{target_version} ({head_sha[:7]}) on {target_branch}.")
    else:
        report(f"Using existing release commit for v{target_version} ({head_sha[:7]}).")

    write_outputs(should_build="true", sha=head_sha, version=target_version)


def publish_release():
    check_actions_branch()
    sha = os.environ.get("RELEASE_SHA") or os.environ["GITHUB_SHA"]
    checked_out = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    if checked_out != sha:
        raise ValueError("Checkout does not match the build commit")
    version = json.loads((ROOT / "interface.json").read_text(encoding="utf-8-sig"))["version"]
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise ValueError("Invalid project version")
    tag = f"v{version}"
    release = find_release(tag)
    if release is not None and not release["draft"]:
        report(f"{tag} is already published; leaving its tag and assets unchanged.")
        return
    if release is not None and release["target_commitish"] != sha:
        raise ValueError(f"Draft {tag} belongs to another commit; rerun its original build")

    packages = verify_packages(version)
    add_incremental_packages(version, packages)
    upload_assets = dict(packages)
    card_path = ROOT / "artifacts" / f"Obsyc-v{version}-release-card.png"
    if card_path.is_file():
        upload_assets[card_path.name] = digest(card_path)
    body = release_notes(version, tag, sha, assets=upload_assets)
    ensure_tag(tag, sha)
    if release is None:
        release = api("releases", "POST", {
            "tag_name": tag,
            "target_commitish": sha,
            "name": f"Obsyc {tag}",
            "body": body,
            "draft": True,
            "prerelease": True,
        })

    # Retry uploads only while this version remains a draft. Published assets are immutable.
    subprocess.run([
        "gh", "release", "upload", tag, "--repo", os.environ["GITHUB_REPOSITORY"],
        "--clobber", *(str(ROOT / "artifacts" / name) for name in upload_assets),
    ], cwd=ROOT, check=True)
    uploaded = api(f"releases/{release['id']}/assets?per_page=100")
    assets = {asset["name"]: asset for asset in uploaded}
    if len(uploaded) != len(upload_assets) or set(assets) != set(upload_assets):
        raise ValueError("Release attachments do not match the verified packages and update manifest")
    for name, checksum in upload_assets.items():
        asset = assets[name]
        if asset["state"] != "uploaded" or asset.get("digest") != f"sha256:{checksum}":
            raise ValueError(f"Uploaded asset checksum mismatch: {name}")
    published = api(f"releases/{release['id']}", "PATCH", {
        "draft": False, "prerelease": True, "make_latest": "false", "body": body,
    })
    write_outputs(published="true")
    report(f"Published prerelease [{tag}]({published['html_url']}) with verified attachments.")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("prepare", "publish", "refresh-notes"), default="publish")
    parser.add_argument("--tag", default="", help="Release tag for refresh-notes (e.g. v0.3.0-beta.4)")
    parser.add_argument(
        "--best-effort",
        action="store_true",
        help="Warn instead of failing when refresh-notes hits a transient GitHub API/network error",
    )
    args = parser.parse_args(argv)
    if args.action == "prepare":
        prepare_release()
    elif args.action == "refresh-notes":
        if not args.tag:
            parser.error("--tag is required for refresh-notes")
        try:
            refresh_release_notes(args.tag)
        except (RuntimeError, urllib.error.URLError, TimeoutError, OSError) as error:
            if not args.best_effort:
                raise
            write_outputs(refreshed="false")
            report(f"::warning::Failed to refresh release download table for {args.tag}: {error}")
    else:
        publish_release()


if __name__ == "__main__":
    main()
