"""Verify that pull requests touching frontend UI include screenshots in the PR body.

Uses only the Python standard library so it runs directly inside GitHub Actions
with minimal permissions (safe for fork pull requests under pull_request_target:
only checks out trusted base-branch scripts and reports a commit status on head.sha).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

EXEMPT_LABELS = frozenset({"no-screenshot-needed", "no-ui-change"})
NON_UI_TEST_DIRS = frozenset({"__tests__", "__mocks__"})
NON_UI_SUFFIXES = (
    ".test.ts",
    ".test.tsx",
    ".test.js",
    ".test.jsx",
    ".spec.ts",
    ".spec.tsx",
    ".spec.js",
    ".spec.jsx",
    ".d.ts",
)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif")
BADGE_HOSTS = frozenset({"img.shields.io", "shields.io", "badgen.net"})
STATUS_CONTEXT = "Frontend Screenshot Check"
MAX_STATUS_DESCRIPTION_LEN = 140

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCED_CODE_RE = re.compile(r"(?m)^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

_MD_INLINE_IMAGE_RE = re.compile(
    r"!\[[^\]]*\]\(\s*(?:<(?P<angle>[^>\s]+)>|(?P<bare>[^)\s]+))(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
_MD_REF_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\[(?P<ref>[^\]]*)\]")
_MD_REF_DEF_RE = re.compile(r"(?m)^[ \t]*\[(?P<id>[^\]]+)\]:[ \t]*(?:<(?P<angle>[^>\s]+)>|(?P<bare>\S+))")
_HTML_IMG_SRC_RE = re.compile(
    r"<img\b[^>]*?\bsrc\s*=\s*(?:\"(?P<dq>[^\"]+)\"|'(?P<sq>[^']+)'|(?P<uq>[^\s\"'=<>`]+))",
    re.IGNORECASE,
)
_NO_UI_CHANGE_RE = re.compile(
    r"(?im)^[ \t]*(?:[-*][ \t]+)?(?:\*\*|__)?no-ui-change(?:\*\*|__)?[ \t]*[:：][ \t]*(?P<reason>.+?)[ \t]*$"
)


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    status: str
    summary: str
    frontend_files: tuple[str, ...] = ()
    images: tuple[str, ...] = ()
    exemption: str | None = None


def is_frontend_ui_file(path: str) -> bool:
    """Return True when a repo-relative path is frontend code requiring UI screenshots."""
    norm = path.replace("\\", "/").lstrip("./")
    if norm == "client/index.html":
        return True
    if not norm.startswith("client/src/"):
        return False
    posix = PurePosixPath(norm)
    if any(part in NON_UI_TEST_DIRS for part in posix.parts):
        return False
    lower_name = posix.name.lower()
    return not lower_name.endswith(NON_UI_SUFFIXES)


def strip_comments_and_fences(text: str) -> str:
    without_comments = _HTML_COMMENT_RE.sub("", text)
    return _FENCED_CODE_RE.sub("", without_comments)


def is_valid_screenshot_url(raw_url: str) -> bool:
    url = raw_url.strip()
    if not url:
        return False
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme in {"http", "https"}:
        host = (parsed.hostname or "").lower()
        return bool(host) and host not in BADGE_HOSTS
    if scheme:
        return False
    clean_path = parsed.path.lower()
    return clean_path.endswith(IMAGE_EXTENSIONS)


def extract_image_urls(body: str) -> list[str]:
    """Extract valid screenshot URLs from PR body markdown/HTML outside comments and code."""
    cleaned = _INLINE_CODE_RE.sub("", strip_comments_and_fences(body))
    urls: list[str] = []

    ref_defs: dict[str, str] = {}
    for match in _MD_REF_DEF_RE.finditer(cleaned):
        ref_id = match.group("id").strip().lower()
        target = (match.group("angle") or match.group("bare") or "").strip()
        if ref_id and target:
            ref_defs[ref_id] = target

    for match in _MD_INLINE_IMAGE_RE.finditer(cleaned):
        target = (match.group("angle") or match.group("bare") or "").strip()
        if is_valid_screenshot_url(target):
            urls.append(target)

    for match in _MD_REF_IMAGE_RE.finditer(cleaned):
        ref_key = (match.group("ref") or match.group("alt") or "").strip().lower()
        target = ref_defs.get(ref_key, "")
        if is_valid_screenshot_url(target):
            urls.append(target)

    for match in _HTML_IMG_SRC_RE.finditer(cleaned):
        target = (match.group("dq") or match.group("sq") or match.group("uq") or "").strip()
        if is_valid_screenshot_url(target):
            urls.append(target)

    # Preserve order while deduplicating.
    return list(dict.fromkeys(urls))


def find_no_ui_change_reason(body: str) -> str | None:
    """Return the explanation from a `no-ui-change: <reason>` directive if valid."""
    cleaned = strip_comments_and_fences(body)
    for match in _NO_UI_CHANGE_RE.finditer(cleaned):
        raw_reason = match.group("reason")
        if not isinstance(raw_reason, str):
            continue
        reason = raw_reason.strip()
        meaningful = reason.strip(" `*_.-—–")
        if len(meaningful) >= 2:
            return reason
    return None


def evaluate_pr(
    *,
    changed_files: list[str],
    body: str,
    labels: list[str],
    is_draft: bool = False,
) -> CheckResult:
    """Evaluate whether a pull request satisfies the frontend screenshot policy."""
    if is_draft:
        return CheckResult(
            passed=True,
            status="skipped_draft",
            summary="Skipped frontend screenshot check for draft PR.",
        )

    frontend_files = tuple(sorted(f for f in changed_files if is_frontend_ui_file(f)))
    if not frontend_files:
        return CheckResult(
            passed=True,
            status="no_frontend_changes",
            summary="No frontend UI files under client/src/ or client/index.html were modified.",
        )

    for label in labels:
        if label.strip().lower() in EXEMPT_LABELS:
            return CheckResult(
                passed=True,
                status="exempt_label",
                summary=f"Exempted via PR label `{label.strip()}`.",
                frontend_files=frontend_files,
                exemption=f"label:{label.strip()}",
            )

    images = tuple(extract_image_urls(body))
    if images:
        return CheckResult(
            passed=True,
            status="has_screenshots",
            summary=f"Detected {len(images)} screenshot(s) in PR description.",
            frontend_files=frontend_files,
            images=images,
        )

    reason = find_no_ui_change_reason(body)
    if reason is not None:
        return CheckResult(
            passed=True,
            status="exempt_directive",
            summary=f"Exempted via PR description (`no-ui-change: {reason}`).",
            frontend_files=frontend_files,
            exemption=f"no-ui-change:{reason}",
        )

    return CheckResult(
        passed=False,
        status="missing_screenshots",
        summary=(
            "This PR modifies frontend files under `client/src/` (or `client/index.html`) "
            "without attaching screenshots of the built UI in the PR description."
        ),
        frontend_files=frontend_files,
    )


def fetch_pr_files(
    owner: str,
    repo: str,
    pr_number: int,
    token: str,
    *,
    api_url: str = "https://api.github.com",
) -> list[str]:
    """Fetch all changed filenames for a pull request using GitHub REST API pagination."""
    files: list[str] = []
    base_url = api_url.rstrip("/")
    for page in range(1, 31):
        url = f"{base_url}/repos/{owner}/{repo}/pulls/{pr_number}/files?per_page=100&page={page}"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "Obsyc-PR-Frontend-Screenshot-Check",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload: Any = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"GitHub API HTTP {exc.code} while listing PR #{pr_number} files: {detail}") from exc

        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected GitHub API response type for PR #{pr_number} files.")
        for entry in payload:
            if isinstance(entry, dict) and isinstance(entry.get("filename"), str):
                files.append(entry["filename"])
        if len(payload) < 100:
            break
    return files


def format_markdown_report(result: CheckResult) -> str:
    lines = ["## PR Frontend Screenshot Check", ""]
    if result.passed:
        lines.append(f"**Status**: PASS (`{result.status}`)")
        lines.append("")
        lines.append(result.summary)
    else:
        lines.append("**Status**: FAIL (`missing_screenshots`)")
        lines.append("")
        lines.append("本次 PR 改动了前端代码，但 PR 描述中未检测到打包构建后的界面截图。")
        lines.append("")
        lines.append("请选择以下任一方式修复（保存 PR 描述或打标签后会自动重跑本检查）：")
        lines.append("")
        lines.append("1. **附上界面截图**：编辑 PR 描述，直接拖拽或粘贴打包构建后的实际界面截图（支持 Markdown `![...](...)` 与 GitHub 自动生成的 `<img>` 标签）。")
        lines.append("2. **纯非视觉改动豁免**：如果改动仅涉及工具函数、数据表或类型重构等无界面变化内容，请在 PR 描述中单起一行填写 `no-ui-change: <简短原因>`，或由维护者添加 `no-screenshot-needed` 标签。")

    if result.frontend_files:
        lines.append("")
        lines.append(f"Matched frontend files ({len(result.frontend_files)}):")
        for path in result.frontend_files[:15]:
            lines.append(f"- `{path}`")
        if len(result.frontend_files) > 15:
            lines.append(f"- ... and {len(result.frontend_files) - 15} more")
    lines.append("")
    return "\n".join(lines)


def format_status_description(result: CheckResult) -> str:
    """Format a single-line commit status description within GitHub's 140-char limit."""
    text = " ".join(result.summary.split())
    if len(text) <= MAX_STATUS_DESCRIPTION_LEN:
        return text
    return text[: MAX_STATUS_DESCRIPTION_LEN - 3].rstrip() + "..."


def publish_commit_status(
    owner: str,
    repo: str,
    head_sha: str,
    token: str,
    *,
    result: CheckResult,
    api_url: str = "https://api.github.com",
    target_url: str | None = None,
    context: str = STATUS_CONTEXT,
) -> None:
    """Report check outcome as a GitHub commit status on the PR head SHA."""
    base_url = api_url.rstrip("/")
    url = f"{base_url}/repos/{owner}/{repo}/statuses/{urllib.parse.quote(head_sha, safe='')}"
    payload: dict[str, str] = {
        "state": "success" if result.passed else "failure",
        "context": context,
        "description": format_status_description(result),
    }
    if target_url:
        payload["target_url"] = target_url

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "Obsyc-PR-Frontend-Screenshot-Check",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"GitHub API HTTP {exc.code} while posting commit status for {head_sha[:12]}: {detail}"
        ) from exc


def write_step_summary(markdown: str, summary_path: str | None = None) -> None:
    target = summary_path if summary_path is not None else os.environ.get("GITHUB_STEP_SUMMARY")
    if not target:
        return
    with Path(target).open("a", encoding="utf-8") as handle:
        handle.write(markdown)


def main() -> int:
    event_path_str = os.environ.get("GITHUB_EVENT_PATH")
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    api_url = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    server_url = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    run_id = os.environ.get("GITHUB_RUN_ID", "").strip()

    if not event_path_str:
        print("::error::GITHUB_EVENT_PATH is not set.", file=sys.stderr)
        return 1

    event: Any = json.loads(Path(event_path_str).read_text(encoding="utf-8"))
    pr = event.get("pull_request") if isinstance(event, dict) else None
    if not isinstance(pr, dict):
        print("Not a pull_request event; skipping.")
        return 0

    is_draft = bool(pr.get("draft", False))
    body = pr.get("body") if isinstance(pr.get("body"), str) else ""
    raw_labels = pr.get("labels") if isinstance(pr.get("labels"), list) else []
    labels = [
        item["name"]
        for item in raw_labels
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    raw_head = pr.get("head")
    head_sha = raw_head.get("sha", "").strip() if isinstance(raw_head, dict) and isinstance(raw_head.get("sha"), str) else ""

    if is_draft:
        result = evaluate_pr(changed_files=[], body=body, labels=labels, is_draft=True)
    else:
        if "/" not in repository:
            print("::error::GITHUB_REPOSITORY must be in 'owner/repo' format.", file=sys.stderr)
            return 1
        if not token:
            print("::error::GITHUB_TOKEN is required to inspect PR changed files.", file=sys.stderr)
            return 1
        pr_number = int(pr["number"])
        owner, repo = repository.split("/", 1)
        changed_files = fetch_pr_files(owner, repo, pr_number, token, api_url=api_url)
        result = evaluate_pr(
            changed_files=changed_files,
            body=body,
            labels=labels,
            is_draft=False,
        )

    report = format_markdown_report(result)
    print(report)
    write_step_summary(report)

    if event_name == "pull_request_target" and head_sha and "/" in repository and token:
        owner, repo = repository.split("/", 1)
        target_url = f"{server_url}/{repository}/actions/runs/{run_id}" if run_id else None
        publish_commit_status(
            owner,
            repo,
            head_sha,
            token,
            result=result,
            api_url=api_url,
            target_url=target_url,
        )

    if not result.passed:
        print(
            "::error::Frontend files changed without UI screenshots in the PR description. "
            "Attach screenshots of the built UI or add 'no-ui-change: <reason>' to the PR body.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
