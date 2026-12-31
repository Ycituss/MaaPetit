"""Synchronize GitHub tracking issues with linked sub-issues and pull requests.

Uses only the Python standard library so it runs directly inside GitHub Actions.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

AUTO_START = "<!-- tracking-issue-sync:start -->"
AUTO_END = "<!-- tracking-issue-sync:end -->"
DEFAULT_AUTO_HEADING = "### 自动关联 / Auto-Linked"
TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR", "CONTRIBUTOR"})

TRACKING_TITLE_RE = re.compile(r"^\s*(?:\[tracking\]|tracking\s*[:：])", re.IGNORECASE)
_FENCED_CODE_RE = re.compile(r"(?m)^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ISSUE_TOKEN_RE = re.compile(
    r"(?:#(?P<num>\d+)"
    r"|https?://github\.com/(?P<owner>[^/\s]+)/(?P<repo>[^/\s]+)/(?P<kind>issues|pull)/(?P<url_num>\d+))",
    re.IGNORECASE,
)
_TRACKING_DIRECTIVE_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:part\s+of|sub-?issue\s+of|tracked\s+(?:in|by)|tracking|parent)\s*[:：]?\s*"
    r"(?P<refs>(?:(?:#\d+|https?://github\.com/[^/\s]+/[^/\s]+/issues/\d+)(?:\s*(?:,|、|&|and)\s*)?)+)"
)
_CHECKLIST_LINE_RE = re.compile(r"^(?P<prefix>\s*[-*]\s+\[)(?P<mark>[ xX])(?P<suffix>\]\s+)(?P<rest>.*)$")
_LEADING_REF_RE = re.compile(
    r"^(?:[*_`~]*)(?:"
    r"#(?P<num>\d+)"
    r"|\[#(?P<link_num>\d+)\]\(https?://github\.com/(?P<link_owner>[^/\s]+)/(?P<link_repo>[^/\s]+)/(?:issues|pull)/\d+[^\s)]*\)"
    r"|https?://github\.com/(?P<url_owner>[^/\s]+)/(?P<url_repo>[^/\s]+)/(?:issues|pull)/(?P<url_num>\d+)"
    r")(?:[*_`~]*)(?=$|[\s—–\-:：(\[,./])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TrackedItem:
    number: int
    issue_id: int
    title: str
    is_done: bool
    is_pr: bool
    author: str


class GitHubAPIError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"GitHub API HTTP {status}: {message}")
        self.status = status


class GitHubClient:
    """Minimal GitHub REST API client using urllib and GITHUB_TOKEN."""

    def __init__(self, owner: str, repo: str, token: str, *, api_url: str = "https://api.github.com") -> None:
        self.owner = owner
        self.repo = repo
        self.token = token
        self.api_url = api_url.rstrip("/")

    def _request(self, method: str, path: str, *, body: dict[str, Any] | None = None) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "Obsyc-Tracking-Issue-Sync",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.api_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw) if raw else {}
                msg = payload.get("message", raw) if isinstance(payload, dict) else str(payload)
            except json.JSONDecodeError:
                msg = raw
            raise GitHubAPIError(exc.code, msg) from exc

    def get_issue(self, number: int) -> dict[str, Any]:
        return self._request("GET", f"/repos/{self.owner}/{self.repo}/issues/{number}")

    def update_issue_body(self, number: int, body: str) -> None:
        self._request("PATCH", f"/repos/{self.owner}/{self.repo}/issues/{number}", body={"body": body})

    def list_open_issues(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for page in range(1, 11):
            qs = urllib.parse.urlencode({"state": "open", "per_page": 100, "page": page})
            batch = self._request("GET", f"/repos/{self.owner}/{self.repo}/issues?{qs}") or []
            results.extend(batch)
            if len(batch) < 100:
                break
        return results

    def add_sub_issue(self, parent_number: int, sub_issue_id: int) -> str:
        try:
            self._request(
                "POST",
                f"/repos/{self.owner}/{self.repo}/issues/{parent_number}/sub_issues",
                body={"sub_issue_id": int(sub_issue_id)},
            )
            return "linked"
        except GitHubAPIError as exc:
            if exc.status in (403, 404, 422):
                return f"skipped_{exc.status}"
            raise


def _normalize(text: str | None) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n")


def is_tracking_issue(issue: dict[str, Any]) -> bool:
    if issue.get("pull_request"):
        return False
    for label in issue.get("labels") or []:
        name = label.get("name", "") if isinstance(label, dict) else str(label)
        if name.strip().lower() == "tracking":
            return True
    assoc = str(issue.get("author_association") or "").upper()
    return assoc in TRUSTED_ASSOCIATIONS and TRACKING_TITLE_RE.search(str(issue.get("title") or "")) is not None


def is_actor_authorized(
    actor_login: str | None,
    author_association: str | None,
    tracking_issue: dict[str, Any],
) -> bool:
    if (author_association or "").upper() in TRUSTED_ASSOCIATIONS:
        return True
    owner_login = ((tracking_issue.get("user") or {}).get("login") or "").lower()
    return bool(actor_login and owner_login and actor_login.lower() == owner_login)


def item_from_issue(issue: dict[str, Any]) -> TrackedItem:
    pr_info = issue.get("pull_request")
    is_pr = bool(pr_info)
    if is_pr:
        is_done = bool(issue.get("merged") or (isinstance(pr_info, dict) and pr_info.get("merged_at")))
    else:
        is_done = issue.get("state") == "closed"
    return TrackedItem(
        number=int(issue["number"]),
        issue_id=int(issue["id"]),
        title=re.sub(r"\s+", " ", str(issue.get("title") or "")).strip(),
        is_done=is_done,
        is_pr=is_pr,
        author=str((issue.get("user") or {}).get("login") or "unknown"),
    )


def extract_tracking_refs(body: str | None, *, owner: str, repo: str, self_number: int | None = None) -> list[int]:
    if not body:
        return []
    cleaned = _INLINE_CODE_RE.sub("", _HTML_COMMENT_RE.sub("", _FENCED_CODE_RE.sub("", _normalize(body))))
    found: list[int] = []
    seen: set[int] = set()
    for match in _TRACKING_DIRECTIVE_RE.finditer(cleaned):
        for token in _ISSUE_TOKEN_RE.finditer(match.group("refs")):
            if token.group("num") is not None:
                num = int(token.group("num"))
            else:
                if (
                    (token.group("owner") or "").lower() != owner.lower()
                    or (token.group("repo") or "").lower() != repo.lower()
                    or (token.group("kind") or "").lower() != "issues"
                ):
                    continue
                num = int(token.group("url_num"))
            if num != self_number and num not in seen:
                seen.add(num)
                found.append(num)
    return found


def extract_checklist_number(line: str, *, owner: str, repo: str) -> int | None:
    match = _CHECKLIST_LINE_RE.match(line)
    if not match:
        return None
    ref = _LEADING_REF_RE.match(match.group("rest").lstrip())
    if not ref:
        return None
    if ref.group("num"):
        return int(ref.group("num"))
    for num_k, owner_k, repo_k in (("link_num", "link_owner", "link_repo"), ("url_num", "url_owner", "url_repo")):
        if ref.group(num_k):
            if ref.group(owner_k).lower() == owner.lower() and ref.group(repo_k).lower() == repo.lower():
                return int(ref.group(num_k))
            return None
    return None


def list_checklist_numbers(body: str | None, *, owner: str, repo: str) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for line in _normalize(body).split("\n"):
        num = extract_checklist_number(line, owner=owner, repo=repo)
        if num is not None and num not in seen:
            seen.add(num)
            found.append(num)
    return found


def format_auto_line(item: TrackedItem) -> str:
    mark = "x" if item.is_done else " "
    pr_tag = " (PR)" if item.is_pr else ""
    title_part = f" — {item.title}" if item.title else ""
    return f"- [{mark}] #{item.number}{pr_tag}{title_part} (@{item.author})"


def _find_auto_block(lines: list[str]) -> tuple[int, int] | None:
    start = next((i for i, ln in enumerate(lines) if ln.strip() == AUTO_START), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() == AUTO_END), None)
    return (start, end) if end is not None else None


def _drop_empty_default_block(lines: list[str]) -> list[str]:
    block = _find_auto_block(lines)
    if block is None:
        return lines
    start, end = block
    if [ln.strip() for ln in lines[start + 1 : end] if ln.strip()] != [DEFAULT_AUTO_HEADING]:
        return lines
    before, after = lines[:start], lines[end + 1 :]
    while before and not before[-1].strip():
        before.pop()
    while after and not after[0].strip():
        after.pop(0)
    return before + ([""] if before and after else []) + after


def sync_item_in_body(
    body: str | None,
    item: TrackedItem,
    *,
    owner: str,
    repo: str,
    insert_if_missing: bool,
) -> str:
    """Update a checklist item's state, optionally appending it to the auto-managed block."""
    raw = _normalize(body)
    lines = raw.split("\n") if raw else []
    block = _find_auto_block(lines)

    manual_idx: list[int] = []
    auto_idx: list[int] = []
    for idx, line in enumerate(lines):
        if extract_checklist_number(line, owner=owner, repo=repo) != item.number:
            continue
        if block is not None and block[0] < idx < block[1]:
            auto_idx.append(idx)
        else:
            manual_idx.append(idx)

    mark = "x" if item.is_done else " "
    if manual_idx:
        for idx in manual_idx:
            m = _CHECKLIST_LINE_RE.match(lines[idx])
            if m:
                lines[idx] = f"{m.group('prefix')}{mark}{m.group('suffix')}{m.group('rest')}"
        for idx in reversed(auto_idx):
            lines.pop(idx)
        if auto_idx:
            lines = _drop_empty_default_block(lines)
        return "\n".join(lines)

    formatted = format_auto_line(item)
    if auto_idx:
        lines[auto_idx[0]] = formatted
        for idx in reversed(auto_idx[1:]):
            lines.pop(idx)
        return "\n".join(lines)

    if not insert_if_missing:
        return raw
    if block is not None:
        lines.insert(block[1], formatted)
        return "\n".join(lines)
    while lines and not lines[-1].strip():
        lines.pop()
    new_block = [AUTO_START, DEFAULT_AUTO_HEADING, formatted, AUTO_END]
    return "\n".join((lines + [""] + new_block) if lines else new_block)


def sync_tracking_issue(
    client: Any,
    *,
    owner: str,
    repo: str,
    tracking_issue: dict[str, Any],
    open_issues: list[dict[str, Any]] | None = None,
) -> bool:
    """Refresh all listed items and discover open references for one open tracking issue."""
    tracking_num = int(tracking_issue["number"])
    if tracking_issue.get("state") != "open" or not is_tracking_issue(tracking_issue):
        return False

    original = _normalize(tracking_issue.get("body"))
    body = original
    seen: set[int] = {tracking_num}

    for num in list_checklist_numbers(body, owner=owner, repo=repo):
        if num in seen:
            continue
        seen.add(num)
        try:
            child = client.get_issue(num)
        except GitHubAPIError as exc:
            print(f"[warn] could not fetch #{num}: {exc}")
            continue
        item = item_from_issue(child)
        body = sync_item_in_body(body, item, owner=owner, repo=repo, insert_if_missing=False)
        if not item.is_pr:
            client.add_sub_issue(tracking_num, item.issue_id)

    candidates = open_issues if open_issues is not None else client.list_open_issues()
    for cand in candidates:
        cand_num = int(cand["number"])
        if cand_num in seen:
            continue
        if tracking_num not in extract_tracking_refs(cand.get("body"), owner=owner, repo=repo, self_number=cand_num):
            continue
        cand_author = (cand.get("user") or {}).get("login")
        if not is_actor_authorized(cand_author, cand.get("author_association"), tracking_issue):
            continue
        seen.add(cand_num)
        item = item_from_issue(cand)
        body = sync_item_in_body(body, item, owner=owner, repo=repo, insert_if_missing=True)
        if not item.is_pr:
            client.add_sub_issue(tracking_num, item.issue_id)

    if body != original:
        client.update_issue_body(tracking_num, body)
        print(f"[ok] synced tracking issue #{tracking_num}")
        return True
    return False


def handle_issue_event(client: Any, *, owner: str, repo: str, payload: dict[str, Any]) -> None:
    action = payload.get("action")
    raw = payload["issue"]
    item = item_from_issue(raw)
    actor_login = (raw.get("user") or {}).get("login")
    actor_assoc = raw.get("author_association")
    checked: set[int] = set()

    for tracking_num in extract_tracking_refs(raw.get("body"), owner=owner, repo=repo, self_number=item.number):
        checked.add(tracking_num)
        try:
            tracking = client.get_issue(tracking_num)
        except GitHubAPIError as exc:
            print(f"[warn] could not fetch #{tracking_num}: {exc}")
            continue
        if tracking.get("state") != "open" or not is_tracking_issue(tracking):
            continue
        original = _normalize(tracking.get("body"))
        authorized = is_actor_authorized(actor_login, actor_assoc, tracking)
        updated = sync_item_in_body(original, item, owner=owner, repo=repo, insert_if_missing=authorized)
        if updated != original:
            client.update_issue_body(tracking_num, updated)
            print(f"[ok] updated #{item.number} in tracking issue #{tracking_num}")
        if not item.is_pr and (authorized or item.number in list_checklist_numbers(original, owner=owner, repo=repo)):
            client.add_sub_issue(tracking_num, item.issue_id)

    if action in ("closed", "reopened"):
        for issue in client.list_open_issues():
            num = int(issue["number"])
            if num == item.number or num in checked or not is_tracking_issue(issue):
                continue
            original = _normalize(issue.get("body"))
            updated = sync_item_in_body(original, item, owner=owner, repo=repo, insert_if_missing=False)
            if updated != original:
                client.update_issue_body(num, updated)
                print(f"[ok] synced state of #{item.number} in tracking issue #{num}")


def sync_all_open_tracking_issues(client: Any, *, owner: str, repo: str) -> None:
    open_issues = client.list_open_issues()
    for issue in open_issues:
        if is_tracking_issue(issue):
            sync_tracking_issue(client, owner=owner, repo=repo, tracking_issue=issue, open_issues=open_issues)


def run_from_env() -> int:
    repo_full = os.environ.get("GITHUB_REPOSITORY", "")
    if "/" not in repo_full:
        raise ValueError("GITHUB_REPOSITORY must be 'owner/repo'")
    owner, repo = repo_full.split("/", 1)
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise ValueError("GITHUB_TOKEN is required")

    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    event_path = os.environ.get("GITHUB_EVENT_PATH", "")
    payload = json.loads(Path(event_path).read_text(encoding="utf-8")) if event_path else {}
    client = GitHubClient(owner, repo, token, api_url=os.environ.get("GITHUB_API_URL", "https://api.github.com"))

    if event_name == "issues":
        handle_issue_event(client, owner=owner, repo=repo, payload=payload)
    elif event_name == "push":
        sync_all_open_tracking_issues(client, owner=owner, repo=repo)
    elif event_name == "workflow_dispatch":
        raw_num = str((payload.get("inputs") or {}).get("tracking_issue") or os.environ.get("INPUT_TRACKING_ISSUE") or "").strip().lstrip("#")
        if raw_num:
            if not raw_num.isdigit():
                raise ValueError(f"Invalid tracking_issue input: {raw_num!r}")
            sync_tracking_issue(client, owner=owner, repo=repo, tracking_issue=client.get_issue(int(raw_num)))
        else:
            sync_all_open_tracking_issues(client, owner=owner, repo=repo)
    else:
        print(f"[info] unsupported event: {event_name}")
    return 0


if __name__ == "__main__":
    sys.exit(run_from_env())
