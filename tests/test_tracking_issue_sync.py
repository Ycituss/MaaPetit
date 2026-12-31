from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest
from typing import Any

SCRIPT_PATH = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "tracking_issue_sync.py"
_SPEC = importlib.util.spec_from_file_location("tracking_issue_sync", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
tis = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = tis
_SPEC.loader.exec_module(tis)

OWNER = "architect9331"
REPO = "Obsyc"


class FakeClient:
    def __init__(self, issues: dict[int, dict[str, Any]]) -> None:
        self.issues = issues
        self.sub_issues: list[tuple[int, int]] = []

    def get_issue(self, number: int) -> dict[str, Any]:
        if number not in self.issues:
            raise tis.GitHubAPIError(404, "Not Found")
        return self.issues[number]

    def update_issue_body(self, number: int, body: str) -> None:
        self.issues[number]["body"] = body

    def list_open_issues(self) -> list[dict[str, Any]]:
        return [i for i in self.issues.values() if i.get("state") == "open"]

    def add_sub_issue(self, parent_number: int, sub_issue_id: int) -> str:
        pair = (parent_number, sub_issue_id)
        if pair not in self.sub_issues:
            self.sub_issues.append(pair)
        return "linked"


class TrackingIssueSyncTests(unittest.TestCase):
    def test_extract_tracking_refs_ignores_code_comments_self_and_foreign_repo(self) -> None:
        body = (
            "Part of #218, https://github.com/Ycituss/Obsyc/issues/301\n"
            "Tracked in #238 and https://github.com/other/repo/issues/999\n"
            "`Part of #111`\n"
            "<!-- Part of #222 -->\n"
            "```md\nPart of #333\n```\n"
        )
        refs = tis.extract_tracking_refs(body, owner=OWNER, repo=REPO, self_number=238)
        self.assertEqual(refs, [218, 301])

    def test_sync_item_preserves_manual_line_and_deduplicates_auto_block(self) -> None:
        body = (
            "### Manual\n"
            "- [ ] #290 — keep my note\n\n"
            f"{tis.AUTO_START}\n"
            f"{tis.DEFAULT_AUTO_HEADING}\n"
            "- [ ] #290 (PR) — old auto line (@alice)\n"
            f"{tis.AUTO_END}"
        )
        item = tis.TrackedItem(290, 9001, "upgrade openssl", True, True, "alice")
        updated = tis.sync_item_in_body(body, item, owner=OWNER, repo=REPO, insert_if_missing=True)
        self.assertIn("- [x] #290 — keep my note", updated)
        self.assertNotIn(tis.AUTO_START, updated)

    def test_handle_issue_event_links_trusted_and_skips_untrusted(self) -> None:
        tracking = {
            "number": 218,
            "id": 1000,
            "title": "Tracking: refactor",
            "state": "open",
            "body": "Overview",
            "user": {"login": "owner"},
            "author_association": "OWNER",
            "labels": [],
        }
        trusted = {"number": 238, "id": 2001, "title": "clean dead code", "state": "open", "body": "Part of #218", "user": {"login": "dev"}, "author_association": "CONTRIBUTOR"}
        untrusted = {"number": 239, "id": 2002, "title": "spam", "state": "open", "body": "Part of #218", "user": {"login": "stranger"}, "author_association": "NONE"}
        client = FakeClient({218: tracking, 238: trusted, 239: untrusted})

        tis.handle_issue_event(client, owner=OWNER, repo=REPO, payload={"action": "opened", "issue": untrusted})
        self.assertEqual(tracking["body"], "Overview")
        self.assertEqual(client.sub_issues, [])

        tis.handle_issue_event(client, owner=OWNER, repo=REPO, payload={"action": "opened", "issue": trusted})
        self.assertIn("- [ ] #238 — clean dead code (@dev)", tracking["body"])
        self.assertEqual(client.sub_issues, [(218, 2001)])

        trusted["state"] = "closed"
        tis.handle_issue_event(client, owner=OWNER, repo=REPO, payload={"action": "closed", "issue": trusted})
        self.assertIn("- [x] #238 — clean dead code (@dev)", tracking["body"])

    def test_sync_all_open_tracking_issues_checks_merged_pr_and_keeps_unmerged_closed_unchecked(self) -> None:
        tracking = {
            "number": 301,
            "id": 1001,
            "title": "Tracking: Linux",
            "state": "open",
            "body": "- [ ] #290 — openssl\n- [ ] #291 — overlay",
            "user": {"login": "dev"},
            "author_association": "CONTRIBUTOR",
            "labels": [],
        }
        spoof_tracking = {
            "number": 999,
            "id": 1999,
            "title": "Tracking: spoof",
            "state": "open",
            "body": "- [ ] #302 — hijack sub-issue",
            "user": {"login": "stranger"},
            "author_association": "NONE",
            "labels": [],
        }
        labeled_tracking = {
            "number": 998,
            "id": 1998,
            "title": "Community roadmap",
            "state": "open",
            "body": "- [ ] #290 — openssl",
            "user": {"login": "stranger"},
            "author_association": "NONE",
            "labels": [{"name": "tracking"}],
        }
        merged_pr = {"number": 290, "id": 3001, "title": "openssl", "state": "closed", "pull_request": {"merged_at": "2026-12-11T00:00:00Z"}, "user": {"login": "dev"}}
        closed_unmerged_pr = {"number": 291, "id": 3002, "title": "overlay", "state": "closed", "pull_request": {"merged_at": None}, "user": {"login": "dev"}}
        open_child = {"number": 302, "id": 3003, "title": "new task", "state": "open", "body": "Part of #301", "user": {"login": "dev"}, "author_association": "CONTRIBUTOR"}
        client = FakeClient({301: tracking, 999: spoof_tracking, 998: labeled_tracking, 290: merged_pr, 291: closed_unmerged_pr, 302: open_child})

        tis.sync_all_open_tracking_issues(client, owner=OWNER, repo=REPO)
        self.assertIn("- [x] #290 — openssl", tracking["body"])
        self.assertIn("- [ ] #291 — overlay", tracking["body"])
        self.assertIn("- [ ] #302 — new task (@dev)", tracking["body"])
        self.assertIn((301, 3003), client.sub_issues)
        self.assertNotIn((999, 3003), client.sub_issues)
        self.assertIn("- [x] #290 — openssl", labeled_tracking["body"])


if __name__ == "__main__":
    unittest.main()
