from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "pr_frontend_screenshot_check.py"
_SPEC = importlib.util.spec_from_file_location("pr_frontend_screenshot_check", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = mod
_SPEC.loader.exec_module(mod)


class FrontendFileMatcherTests(unittest.TestCase):
    def test_matches_frontend_source_and_index_html(self) -> None:
        self.assertTrue(mod.is_frontend_ui_file("client/src/App.tsx"))
        self.assertTrue(mod.is_frontend_ui_file("client/src/obsyc.css"))
        self.assertTrue(mod.is_frontend_ui_file("client/index.html"))
        self.assertTrue(mod.is_frontend_ui_file("./client/src/components/Toolbar.tsx"))

    def test_excludes_non_frontend_and_test_files(self) -> None:
        self.assertFalse(mod.is_frontend_ui_file("src/obsyc/agent/main.py"))
        self.assertFalse(mod.is_frontend_ui_file("client/src-tauri/src/lib.rs"))
        self.assertFalse(mod.is_frontend_ui_file("client/tests/idleRelease.test.ts"))
        self.assertFalse(mod.is_frontend_ui_file("client/src/utils/foo.test.ts"))
        self.assertFalse(mod.is_frontend_ui_file("client/src/components/Bar.spec.tsx"))
        self.assertFalse(mod.is_frontend_ui_file("client/src/__tests__/App.tsx"))
        self.assertFalse(mod.is_frontend_ui_file("client/src/types/env.d.ts"))


class EvaluatePrTests(unittest.TestCase):
    def test_skips_draft_pr(self) -> None:
        result = mod.evaluate_pr(
            changed_files=["client/src/App.tsx"],
            body="",
            labels=[],
            is_draft=True,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, "skipped_draft")

    def test_passes_when_no_frontend_ui_files_changed(self) -> None:
        result = mod.evaluate_pr(
            changed_files=["src/obsyc/mcp.py", "client/tests/flowerHybrid.test.ts"],
            body="No screenshots needed.",
            labels=[],
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, "no_frontend_changes")

    def test_fails_when_frontend_changed_without_screenshots(self) -> None:
        body = (
            "## Screenshots (Required for frontend changes)\n\n"
            "<!-- ![example](https://github.com/user-attachments/assets/commented-out) -->\n"
            "<!-- no-ui-change: commented-out -->\n"
            "```md\n"
            "![fenced](https://github.com/user-attachments/assets/in-fence)\n"
            "no-ui-change: inside code fence\n"
            "```\n"
            "Inline example `![inline](https://github.com/user-attachments/assets/in-inline)`\n"
            "![badge](https://img.shields.io/badge/build-passing-green)\n"
        )
        result = mod.evaluate_pr(
            changed_files=["client/src/components/Toolbar.tsx", "README.md"],
            body=body,
            labels=[],
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.status, "missing_screenshots")
        self.assertEqual(result.frontend_files, ("client/src/components/Toolbar.tsx",))

    def test_passes_with_markdown_image(self) -> None:
        body = "## Screenshots\n\n![After build](https://github.com/user-attachments/assets/1234-5678)\n"
        result = mod.evaluate_pr(
            changed_files=["client/src/App.tsx"],
            body=body,
            labels=[],
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, "has_screenshots")
        self.assertEqual(result.images, ("https://github.com/user-attachments/assets/1234-5678",))

    def test_passes_with_github_html_img_tag(self) -> None:
        body = (
            "## Screenshots\n\n"
            '<img width="1280" height="720" alt="overview" '
            'src="https://github.com/user-attachments/assets/aaaa-bbbb-cccc" />\n'
        )
        result = mod.evaluate_pr(
            changed_files=["client/src/components/StatusBar.tsx"],
            body=body,
            labels=[],
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, "has_screenshots")
        self.assertEqual(result.images, ("https://github.com/user-attachments/assets/aaaa-bbbb-cccc",))

    def test_passes_with_reference_markdown_image(self) -> None:
        body = (
            "## Screenshots\n\n"
            "![dark mode][dark-shot]\n\n"
            "[dark-shot]: https://user-images.githubusercontent.com/123/shot.png\n"
        )
        result = mod.evaluate_pr(
            changed_files=["client/src/obsyc.css"],
            body=body,
            labels=[],
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, "has_screenshots")

    def test_passes_with_no_ui_change_directive_and_rejects_empty_reason(self) -> None:
        empty_result = mod.evaluate_pr(
            changed_files=["client/src/utils/idleRelease.ts"],
            body="no-ui-change: -\n",
            labels=[],
        )
        self.assertFalse(empty_result.passed)

        valid_result = mod.evaluate_pr(
            changed_files=["client/src/utils/idleRelease.ts"],
            body="- no-ui-change: 仅重构 `idleRelease.ts` 纯函数，无界面变化\n",
            labels=[],
        )
        self.assertTrue(valid_result.passed)
        self.assertEqual(valid_result.status, "exempt_directive")

    def test_passes_with_exempt_label(self) -> None:
        result = mod.evaluate_pr(
            changed_files=["client/src/catalog/flowerHybrid.ts"],
            body="Pure solver optimization.",
            labels=["enhancement", "No-Screenshot-Needed"],
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, "exempt_label")


class FetchAndCliTests(unittest.TestCase):
    def test_fetch_pr_files_paginates(self) -> None:
        page1 = [{"filename": f"client/src/file_{i}.ts"} for i in range(100)]
        page2 = [{"filename": "client/src/final.tsx"}]

        responses = [
            io.BytesIO(json.dumps(page1).encode("utf-8")),
            io.BytesIO(json.dumps(page2).encode("utf-8")),
        ]

        class _FakeResp:
            def __init__(self, buf: io.BytesIO) -> None:
                self._buf = buf

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return self._buf.read()

        with mock.patch.object(mod.urllib.request, "urlopen", side_effect=[_FakeResp(r) for r in responses]) as mocked:
            files = mod.fetch_pr_files("architect9331", "Obsyc", 999, "tok")

        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(len(files), 101)
        self.assertEqual(files[-1], "client/src/final.tsx")

    def test_main_writes_summary_and_returns_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            event_path = Path(tmp) / "event.json"
            summary_path = Path(tmp) / "summary.md"
            event_path.write_text(
                json.dumps(
                    {
                        "pull_request": {
                            "number": 400,
                            "draft": False,
                            "body": "## Summary\nUpdated toolbar spacing.",
                            "labels": [],
                        }
                    }
                ),
                encoding="utf-8",
            )
            env = {
                "GITHUB_EVENT_PATH": str(event_path),
                "GITHUB_REPOSITORY": "architect9331/Obsyc",
                "GITHUB_TOKEN": "fake-token",
                "GITHUB_STEP_SUMMARY": str(summary_path),
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "fetch_pr_files", return_value=["client/src/components/Toolbar.tsx"]),
            ):
                rc = mod.main()

            self.assertEqual(rc, 1)
            summary = summary_path.read_text(encoding="utf-8")
            self.assertIn("FAIL", summary)
            self.assertIn("client/src/components/Toolbar.tsx", summary)

    def test_format_status_description_truncates_to_140_chars(self) -> None:
        long_result = mod.CheckResult(
            passed=True,
            status="exempt_directive",
            summary="Exempted via PR description:\n" + ("x" * 200),
        )
        desc = mod.format_status_description(long_result)
        self.assertLessEqual(len(desc), 140)
        self.assertNotIn("\n", desc)
        self.assertTrue(desc.endswith("..."))

    def test_publish_commit_status_posts_expected_payload(self) -> None:
        captured: dict[str, object] = {}

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return b"{}"

        def _fake_urlopen(req: object, timeout: int = 30) -> _FakeResp:
            captured["url"] = getattr(req, "full_url")
            captured["method"] = getattr(req, "get_method")()
            captured["body"] = json.loads(getattr(req, "data").decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeResp()

        result = mod.CheckResult(
            passed=True,
            status="has_screenshots",
            summary="Detected 2 screenshot(s) in PR description.",
        )
        with mock.patch.object(mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
            mod.publish_commit_status(
                "architect9331",
                "Obsyc",
                "abcdef1234567890",
                "tok",
                result=result,
                target_url="https://github.com/Ycituss/Obsyc/actions/runs/42",
            )

        self.assertEqual(
            captured["url"],
            "https://api.github.com/repos/architect9331/Obsyc/statuses/abcdef1234567890",
        )
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(
            captured["body"],
            {
                "state": "success",
                "context": "Frontend Screenshot Check",
                "description": "Detected 2 screenshot(s) in PR description.",
                "target_url": "https://github.com/Ycituss/Obsyc/actions/runs/42",
            },
        )

    def test_main_publishes_commit_status_on_pull_request_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            event_path = Path(tmp) / "event.json"
            summary_path = Path(tmp) / "summary.md"
            event_path.write_text(
                json.dumps(
                    {
                        "pull_request": {
                            "number": 601,
                            "draft": False,
                            "head": {"sha": "f1aa416c39123fc6f763596c454d69de7b5d3e32"},
                            "body": "no-ui-change: state persistence only",
                            "labels": [],
                        }
                    }
                ),
                encoding="utf-8",
            )
            env = {
                "GITHUB_EVENT_PATH": str(event_path),
                "GITHUB_EVENT_NAME": "pull_request_target",
                "GITHUB_REPOSITORY": "architect9331/Obsyc",
                "GITHUB_TOKEN": "fake-token",
                "GITHUB_SERVER_URL": "https://github.com",
                "GITHUB_RUN_ID": "998877",
                "GITHUB_STEP_SUMMARY": str(summary_path),
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "fetch_pr_files", return_value=["client/src/App.tsx"]),
                mock.patch.object(mod, "publish_commit_status") as publish_mock,
            ):
                rc = mod.main()

            self.assertEqual(rc, 0)
            publish_mock.assert_called_once()
            args, kwargs = publish_mock.call_args
            self.assertEqual(args[:3], ("architect9331", "Obsyc", "f1aa416c39123fc6f763596c454d69de7b5d3e32"))
            self.assertTrue(kwargs["result"].passed)
            self.assertEqual(
                kwargs["target_url"],
                "https://github.com/Ycituss/Obsyc/actions/runs/998877",
            )

    def test_main_does_not_publish_commit_status_on_pull_request_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            event_path = Path(tmp) / "event.json"
            event_path.write_text(
                json.dumps(
                    {
                        "pull_request": {
                            "number": 601,
                            "draft": True,
                            "head": {"sha": "f1aa416c39123fc6f763596c454d69de7b5d3e32"},
                            "body": "",
                            "labels": [],
                        }
                    }
                ),
                encoding="utf-8",
            )
            env = {
                "GITHUB_EVENT_PATH": str(event_path),
                "GITHUB_EVENT_NAME": "pull_request",
                "GITHUB_REPOSITORY": "architect9331/Obsyc",
                "GITHUB_TOKEN": "fake-token",
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "publish_commit_status") as publish_mock,
            ):
                rc = mod.main()

            self.assertEqual(rc, 0)
            publish_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
