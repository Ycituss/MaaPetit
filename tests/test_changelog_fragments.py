from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from unittest import mock

import changelog_fragments
import publish_release
import release


class ChangelogFragmentParsingTests(unittest.TestCase):
    def test_collect_fragments_orders_categories_canonically_and_skips_readme(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frag_dir = root / "changelog.d"
            frag_dir.mkdir()
            (frag_dir / "README.md").write_text("# Instructions\n", encoding="utf-8")
            (frag_dir / "b-fix.fix.md").write_text(
                "- (钓鱼) 修复第二项问题。 @bob\n", encoding="utf-8"
            )
            (frag_dir / "a-fix.fix.md").write_text(
                "\n- (钓鱼) 修复第一项问题。 @alice\n", encoding="utf-8-sig"
            )
            (frag_dir / "z-feat.feat.md").write_text(
                "- (常驻辅助) 新增功能项。 @carol\n", encoding="utf-8"
            )
            (frag_dir / "c-opt.opt.md").write_text(
                "- (性能) 优化启动速度。 @dave\n", encoding="utf-8"
            )
            (frag_dir / "e-refactor.refactor.md").write_text(
                "- (钓鱼架构) 梳理内部状态流转结构。 @frank\n", encoding="utf-8"
            )
            (frag_dir / "d-docs.docs.md").write_text(
                "- (文档) 补充使用说明。 @erin\n", encoding="utf-8"
            )

            paths, rendered = changelog_fragments.collect_fragments(root)

            self.assertEqual(
                [p.name for p in paths],
                [
                    "a-fix.fix.md",
                    "b-fix.fix.md",
                    "c-opt.opt.md",
                    "d-docs.docs.md",
                    "e-refactor.refactor.md",
                    "z-feat.feat.md",
                ],
            )
            expected = (
                "### ✨ 新功能\n\n"
                "- (常驻辅助) 新增功能项。 @carol\n\n"
                "### 🚀 优化\n\n"
                "- (性能) 优化启动速度。 @dave\n\n"
                "### 🐛 Bug 修复\n\n"
                "- (钓鱼) 修复第一项问题。 @alice\n"
                "- (钓鱼) 修复第二项问题。 @bob\n\n"
                "### ♻️ 重构\n\n"
                "- (钓鱼架构) 梳理内部状态流转结构。 @frank\n\n"
                "### 📚 文档\n\n"
                "- (文档) 补充使用说明。 @erin\n\n"
            )
            self.assertEqual(rendered, expected)

    def test_validate_fragments_rejects_invalid_filenames_and_subdirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frag_dir = root / "changelog.d"
            frag_dir.mkdir()
            (frag_dir / "missing-type.md").write_text("- (模块) 示例。 @dev\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Invalid file in changelog.d"):
                changelog_fragments.validate_fragments(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "changelog.d" / "nested").mkdir(parents=True)

            with self.assertRaisesRegex(ValueError, "Unexpected subdirectory"):
                changelog_fragments.validate_fragments(root)

    def test_parse_fragment_rejects_headings_nested_lists_and_empty_files(self):
        cases = (
            ("heading.fix.md", "### 🐛 Bug 修复\n- (模块) 示例。 @dev\n", "markdown headings"),
            ("nested.fix.md", "- (模块) 示例。 @dev\n  - 子条目\n", "single-level bullets"),
            ("plain.opt.md", "(模块) 缺少列表前缀。 @dev\n", "starting with '- '"),
            ("empty.feat.md", "\n   \n", "at least one"),
        )
        for filename, content, pattern in cases:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / filename
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    changelog_fragments.parse_fragment(path)


class PrepareReleaseWithFragmentsTests(unittest.TestCase):
    _template_tmp: tempfile.TemporaryDirectory[str]
    _template_repo: Path

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._template_tmp = tempfile.TemporaryDirectory()
        repo = Path(cls._template_tmp.name) / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
        with (repo / ".git" / "config").open("a", encoding="utf-8") as cfg:
            cfg.write("\n[user]\n\tname = Test User\n\temail = test@example.com\n")
        (repo / "changelog.d").mkdir()
        (repo / "changelog.d/README.md").write_text("# Fragments\n", encoding="utf-8")
        cls._template_repo = repo

    @classmethod
    def tearDownClass(cls) -> None:
        cls._template_tmp.cleanup()
        super().tearDownClass()

    def _init_repo(
        self,
        root: Path,
        *,
        changelog_text: str,
        interface_version: str = "0.2.4",
        client_version: str = "1.0.0",
        cargo_version: str | None = None,
        fragments: dict[str, str] | None = None,
    ) -> Path:
        shutil.copytree(self._template_repo, root, dirs_exist_ok=True)

        (root / "CHANGELOG.md").write_bytes(changelog_text.replace("\n", "\r\n").encode("utf-8"))
        (root / "interface.json").write_text(
            json.dumps(
                {"interface_version": 2, "version": interface_version, "name": "Obsyc"},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        cargo_ver = cargo_version or client_version
        for rel, body in (
            ("build/resource-models.lock.json", '{"files": []}\n'),
            (
                "client/package.json",
                f'{{\n  "name": "obsyc-client",\n  "version": "{client_version}",\n  "private": true\n}}\n',
            ),
            ("client/src-tauri/tauri.conf.json", '{\n  "version": "../package.json"\n}\n'),
            (
                "client/src-tauri/Cargo.toml",
                '[workspace]\n'
                'members = [".", "crates/obsyc-core", "crates/obsyc-daemon"]\n'
                'resolver = "2"\n\n'
                '[workspace.package]\n'
                f'version = "{cargo_ver}"\n\n'
                '[package]\n'
                'name = "mxu"\n'
                'version.workspace = true\n',
            ),
            (
                "client/src-tauri/crates/obsyc-core/Cargo.toml",
                '[package]\nname = "obsyc-core"\nversion.workspace = true\n',
            ),
            (
                "client/src-tauri/crates/obsyc-daemon/Cargo.toml",
                '[package]\nname = "obsyc-daemon"\nversion.workspace = true\n',
            ),
            (
                "client/src-tauri/Cargo.lock",
                '[[package]]\n'
                'name = "obsyc-core"\n'
                f'version = "{cargo_ver}"\n\n'
                '[[package]]\n'
                'name = "obsyc-daemon"\n'
                f'version = "{cargo_ver}"\n\n'
                '[[package]]\n'
                'name = "mxu"\n'
                f'version = "{cargo_ver}"\n\n'
                '[[package]]\n'
                'name = "serde"\n'
                'version = "1.0.219"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\n',
            ),
        ):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")

        frag_dir = root / "changelog.d"
        for name, content in (fragments or {}).items():
            (frag_dir / name).write_text(content, encoding="utf-8")

        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True)
        return root

    def _run_prepare(
        self,
        root: Path,
        *,
        published: dict[str, dict],
        input_version: str = "",
        github_ref: str = "refs/heads/main",
    ) -> tuple[dict[str, str], list[list[str]]]:
        event_path = root / ".github-event.json"
        event_path.write_text(json.dumps({"repository": {"default_branch": "main"}}), encoding="utf-8")
        output_path = root / ".github-output.txt"
        env = {
            "GITHUB_ACTIONS": "true",
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_EVENT_PATH": str(event_path),
            "GITHUB_REF": github_ref,
            "GITHUB_OUTPUT": str(output_path),
            "GITHUB_REPOSITORY": "architect9331/Obsyc",
            "INPUT_VERSION": input_version,
        }
        real_run = subprocess.run
        pushed_cmds: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            if isinstance(cmd, list) and cmd[:2] == ["git", "push"]:
                pushed_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0)
            return real_run(cmd, *args, **kwargs)

        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(publish_release, "ROOT", root),
            mock.patch.object(publish_release, "published_releases", return_value=published),
            mock.patch.object(publish_release, "maybe_bump_client_version"),
            mock.patch.object(publish_release, "verify_source"),
            mock.patch.object(publish_release.subprocess, "run", side_effect=fake_run),
        ):
            publish_release.prepare_release()

        outputs: dict[str, str] = {}
        if output_path.is_file():
            for line in output_path.read_text(encoding="utf-8").splitlines():
                key, _, val = line.partition("=")
                outputs[key] = val
        return outputs, pushed_cmds

    def test_prepends_new_version_from_fragments_when_top_version_already_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [0.2.4] - 2026-12-09\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧版) 历史条目。 @dev\n"
                ),
                interface_version="0.2.4",
                fragments={
                    "201-hud.feat.md": "- (钓鱼) 新增悬浮统计窗。 @alice\n",
                    "202-race.fix.md": "- (日志) 修复并发清空竞争。 @bob\n",
                },
            )

            outputs, pushed = self._run_prepare(root, published={"0.2.4": {"tag_name": "v0.2.4"}})

            self.assertEqual(outputs["should_build"], "true")
            self.assertEqual(outputs["version"], "0.2.5")
            self.assertEqual(len(pushed), 1)
            self.assertFalse((root / "changelog.d" / "201-hud.feat.md").exists())
            self.assertFalse((root / "changelog.d" / "202-race.fix.md").exists())
            self.assertTrue((root / "changelog.d" / "README.md").is_file())

            raw = (root / "CHANGELOG.md").read_bytes()
            self.assertIn(b"\r\n", raw)
            text = raw.decode("utf-8").replace("\r\n", "\n")
            self.assertIn("## [0.2.5] - ", text)
            self.assertLess(text.index("### ✨ 新功能"), text.index("### 🐛 Bug 修复"))
            self.assertIn("- (钓鱼) 新增悬浮统计窗。 @alice", text)
            self.assertIn("- (日志) 修复并发清空竞争。 @bob", text)
            self.assertIn("## [0.2.4] - 2026-12-09", text)

            # Verify consumed fragments were committed as deletions.
            committed = subprocess.check_output(
                ["git", "show", "--name-status", "--format=", "HEAD"],
                cwd=root,
                text=True,
                encoding="utf-8",
            )
            self.assertIn("D\tchangelog.d/201-hud.feat.md", committed)
            self.assertIn("D\tchangelog.d/202-race.fix.md", committed)

    def test_merges_fragments_with_existing_unreleased_section_in_canonical_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [待发布]\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (已有) 旧待发布修复。 @legacy\n\n"
                    "## [0.2.4] - 2026-12-09\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧版) 历史条目。 @dev\n"
                ),
                interface_version="0.2.4",
                fragments={
                    "new-feat.feat.md": "- (新功能) 来自碎片的新功能。 @alice\n",
                    "new-fix.fix.md": "- (修复) 来自碎片的新修复。 @bob\n",
                },
            )

            outputs, _ = self._run_prepare(
                root, published={"0.2.4": {"tag_name": "v0.2.4"}}, input_version="0.2.5-beta.2"
            )

            self.assertEqual(outputs["version"], "0.2.5-beta.2")
            text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertNotIn("## [待发布]", text)
            self.assertIn("## [0.2.5-beta.2] - ", text)
            self.assertLess(text.index("### ✨ 新功能"), text.index("### 🐛 Bug 修复"))
            self.assertIn("- (已有) 旧待发布修复。 @legacy", text)
            self.assertIn("- (修复) 来自碎片的新修复。 @bob", text)
            self.assertEqual(text.count("### 🐛 Bug 修复"), 2)

    def test_merges_fragments_into_unpublished_top_version_without_duplicate_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [0.2.5] - 2026-12-09\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (已有) 上次定稿未发版条目。 @alice\n\n"
                    "## [0.2.4] - 2026-12-08\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧版) 历史条目。 @dev\n"
                ),
                interface_version="0.2.5",
                fragments={"extra-opt.opt.md": "- (优化) 补入本次发版。 @bob\n"},
            )

            outputs, _ = self._run_prepare(root, published={"0.2.4": {"tag_name": "v0.2.4"}})

            self.assertEqual(outputs["version"], "0.2.5")
            text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertEqual(text.count("## [0.2.5]"), 1)
            self.assertIn("- (优化) 补入本次发版。 @bob", text)
            self.assertIn("- (已有) 上次定稿未发版条目。 @alice", text)

    def test_skips_build_when_published_and_no_fragments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [0.2.4] - 2026-12-09\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧版) 历史条目。 @dev\n"
                ),
                interface_version="0.2.4",
            )

            outputs, pushed = self._run_prepare(root, published={"0.2.4": {"tag_name": "v0.2.4"}})

            self.assertEqual(outputs["should_build"], "false")
            self.assertEqual(pushed, [])

    def test_legacy_unreleased_section_without_fragments_still_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [待发布]\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧方式) 直接写在待发布下的条目。 @legacy\n\n"
                    "## [0.2.4] - 2026-12-09\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧版) 历史条目。 @dev\n"
                ),
                interface_version="0.2.4",
            )

            outputs, pushed = self._run_prepare(root, published={"0.2.4": {"tag_name": "v0.2.4"}})

            self.assertEqual(outputs["should_build"], "true")
            self.assertEqual(outputs["version"], "0.2.5")
            self.assertEqual(len(pushed), 1)
            text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertIn("## [0.2.5] - ", text)
            self.assertIn("- (旧方式) 直接写在待发布下的条目。 @legacy", text)

    def test_check_actions_branch_allows_main_and_release_branches_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            event_path = Path(tmp) / "event.json"
            event_path.write_text(json.dumps({"repository": {"default_branch": "main"}}), encoding="utf-8")
            base_env = {
                "GITHUB_ACTIONS": "true",
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_EVENT_PATH": str(event_path),
            }
            for ref, expected in (
                ("refs/heads/main", "main"),
                ("refs/heads/release/0.2.5", "release/0.2.5"),
                ("refs/heads/release/0.2.x", "release/0.2.x"),
            ):
                with mock.patch.dict(os.environ, {**base_env, "GITHUB_REF": ref}, clear=False):
                    self.assertEqual(publish_release.check_actions_branch(), expected)

            for bad_ref in (
                "refs/heads/feat/anything",
                "refs/heads/release/",
                "refs/heads/release/../main",
                "refs/heads/release//0.2.5",
                "refs/tags/v0.2.5",
            ):
                with mock.patch.dict(os.environ, {**base_env, "GITHUB_REF": bad_ref}, clear=False):
                    with self.assertRaisesRegex(ValueError, "default branch or release/\\*"):
                        publish_release.check_actions_branch()

    def test_release_branch_promotes_published_beta_to_stable_without_new_fragments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [0.2.5-beta.1] - 2026-12-10\n\n"
                    "### ✨ 新功能\n\n"
                    "- (常驻辅助) 新增自动疾跑。 @alice\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (自动钓鱼) 修复收线遮挡误判。 @bob\n\n"
                    "## [0.2.4] - 2026-12-09\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧版) 历史条目。 @dev\n"
                ),
                interface_version="0.2.5-beta.1",
            )
            outputs, pushed = self._run_prepare(
                root,
                published={
                    "0.2.4": {"tag_name": "v0.2.4"},
                    "0.2.5-beta.1": {"tag_name": "v0.2.5-beta.1"},
                },
                input_version="0.2.5",
                github_ref="refs/heads/release/0.2.5",
            )
            self.assertEqual(outputs["should_build"], "true")
            self.assertEqual(outputs["version"], "0.2.5")
            self.assertEqual(pushed, [["git", "push", "origin", "HEAD:refs/heads/release/0.2.5"]])
            text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            self.assertIn("## [0.2.5] - ", text)
            self.assertLess(text.index("## [0.2.5] - "), text.index("## [0.2.5-beta.1] - 2026-12-10"))
            stable_section = text.split("## [0.2.5-beta.1]")[0]
            self.assertIn("- (常驻辅助) 新增自动疾跑。 @alice", stable_section)
            self.assertIn("- (自动钓鱼) 修复收线遮挡误判。 @bob", stable_section)

    def test_release_branch_rolls_up_multiple_betas_plus_cherry_picked_fragments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [0.2.5-beta.2] - 2026-12-10\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (运行日志) 修复清空日志竞态。 @carol\n\n"
                    "## [0.2.5-beta.1] - 2026-12-10\n\n"
                    "### ✨ 新功能\n\n"
                    "- (常驻辅助) 新增自动疾跑。 @alice\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (自动钓鱼) 修复收线遮挡误判。 @bob\n\n"
                    "## [0.2.4] - 2026-12-09\n\n"
                    "### 🐛 Bug 修复\n\n"
                    "- (旧版) 历史条目。 @dev\n"
                ),
                interface_version="0.2.5-beta.2",
                fragments={"hotfix.fix.md": "- (自动钓鱼) 修复 16:9 全屏钓竿识别。 @dave\n"},
            )
            outputs, pushed = self._run_prepare(
                root,
                published={
                    "0.2.4": {"tag_name": "v0.2.4"},
                    "0.2.5-beta.1": {"tag_name": "v0.2.5-beta.1"},
                    "0.2.5-beta.2": {"tag_name": "v0.2.5-beta.2"},
                },
                input_version="0.2.5",
                github_ref="refs/heads/release/0.2.5",
            )
            self.assertEqual(outputs["version"], "0.2.5")
            self.assertEqual(pushed, [["git", "push", "origin", "HEAD:refs/heads/release/0.2.5"]])
            self.assertFalse((root / "changelog.d" / "hotfix.fix.md").exists())
            text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            stable_section = text.split("## [0.2.5-beta.2]")[0]
            self.assertLess(stable_section.index("### ✨ 新功能"), stable_section.index("### 🐛 Bug 修复"))
            self.assertIn("- (常驻辅助) 新增自动疾跑。 @alice", stable_section)
            self.assertIn("- (自动钓鱼) 修复收线遮挡误判。 @bob", stable_section)
            self.assertIn("- (运行日志) 修复清空日志竞态。 @carol", stable_section)
            self.assertIn("- (自动钓鱼) 修复 16:9 全屏钓竿识别。 @dave", stable_section)

    def test_next_beta_does_not_roll_up_previous_beta_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text=(
                    "# 更新日志\n\n"
                    "## [0.2.5-beta.1] - 2026-12-10\n\n"
                    "### ✨ 新功能\n\n"
                    "- (常驻辅助) 新增自动疾跑。 @alice\n"
                ),
                interface_version="0.2.5-beta.1",
                fragments={"beta2-fix.fix.md": "- (自动钓鱼) 修复新问题。 @bob\n"},
            )
            outputs, _ = self._run_prepare(
                root,
                published={"0.2.5-beta.1": {"tag_name": "v0.2.5-beta.1"}},
                input_version="0.2.5-beta.2",
                github_ref="refs/heads/release/0.2.5",
            )
            self.assertEqual(outputs["version"], "0.2.5-beta.2")
            text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
            beta2_section = text.split("## [0.2.5-beta.1]")[0]
            self.assertIn("- (自动钓鱼) 修复新问题。 @bob", beta2_section)
            self.assertNotIn("新增自动疾跑", beta2_section)

    def test_latest_published_ancestor_prefers_ancestor_beta_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text="# 更新日志\n\n## [0.2.4] - 2026-12-09\n\n- (旧版) 条目。 @dev\n",
                interface_version="0.2.4",
            )
            subprocess.run(["git", "tag", "v0.2.4"], cwd=root, check=True)
            (root / "README.txt").write_text("beta1\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.txt"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-m", "beta1"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "tag", "v0.2.5-beta.1"], cwd=root, check=True)

            with mock.patch.object(publish_release, "ROOT", root):
                baseline = publish_release.latest_published_ancestor(
                    {
                        "0.2.4": {"tag_name": "v0.2.4"},
                        "0.2.5-beta.1": {"tag_name": "v0.2.5-beta.1"},
                    },
                    "0.2.5",
                )
            self.assertEqual(baseline, "0.2.5-beta.1")

    def test_auto_bump_and_sync_updates_package_json_and_cargo_workspace_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text="# 更新日志\n\n## [0.2.4] - 2026-12-09\n\n- (旧版) 条目。 @dev\n",
                interface_version="0.2.4",
                client_version="2.7.1-obsyc.24",
            )
            subprocess.run(["git", "tag", "v0.2.4"], cwd=root, check=True)
            (root / "client/src").mkdir(parents=True, exist_ok=True)
            (root / "client/src/app.ts").write_text("export const x = 1;\n", encoding="utf-8")
            subprocess.run(["git", "add", "client/src/app.ts"], cwd=root, check=True)
            subprocess.run(["git", "commit", "-m", "feat(client): change"], cwd=root, check=True, capture_output=True)

            tauri_before = (root / "client/src-tauri/tauri.conf.json").read_text(encoding="utf-8")
            core_before = (root / "client/src-tauri/crates/obsyc-core/Cargo.toml").read_text(encoding="utf-8")
            daemon_before = (root / "client/src-tauri/crates/obsyc-daemon/Cargo.toml").read_text(encoding="utf-8")

            with mock.patch.object(publish_release, "ROOT", root):
                publish_release.maybe_bump_client_version("0.2.4")
                publish_release.sync_cargo_workspace_version(release.expected_client_version(root))

            self.assertEqual(release.expected_client_version(root), "2.7.1-obsyc.25")
            manifest = tomllib.loads((root / "client/src-tauri/Cargo.toml").read_text(encoding="utf-8"))
            self.assertEqual(manifest["workspace"]["package"]["version"], "2.7.1-obsyc.25")
            lock = tomllib.loads((root / "client/src-tauri/Cargo.lock").read_text(encoding="utf-8"))
            versions = {pkg["name"]: pkg["version"] for pkg in lock["package"]}
            self.assertEqual(
                versions,
                {
                    "obsyc-core": "2.7.1-obsyc.25",
                    "obsyc-daemon": "2.7.1-obsyc.25",
                    "mxu": "2.7.1-obsyc.25",
                    "serde": "1.0.219",
                },
            )
            self.assertEqual((root / "client/src-tauri/tauri.conf.json").read_text(encoding="utf-8"), tauri_before)
            self.assertEqual(
                (root / "client/src-tauri/crates/obsyc-core/Cargo.toml").read_text(encoding="utf-8"),
                core_before,
            )
            self.assertEqual(
                (root / "client/src-tauri/crates/obsyc-daemon/Cargo.toml").read_text(encoding="utf-8"),
                daemon_before,
            )

    def test_sync_cargo_workspace_version_overwrites_stale_cargo_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(
                Path(tmp),
                changelog_text="# 更新日志\n\n## [0.2.4] - 2026-12-09\n\n- (旧版) 条目。 @dev\n",
                interface_version="0.2.4",
                client_version="2.7.1-obsyc.25",
                cargo_version="2.7.1-obsyc.24",
            )
            with mock.patch.object(publish_release, "ROOT", root):
                publish_release.sync_cargo_workspace_version("2.7.1-obsyc.25")

            manifest = tomllib.loads((root / "client/src-tauri/Cargo.toml").read_text(encoding="utf-8"))
            self.assertEqual(manifest["workspace"]["package"]["version"], "2.7.1-obsyc.25")
            lock = tomllib.loads((root / "client/src-tauri/Cargo.lock").read_text(encoding="utf-8"))
            versions = {pkg["name"]: pkg["version"] for pkg in lock["package"]}
            self.assertEqual(
                versions,
                {
                    "obsyc-core": "2.7.1-obsyc.25",
                    "obsyc-daemon": "2.7.1-obsyc.25",
                    "mxu": "2.7.1-obsyc.25",
                    "serde": "1.0.219",
                },
            )

            with (
                mock.patch.object(publish_release, "ROOT", root),
                mock.patch.object(publish_release, "replace_once", side_effect=AssertionError("should not rewrite")),
            ):
                publish_release.sync_cargo_workspace_version("2.7.1-obsyc.25")

    def test_verify_client_versions_rejects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._init_repo(Path(tmp), changelog_text="# Changelog\n")
            release.verify_client_versions(root)
            for filename, old, new, error in (
                ("tauri.conf.json", "../package.json", "1.0.0", "tauri.conf.json"),
                ("Cargo.toml", "1.0.0", "0.9.0", "workspace.package"),
                ("crates/obsyc-core/Cargo.toml", "version.workspace = true", 'version = "1.0.0"', "version.workspace"),
                ("Cargo.lock", "1.0.0", "0.9.0", "obsyc-core"),
                ("Cargo.lock", "obsyc-daemon", "other", "obsyc-daemon"),
            ):
                with self.subTest(filename=filename, old=old):
                    path = root / "client/src-tauri" / filename
                    original = path.read_text(encoding="utf-8")
                    path.write_text(original.replace(old, new, 1), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        release.verify_client_versions(root)
                    path.write_text(original, encoding="utf-8")

    def test_expected_client_version_rejects_missing_or_invalid_semver(self):
        for payload in (
            "{}",
            '{"version": ""}',
            '{"version": 123}',
            '{"version": "not-a-semver"}',
        ):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "client").mkdir(parents=True)
                (root / "client/package.json").write_text(payload + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Invalid client/package.json version"):
                    release.expected_client_version(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "client").mkdir(parents=True)
            (root / "client/package.json").write_text('{"version": "2.7.1-obsyc.24"}\n', encoding="utf-8")
            self.assertEqual(release.expected_client_version(root), "2.7.1-obsyc.24")

    def test_prepare_release_e2e_commits_synced_cargo_workspace_files(self):
        cases = (
            ("auto_bump", "2.7.1-obsyc.24", "2.7.1-obsyc.24", "2.7.1-obsyc.25", True),
            ("manual_bump", "2.7.1-obsyc.25", "2.7.1-obsyc.24", "2.7.1-obsyc.25", False),
        )
        for case_name, client_ver, cargo_ver, expected_ver, expect_pkg_modified in cases:
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                root = self._init_repo(
                    Path(tmp),
                    changelog_text=(
                        "# 更新日志\n\n"
                        "## [0.2.4] - 2026-12-09\n\n"
                        "### 🐛 Bug 修复\n\n"
                        "- (旧版) 历史条目。 @dev\n"
                    ),
                    interface_version="0.2.4",
                    client_version="2.7.1-obsyc.24",
                    cargo_version="2.7.1-obsyc.24",
                )
                subprocess.run(["git", "tag", "v0.2.4"], cwd=root, check=True)

                (root / "client/src").mkdir(parents=True, exist_ok=True)
                (root / "client/src/app.ts").write_text("export const v = 2;\n", encoding="utf-8")
                if client_ver != "2.7.1-obsyc.24":
                    (root / "client/package.json").write_text(
                        f'{{\n  "name": "obsyc-client",\n  "version": "{client_ver}",\n  "private": true\n}}\n',
                        encoding="utf-8",
                    )
                (root / "changelog.d/e2e.feat.md").write_text(
                    "- (客户端) 验证版本同步。 @alice\n", encoding="utf-8"
                )
                (root / "tests/fixtures/saved/today").mkdir(parents=True)
                (root / "tests/fixtures/saved/today/browser.json").write_text('{"obsyc-goal-v1": "visits"}\n', encoding="utf-8")
                subprocess.run(["git", "add", "."], cwd=root, check=True)
                subprocess.run(["git", "commit", "-m", "feat: client update"], cwd=root, check=True, capture_output=True)

                event_path = root / ".github-event.json"
                event_path.write_text(json.dumps({"repository": {"default_branch": "main"}}), encoding="utf-8")
                output_path = root / ".github-output.txt"
                env = {
                    "GITHUB_ACTIONS": "true",
                    "GITHUB_EVENT_NAME": "workflow_dispatch",
                    "GITHUB_EVENT_PATH": str(event_path),
                    "GITHUB_REF": "refs/heads/main",
                    "GITHUB_OUTPUT": str(output_path),
                    "GITHUB_REPOSITORY": "architect9331/Obsyc",
                    "INPUT_VERSION": "",
                }
                real_run = subprocess.run
                pushed_cmds: list[list[str]] = []

                def fake_run(cmd, *args, **kwargs):
                    if isinstance(cmd, list) and cmd[:2] == ["git", "push"]:
                        pushed_cmds.append(cmd)
                        return subprocess.CompletedProcess(cmd, 0)
                    return real_run(cmd, *args, **kwargs)

                with (
                    mock.patch.dict(os.environ, env, clear=False),
                    mock.patch.object(publish_release, "ROOT", root),
                    mock.patch.object(release, "ROOT", root),
                    mock.patch.object(release.shutil, "which", return_value=None),
                    mock.patch.object(publish_release, "published_releases", return_value={"0.2.4": {"tag_name": "v0.2.4"}}),
                    mock.patch.object(publish_release.subprocess, "run", side_effect=fake_run),
                ):
                    publish_release.prepare_release()

                outputs = dict(
                    line.partition("=")[::2]
                    for line in output_path.read_text(encoding="utf-8").splitlines()
                    if "=" in line
                )
                self.assertEqual(outputs["should_build"], "true")
                self.assertEqual(outputs["version"], "0.2.5")
                self.assertEqual(len(pushed_cmds), 1)

                committed = subprocess.check_output(
                    ["git", "show", "--name-status", "--format=", "HEAD"],
                    cwd=root,
                    text=True,
                    encoding="utf-8",
                )
                committed_lines = set(committed.strip().splitlines())
                expected_lines = {
                    "M\tCHANGELOG.md",
                    "M\tinterface.json",
                    "M\tclient/src-tauri/Cargo.toml",
                    "M\tclient/src-tauri/Cargo.lock",
                    "D\tchangelog.d/e2e.feat.md",
                    "A\ttests/fixtures/saved/v0.2.5/browser.json",
                }
                if expect_pkg_modified:
                    expected_lines.add("M\tclient/package.json")
                self.assertEqual(committed_lines, expected_lines)

                self.assertEqual(release.expected_client_version(root), expected_ver)
                manifest = tomllib.loads((root / "client/src-tauri/Cargo.toml").read_text(encoding="utf-8"))
                self.assertEqual(manifest["workspace"]["package"]["version"], expected_ver)
                lock = tomllib.loads((root / "client/src-tauri/Cargo.lock").read_text(encoding="utf-8"))
                self.assertEqual(
                    {pkg["name"]: pkg["version"] for pkg in lock["package"] if not pkg.get("source")},
                    {
                        "obsyc-core": expected_ver,
                        "obsyc-daemon": expected_ver,
                        "mxu": expected_ver,
                    },
                )


if __name__ == "__main__":
    unittest.main()
