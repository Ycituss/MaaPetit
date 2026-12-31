from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import render_release_card as card

ROOT = Path(__file__).resolve().parents[1]


SAMPLE_CHANGELOG = """# 更新日志

## [待发布]

### ✨ 新功能

- (兼容性) 新增测试项。 @alice

## [0.2.0] - 2026-12-07

### ✨ 新功能

- (自动做菜) 新增「安全自动做菜」独立任务，支持连续烹饪并自动跳过过场；每轮开火前双帧校验右侧食材槽位均为普通底色，遇紫金品质立即取消并安全停机。 @alice
- (兼容性) 新增 **16:10** 全屏画面配置，详见 [用户手册](docs/manual.md)。 @bob

### 🚀 优化

- (自动钓鱼) 升级鱼影识别模型，大幅减少误判。 @alice @charlie

### 🐛 Bug 修复

- (客户端) 修复运行库过旧导致启动失败的问题。 @bob
"""


class ReleaseCardTests(unittest.TestCase):
    def test_parse_version_section_extracts_categories_modules_and_contributors(self):
        parsed = card.parse_changelog_section(SAMPLE_CHANGELOG, "0.2.0")
        self.assertEqual(parsed.version, "0.2.0")
        self.assertEqual(parsed.date, "2026-12-07")
        self.assertEqual([c.label for c in parsed.categories], ["新功能", "优化", "Bug 修复"])
        self.assertEqual(parsed.categories[0].items[0].module, "自动做菜")
        self.assertEqual(parsed.categories[0].items[1].text, "新增 16:10 全屏画面配置，详见 用户手册。")
        self.assertEqual(parsed.contributors, ["@alice", "@bob", "@charlie"])
        self.assertEqual(parsed.total_items, 4)
        self.assertEqual(parsed.omitted_items, 0)

    def test_parse_version_section_recognizes_refactor_category(self):
        changelog = (
            "# 更新日志\n\n"
            "## [0.2.7] - 2026-12-12\n\n"
            "### ♻️ 重构\n\n"
            "- (钓鱼架构) 将钓鱼结果与内部通道重构为显式类型，提升模块可维护性。 @frank\n"
        )
        parsed = card.parse_changelog_section(changelog, "0.2.7")
        self.assertEqual([(c.key, c.label) for c in parsed.categories], [("refactor", "重构")])
        self.assertEqual(parsed.categories[0].items[0].module, "钓鱼架构")
        self.assertEqual(parsed.contributors, ["@frank"])
        if importlib.util.find_spec("PIL") is not None:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "refactor-card.png"
                card.render_release_card(parsed, out)
                self.assertTrue(out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_condense_bullet_keeps_short_and_trims_long_at_semicolon(self):
        short = "修复启动闪退问题。"
        self.assertEqual(card.condense_bullet(short, max_chars=92), short)

        long_text = (
            "新增「安全自动做菜」独立任务，在灶台选好菜谱后启动即可连续烹饪并自动跳过过场与结算页；"
            "每轮开火前双帧校验右侧食材槽位均为普通底色，遇紫/金品质或弹出高品质食材确认提醒时立即点「取消」并安全停机。"
        )
        condensed = card.condense_bullet(long_text, max_chars=92)
        self.assertLessEqual(len(condensed), 92)
        self.assertTrue(condensed.endswith("。"))
        self.assertNotIn("双帧校验", condensed)

    def test_parse_respects_max_items_cap(self):
        parsed = card.parse_changelog_section(SAMPLE_CHANGELOG, "0.2.0", max_items=2)
        shown = sum(len(c.items) for c in parsed.categories)
        self.assertEqual(shown, 2)
        self.assertEqual(parsed.omitted_items, 2)
        self.assertEqual([(s.label, s.total_count) for s in parsed.category_totals], [
            ("新功能", 2),
            ("优化", 1),
            ("Bug 修复", 1),
        ])

    def test_large_release_preserves_category_balance_module_diversity_and_folds_refactor(self):
        lines = ["# 更新日志", "", "## [0.9.0] - 2026-12-31", "", "### ✨ 新功能", ""]
        for i in range(12):
            lines.append(f"- (自动做菜) 新增做菜特性 {i}。 @cook")
        for mod in ("聚合站", "双排六池", "友邻拜访", "花朵杂交", "图鉴"):
            lines.append(f"- ({mod}) 新增 {mod} 核心能力（#100）。(@dev-a)")
        lines.extend(["", "### 🚀 优化", ""])
        for mod in ("灵动岛", "自动砍树", "客户端", "设置", "消息通知", "相册", "海岸巡逻", "料理"):
            lines.append(f"- ({mod}) 优化 {mod} 交互细节与响应速度。@opt_user" if mod == "料理" else f"- ({mod}) 优化 {mod} 交互细节。@bob")
        lines.extend(["", "### 🐛 Bug 修复", ""])
        for i in range(20):
            lines.append(f"- (自动做菜) 修复做菜边界问题 {i}。 @cook")
        for mod in ("双排六池", "花朵杂交", "聚合站", "远程指令", "自动流", "常驻辅助"):
            lines.append(f"- ({mod}) 修复 {mod} 异常报错。")
        lines.extend(["", "### ♻️ 重构", "", "- (内核) 拆分任务调度层。 @arch", "", "### 📚 文档", "", "- 更新开发手册。"])

        parsed = card.parse_changelog_section("\n".join(lines), "0.9.0", max_items=20)
        by_key = {c.key: c for c in parsed.categories}
        # All 3 user-facing categories are represented; refactor & docs fold into footer metadata.
        self.assertEqual(set(by_key), {"feature", "improve", "fix"})
        self.assertGreaterEqual(len(by_key["feature"].items), 4)
        self.assertGreaterEqual(len(by_key["improve"].items), 4)
        self.assertGreaterEqual(len(by_key["fix"].items), 4)
        self.assertEqual(sum(len(c.items) for c in parsed.categories), 20)
        self.assertEqual(parsed.folded_categories, [("重构", 1), ("文档", 1)])
        self.assertEqual(
            [(s.key, s.total_count) for s in parsed.category_totals],
            [("feature", 17), ("improve", 8), ("fix", 26), ("refactor", 1), ("docs", 1)],
        )
        # Round-robin prevents the 12 '自动做菜' features from starving the other 5 distinct feature modules.
        feat_mods = {it.module for it in by_key["feature"].items}
        for expected_mod in ("聚合站", "双排六池", "友邻拜访", "花朵杂交", "图鉴"):
            self.assertIn(expected_mod, feat_mods)
        self.assertIn("@dev-a", parsed.contributors)
        self.assertIn("@bob", parsed.contributors)
        for c in parsed.categories:
            for it in c.items:
                self.assertNotIn("#100", it.text)
                self.assertNotIn("@dev-a", it.text)
                self.assertNotIn("@bob", it.text)

        if importlib.util.find_spec("PIL") is not None:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "large-card.png"
                card.render_release_card(parsed, out)
                self.assertTrue(out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_parse_real_changelog_latest_published(self):
        text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8-sig")
        parsed = card.parse_changelog_section(text)
        self.assertTrue(parsed.version)
        self.assertNotEqual(parsed.version, "待发布")
        self.assertGreater(parsed.total_items, 0)

    @unittest.skipIf(importlib.util.find_spec("PIL") is None, "Pillow not installed")
    def test_render_png_smoke(self):
        parsed = card.parse_changelog_section(SAMPLE_CHANGELOG, "0.2.0")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "card.png"
            card.render_release_card(parsed, out)
            data = out.read_bytes()
            self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(data), 10_000)


if __name__ == "__main__":
    unittest.main()
