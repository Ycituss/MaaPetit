import json
from pathlib import Path

from obsyc.agent.action.recipe_hint import recipe_card
from obsyc.agent.cooking.text import CookingText
from obsyc.agent.cooking.stove.l3.cook import CookRun
from obsyc.agent.cooking.dish.l4.endings import ENDINGS, stop_text
from obsyc.agent.cooking.ingredients.l4.inventory_scan import InventoryTally, _progress as inventory_progress
from obsyc.agent.cooking.recipes.l4.recipe_scan import _progress as recipe_progress
from obsyc.agent.cooking.stove.l4.stove import made_text


def test_vietnamese_overlay_uses_client_locale_and_keeps_ocr_names(monkeypatch):
    monkeypatch.setattr("obsyc.agent.cooking.text.mxu_config", lambda root: {"settings": {"language": "vi-VN"}})
    text = CookingText.load()
    root = Path(__file__).resolve().parents[1]
    recipes = json.loads((root / "resource/data/cuisine_recipes.json").read_text(encoding="utf8"))
    recipe = next(item for item in recipes if item["name"] == "和煦花果茶")
    card = recipe_card(recipe, text)
    assert card.startswith("Trà Hoa & Quả An Nhiên")
    assert "Trái Cây hoặc Hoa" in card
    assert recipe_card(recipe).startswith("和煦花果茶")
    assert "水果类/鲜花" in recipe_card(recipe)
    assert text("未翻译的菜谱") == "未翻译的菜谱"
    assert "Món Đơn Giản" in recipe_progress("简单", 0, t=text)
    assert "trang 3" in inventory_progress(InventoryTally(), 3, t=text)


def test_missing_translation_does_not_disable_other_messages(monkeypatch, tmp_path):
    data = tmp_path / "resource/data"
    data.mkdir(parents=True)
    bundle = {"languages": ["vi-VN", "en-US"], "messages": {"新菜": ["", "New dish"], "选择": ["Chọn", "Select"]}}
    (data / "cooking_overlay.json").write_text(json.dumps(bundle), encoding="utf8")
    (data / "cooking_names.json").write_text('{"vi-VN": {}}', encoding="utf8")
    monkeypatch.setattr("obsyc.agent.cooking.text.app_root", lambda: tmp_path)
    monkeypatch.setattr("obsyc.agent.cooking.text.mxu_config", lambda root: {"settings": {"language": "vi-VN"}})
    text = CookingText.load()
    assert text("新菜") == "新菜"
    assert text("选择") == "Chọn"


def test_invalid_translation_formats_use_the_source_template():
    source = "第 {n} 格"
    for template in ("Ô {missing}", "Ô {n", "Ô {0}"):
        assert CookingText({source: template})(source, n=2) == "第 2 格"


def test_chinese_and_unknown_locale_keep_original(monkeypatch):
    monkeypatch.setattr("obsyc.agent.cooking.text.locale.getlocale", lambda: ("en_US", "UTF-8"))
    for settings in ({"language": "zh-CN"}, {"language": "unknown"}):
        monkeypatch.setattr("obsyc.agent.cooking.text.mxu_config", lambda root: {"settings": settings})
        assert CookingText.load()("煮锅") == "煮锅"


def test_progress_counts_and_stop_reasons_follow_the_task_locale(monkeypatch):
    monkeypatch.setattr("obsyc.agent.cooking.text.mxu_config", lambda root: {"settings": {"language": "system"}})
    monkeypatch.setattr("obsyc.agent.cooking.text.locale.getlocale", lambda: ("vi_VN", "UTF-8"))
    text = CookingText.load()
    run = CookRun(rounds=2, portions=7)
    assert made_text(run, 12, t=text) == "Đã nấu 7/12 phần (2 vòng)"
    assert made_text(run, 0, 3, text) == "Đã xong 2/3 vòng"
    assert made_text(run, 0, t=text) == "Đã xong 2 vòng"
    assert text(stop_text("ingredients_exhausted")) == "Đã hết nguyên liệu"
    assert text.detail(stop_text("backpack_full")) == "Túi đã đầy"
    assert "unknown diagnostic" in text.detail("unknown diagnostic")
    assert CookingText().detail("unknown diagnostic") == "unknown diagnostic"
    assert text("正在为第 {slot} 格{action}「{name}」", slot=1, action=text("选择"), name=text("鲑鱼")) == (
        "Chọn Cá Hồi Chinook cho ô 1"
    )


def test_every_stop_reason_is_translated():
    data = Path(__file__).resolve().parents[1] / "resource/data"
    messages = json.loads((data / "cooking_overlay.json").read_text(encoding="utf8"))["messages"]
    assert [reason for reason, ending in ENDINGS.items() if not all(messages.get(ending.text) or [""])] == []


def test_all_client_languages_translate_overlay_and_keep_error_context(monkeypatch):
    from obsyc.agent.action.recipe_explore import finish_batch
    from unittest.mock import Mock

    for lang in ("vi-VN", "en-US", "zh-TW", "ja-JP", "ko-KR"):
        monkeypatch.setattr("obsyc.agent.cooking.text.mxu_config", lambda root: {"settings": {"language": lang}})
        t = CookingText.load()
        assert t.words
        assert "item 123" in t.detail("item 123")
        assert t("正在检查厨具和食材") != "正在检查厨具和食材"
        output = []
        finish_batch(Mock(stopped=False), output.append, "批量解锁", "未发现待掌握菜谱", 4, 2, t=t)
        assert output and "4" in output[-1] and "2" in output[-1]
        assert "批量解锁" not in output[-1]


def test_release_cooking_names_match_source_for_all_languages(monkeypatch, tmp_path):
    import shutil
    import release

    data = tmp_path / "resource/data"
    data.mkdir(parents=True)
    shutil.copy(release.ROOT / "resource/data/cooking_overlay.json", data)
    release.write_cooking_names(tmp_path)
    bundle = json.loads((data / "cooking_overlay.json").read_text(encoding="utf8"))
    packed = json.loads((data / "cooking_names.json").read_text(encoding="utf8"))
    for lang in bundle["languages"]:
        monkeypatch.setattr("obsyc.agent.cooking.text.mxu_config", lambda root: {"settings": {"language": lang}})
        monkeypatch.setattr("obsyc.agent.cooking.text.app_root", lambda: release.ROOT)
        source = CookingText.load()
        monkeypatch.setattr("obsyc.agent.cooking.text.app_root", lambda: tmp_path)
        installed = CookingText.load()
        assert packed[lang]
        for name in packed[lang].keys() | bundle["messages"].keys():
            assert installed(name) == source(name)


def test_overlay_templates_keep_all_placeholders():
    from string import Formatter

    def fields(value):
        return sorted(key for _, key, _, _ in Formatter().parse(value) if key)

    data = Path(__file__).resolve().parents[1] / "resource/data"
    bundle = json.loads((data / "cooking_overlay.json").read_text(encoding="utf8"))
    for source, row in bundle["messages"].items():
        assert len(row) == len(bundle["languages"])
        translated = [template for template in row if template and template.strip()]
        expected = fields(source) or (fields(translated[0]) if translated else [])
        for template in translated:
            assert fields(template) == expected, source
