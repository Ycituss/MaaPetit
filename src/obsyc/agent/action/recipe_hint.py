"""Show recipe requirements while the user explores cooking recipes."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from typing import Any, cast

import cv2
from obsyc.custom_action import CustomAction

from obsyc.agent.cooking.text import CookingText
from obsyc.agent.cooking.vision import CookingVision
from obsyc.agent.daily.runtime import RESOURCE, Runtime
from obsyc.agent.game_view import DisplayProfile, hud_x, panel_x, parse_game_frame
from obsyc.agent.navigation.models import NavigationError
from obsyc.agent.navigation.controller import is_win32_controller_info
from obsyc.agent.recipe_survey import read_exploration_picker
from obsyc.agent.registration import agent_action
from obsyc.agent.zh_text import normalize_zh_recipe_name


TITLE_ROI = (475, 175, 195, 48)
APPLIANCES = {"pot": "煮锅", "oven": "烤箱", "juicer": "榨汁机"}
QUALITY = {"purple": "特优（紫色）", "gold": "顶级（金色）"}


# Game-localized recipe names, cross-checked by the same recipe ID in
# Japanese and Simplified Chinese and against the bundled appliance/stamina.
# Sources: https://mumu-petitplanet.com/ja/cooking/ and /zh-cn/cooking/
# Names only: the original bundled ingredient and quality rules are unchanged.
JA_RECIPE_NAMES = {
    'あざやかな桃饅頭': '斑斓桃包',
    'おばあちゃんの特製炊き込みご飯': '外婆菜饭',
    'お日様フラワーティー': '和煦花果茶',
    'お祝いのケーキ': '庆祝时刻蛋糕',
    'お米と果物の発酵ジュース': '恬恬米果酿',
    'お米と野菜の発酵ドリンク': '甘蔬米酪',
    'きらめくフルーツパイ': '琉璃水果派',
    'こだわりのミックスグリル': '珍稀什锦烧烤',
    'こだわりのミックスドリンク': '珍稀什锦饮',
    'こだわりの寄せ鍋': '珍稀什锦砂锅',
    'たっぷりトマトのイセエビスープ': '番茄龙虾汤',
    'たっぷり野菜のグリル': '时蔬烧烤派对',
    'とろけるチーズのガーリックパン': '蒜香流心奶面包',
    'ひんやりフルーツ麺': '沁凉水果面',
    'ふわふわオーツミルク': '绵绵麦奶',
    'ぽかぽか太陽ラーメン': '暖暖阳汤面',
    'イセエビの旨辛スープ': '辣龙虾过海',
    'イセエビ鍋': '鲜风龙虾锅',
    'イチゴクリームケーキ': '草莓奶蛋糕',
    'ウニとイセエビのスープ': '海胆龙虾汤',
    'ウニの茶碗蒸し': '刺锅海胆蒸蛋',
    'エビと貝と魚のグリル': '炙鱼烤虾贝',
    'エビと魚のスタミナスープ': '靓仔鱼虾汤',
    'エビと魚のフリッター': '裹裹虾炸鱼',
    'オレンジ香る桃饅頭': '橙香桃包',
    'カニと貝の炒め物': '炒蟹贝',
    'カニのイェンドゥシェン': '珍蟹腌笃鲜',
    'カブトムシ米粉パン': '独角仙米面包',
    'カラフル野菜ジュース': '多彩萃蔬汁',
    'カラプルクラシチュー': '卡拉红汁炖肉',
    'キノコと果物と野菜の串焼き': '蘑菇果蔬烤串',
    'キノコと魚のスープ': '菌菇鲜鱼羹',
    'キノコのスープ': '菌菇汤',
    'キラキラジュース': '绚烂果汁',
    'サクサクフルーツ焼き魚': '果酥烤鱼',
    'シンプルな魚のグリル': '露营方便烤鱼',
    'シーフードドリア': '海烩焗饭',
    'ジンジャークッキー': '姜饼曲奇',
    'スパイシーサルサラップ': '莎莎酱辣卷饼',
    'スポンジケーキ': '麦烘蛋糕',
    'タファのフルーツドリンク': '塔法果一杯',
    'チャカラカのクラムチャウダー': '恰卡贝羹',
    'トマトとタケノコのボルシチ': '番笋红宋汤',
    'トマトのフライドフィッシュピザ': '番茄炸鱼披萨',
    'トマト入りハッシュドポテト': '番茄烤薯饼',
    'ドラゴンフルーツとマンゴーのシャーベット': '火龙果芒酪酪',
    'ナスとトマトのピリ辛ご飯': '茄茄擂辣饭',
    'ナスのサクサクはさみ揚げ': '酥脆茄盒',
    'ナチュラルサラダ': '天然沙拉',
    'ニンジンと肉の煮込み': '胡萝卜炖肉',
    'ハンバーグのせ蒸し卵': '肉饼蒸蛋',
    'バンブーアップルスラッシー': '竹香苹果冰',
    'パイナップルと魚の串焼き': '菠香煨鱼串',
    'パイナップルリゾット': '菠萝烩饭',
    'パインキャロットジュース': '烈火萝萝',
    'フルーツたっぷりドーナツ': '百果甜甜圈',
    'フルーツとシーフードのラクサ': '鲜果叻沙海鲜',
    'フルーツと野菜のサラダ': '果蔬沙拉',
    'フルーツパーティー1号': '树果一号派对',
    'フルーツ香る小麦ミルク': '漫香果麦奶',
    'フルーティーポップコーン': '果味爆米花',
    'フローラルフルーツミルク': '花果罐罐奶',
    'ブルーベリーのずっしりパンケーキ': '蓝莓厚乳松饼',
    'ブルーベリー入り桃饅頭': '蓝莓桃包',
    'ヘシャのフルーツブレンド': '禾夏果一杯',
    'ヘシャのフルーツ甘酒': '禾夏果米酿',
    'ヘシャ米の小麦ミルク': '禾夏米麦奶',
    'ヘルシー満点サラダ': '健康金玉沙拉',
    'ベリーのミックスボウル': '莓果拌拌碗',
    'ベリーフラワーミルク': '莓莓花乳',
    'ライスプディング': '烤米布丁',
    'ワッフルフルーツティー': '甜饼果茶',
    '三色フルーツのミーガオ': '三色果米糕',
    '三色野菜のドリア': '三色蔬焗饭',
    '具だくさん煮込み': '满满大烩菜',
    '冬虫夏草の薬膳スープ': '冬虫夏草煲',
    '厳選野菜の小麦ミルク': '珍蔬麦饮',
    '地三鮮': '地三鲜',
    '基本のミーガオ': '香米糕',
    '太陽のパインケーキ': '阳光菠菠蛋糕',
    '家庭のミックスグリル': '家常什锦烧烤',
    '家庭のミックスドリンク': '家常什锦饮',
    '家庭の寄せ鍋': '家常什锦砂锅',
    '山盛り野菜のマッシュポテト': '蔬山土豆泥',
    '幻のとろけるドラゴンフルーツケーキ': '梦幻流心火蛋糕',
    '幻のとろけるパイナップルタルト': '梦幻流心菠萝挞',
    '幻のイチゴクリームケーキ': '梦幻草莓奶蛋糕',
    '幻のウニのジャングルフィースト': '梦幻海胆丛林筵',
    '幻のエビと魚づくし': '梦幻海岸虾鱼筵',
    '幻のガーリックイセエビ': '梦幻奇迹蒜龙虾',
    '幻のガーリックシーフードカレー': '梦幻蒜蓉海鲜咖',
    '幻のキャベツ春巻き': '梦幻卷心仙春卷',
    '幻のコテージパイ': '梦幻冲击土豆派',
    '幻のシーフード焼き': '梦幻海贝海鲜烩',
    '幻のスターベリーパイ': '梦幻星莓漫游派',
    '幻のトマトラーメン': '梦幻番茄汤汁面',
    '幻のナスの肉詰めの宴': '梦幻茄鲞丸子宴',
    '幻のニンジンポタージュ': '梦幻胡萝卜浓汤',
    '幻のパッションフルーツ山盛りドリンク': '梦幻百香溢满杯',
    '幻のファミリータコス': '梦幻全家福塔可',
    '幻のミックスグリル': '梦幻什锦烧烤',
    '幻のミックスドリンク': '梦幻什锦饮',
    '幻のメロンベリージュース': '梦幻甜瓜莓梦汁',
    '幻のリフレッシュサラダ': '梦幻舒身沙拉',
    '幻の三彩魚料理': '梦幻三仙过海鱼',
    '幻の寄せ鍋': '梦幻什锦砂锅',
    '幻の旨辛海鮮チャーハン': '梦幻炝爆辣鲜饭',
    '幻の果物とエビのグリルプレート': '梦幻水果烤虾拼盘',
    '幻の海鮮寿司': '梦幻鱼鲜寿司',
    '幻の激辛ガーリックカニ煮込み': '梦幻蒜辣蟹肉煲',
    '幻の馥郁たる野菜の宴': '梦幻锦绣香蔬宴',
    '幻の魚と野菜の二色盛り': '梦幻双色升鱼筵',
    '幻の麦香るメガバーガー': '梦幻麦千层汉堡',
    '幻の黄金チャーハン': '梦幻金玉满堂饭',
    '彩りフルーツのまぜご飯': '多果流彩捞饭',
    '彩り野菜のピザ': '田园蔬荟披萨',
    '意気羊々ケーキ': '羊羊得意糕',
    '新春のお団子': '新春汤圆',
    '新春の餃子': '新春饺子',
    '旬の魚のスープ': '时鱼汤',
    '果物のジューシー串焼き': '炽汁多果烤串',
    '海辺風串焼き': '海岸风情烤串',
    '海鮮たっぷりラーメン': '海鲜大铺面',
    '海鮮粥': '海鲜粥',
    '海鮮蒸し': '蒸海鲜',
    '潮汐ヨーグルト': '潮汐优格',
    '潮風のピザ': '美味海风披萨',
    '無限キャベツのぽかぽか鍋': '无限卷心暖汤锅',
    '爆裂キノコステーキ': '轰炸大菇肉',
    '特大手巻き寿司': '握鱼大手卷',
    '田舎風粥': '乡野粥',
    '福徳円満のスープ': '年有余庆羹',
    '穀物粥': '谷物粥',
    '綿雲クッキー': '云朵小饼干',
    '至高の宴のシェアドリンク': '奇迹盛宴畅饮桶',
    '至高の宴のスイーツタワー': '奇迹盛宴甜点塔',
    '至高の宴の串揚げ丼': '奇迹盛宴炸串碗',
    '至高の宴の壺スープ': '奇迹盛宴瓦罐汤',
    '至高の宴の大串焼き': '奇迹盛宴大烤串',
    '至高の宴の大鍋煮込み': '奇迹盛宴大锅炖',
    '至高の宴の強火プレート': '奇迹盛宴极火炒',
    '至高の宴の豊作祝いごはん': '奇迹盛宴丰年饭',
    '花香るメロンパイ': '花香蜜瓜派',
    '謎のお茶': '神秘的茶',
    '謎のジュース': '神秘的果汁',
    '謎のパン': '神秘的烘焙',
    '謎の料理': '神秘的菜',
    '貝粥': '拾贝粥',
    '赤房の桃饅頭': '红穗绛桃包',
    '野菜とキノコの餅入り麺': '年糕蔬菇面',
    '野菜と果物のスープ': '四时蔬果汤',
    '野菜ジュース': '青蔬果汁',
    '野菜炒め': '炒鲜蔬',
    '野菜麺': '乡蔬小麦面',
    '雪景色のベリーケーキ': '鲜莓慕雪蛋糕',
    '香ばしい小麦のケーキ': '原香醇麦蛋糕',
    '香り高いフルーツティー': '馥郁瓜果茶',
    '魚とタケノコのスープ': '鲜笃鱼汤',
    '魚と果物のシチュー': '果香鱼壶',
    '魚と野菜のムニエル': '蔬风烤鱼',
    '魚のキラキラ炊き込みご飯': '晶彩蒸鱼饭',
    '魚のクレイポットライス': '鱼香焗饭',
    '魚のトマト煮': '汤汁番茄鱼',
    '魚介と野菜の大盛りラーメン': '鱼蔬大拉面',
    '鮮やかなフローラルメロンティー': '甜瓜珍色花茶',
}

def _recipe_text_key(text: str) -> str:
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text)).casefold()


# Exact variant observed in the Japanese exploration picker (OCR 2026-12-22).
# Do not normalize all hiragana/katakana or use fuzzy recipe matching.
JA_RECIPE_OCR_ALIASES = {
    "トマト入リハッシュドポテト": "番茄烤薯饼",
    "へシャ米の小麦ミルク": "禾夏米麦奶",
    "スパイシーサルサラッフ": "莎莎酱辣卷饼",
}
JA_RECIPE_ALIASES = {
    key: canonical
    for title, canonical in (JA_RECIPE_NAMES | JA_RECIPE_OCR_ALIASES).items()
    for key in (_recipe_text_key(title), normalize_zh_recipe_name(_recipe_text_key(title)))
}
JA_DISPLAY_NAMES = {v: k for k, v in JA_RECIPE_NAMES.items()}


def recipe_key(text: str) -> str:
    cleaned = _recipe_text_key(text)
    return JA_RECIPE_ALIASES.get(cleaned, normalize_zh_recipe_name(cleaned))


def recipe_title_from_hits(hits) -> str:
    """Combine two OCR lines only when the full Japanese title is verified."""
    if not hits:
        return ""
    strong = [h for h in hits if h.score >= .75]
    for h in strong:
        if _recipe_text_key(h.text) in JA_RECIPE_ALIASES:
            return cast(str, h.text)
    if len(strong) == 2:
        joined = "".join(h.text for h in sorted(strong, key=lambda h: (getattr(h, "box", (0, 0))[1], getattr(h, "box", (0, 0))[0])))
        if _recipe_text_key(joined) in JA_RECIPE_ALIASES:
            return cast(str, joined)
    return cast(str, max(hits, key=lambda hit: hit.score).text)


JA_INGREDIENT_LABELS = {'黄瓜': 'キュウリ', '黄色水果': '黄色い果物', '黄色蔬菜': '黄色い野菜', '火龙果': 'ドラゴンフルーツ', '茄子': 'ナス', '海胆': 'ウニ', '海鱼': '海魚', '海鲜': '海鮮', '蟹类': 'カニ類', '牛油果': 'アボカド', '玉米': 'トウモロコシ', '胡萝卜': 'ニンジン', '小麦': '小麦', '水果类': '果物類', '水果类/鲜花': '果物類／花', '水稻': 'イネ', '仙人掌果': 'サボテンの実', '素菜/荤菜': '野菜料理／肉料理', '草莓': 'イチゴ', '大蒜': 'ニンニク', '谷物类': '穀物類', '淡水鱼': '淡水魚', '蛋': '卵', '竹笋': 'タケノコ', '甜瓜': 'メロン', '土豆': 'ジャガイモ', '肉': '肉', '番茄': 'トマト', '百香果': 'パッションフルーツ', '李子': 'スモモ', '卷心菜': 'キャベツ', '芒果': 'マンゴー', '苹果': 'リンゴ', '菠萝': 'パイナップル', '蔬菜类': '野菜類', '辣椒': 'トウガラシ', '奶': 'ミルク', '红色水果': '赤い果物', '红色蔬菜': '赤い野菜', '绿色水果': '緑の果物', '绿色蔬菜': '緑の野菜', '荤菜': '肉料理', '蓝色水果': '青い果物', '蓝莓': 'ブルーベリー', '蘑菇': 'キノコ', '虾类': 'エビ類', '贝类': '貝類', '鱼类': '魚類', '鲜花': '花', '龙虾': 'イセエビ'}

def japanese_recipe_card(recipe, text):
    key = _recipe_text_key(text)
    if JA_RECIPE_ALIASES.get(key) != recipe["name"]:
        return recipe_card(recipe)
    title = JA_DISPLAY_NAMES[recipe["name"]]
    appliance = {"pot": "鍋", "oven": "オーブン", "juicer": "ミキサー", "any": "任意の調理器具"}.get(recipe["appliance"])
    lines = [title]
    if appliance:
        lines.append(f"調理器具：{appliance}")
    if not recipe["ingredients"]:
        return "\n".join(lines + ["確認済みの配合情報なし"])
    for slot in recipe["ingredients"]:
        quality = {"purple": "紫品質", "gold": "金品質"}.get(slot["quality"])
        lines.append(f"{JA_INGREDIENT_LABELS.get(slot['label'], slot['label'])} ×1" + (f"  {quality}" if quality else ""))
    note = recipe.get("note") or ""
    if "获得" in note or "解锁" in note:
        lines.append(note)  # Preserve unlocalized unlock conditions.
    return "\n".join(lines)



# UI-only localization. OCR keys, histories, quality and cooking logic retain
# their original canonical data. The desktop's language controls the overlay.
def recipe_overlay_japanese():
    try:
        from obsyc.agent.client_config import mxu_config
        from obsyc.paths import app_root
        cfg = mxu_config(app_root()) or {}
        settings = cfg.get("settings", {})
        return isinstance(settings, dict) and str(settings.get("language", "")).lower().replace("_", "-").startswith("ja")
    except (OSError, ValueError, TypeError, AttributeError):
        return False


JA_OVERLAY_WORDS = {
    "查找简单待掌握菜谱":"簡単料理の未習得レシピを検索",
    "查找招牌待掌握菜谱":"看板料理の未習得レシピを検索",
    "查找宴客待掌握菜谱":"饗宴料理の未習得レシピを検索",
    "核对简单菜谱":"簡単料理のレシピを確認",
    "核对招牌菜谱":"看板料理のレシピを確認",
    "核对宴客菜谱":"饗宴料理のレシピを確認",
    "等待选择菜谱":"レシピ選択待ち","等待进入烹饪界面":"料理画面待ち",
    "请在普通烹饪中选中一道待掌握菜谱":"料理一覧から未習得のレシピを選択してください",
    "请打开烹饪界面，识别后自动继续":"料理画面を開くと自動で続行します",
    "请打开烹饪界面并选择待掌握菜谱":"料理画面を開き、未習得レシピを選択してください",
    "暂无匹配的本地配方":"一致する配合データがありません",
    "暂无可确认的解锁资料":"確認済みの解放情報がありません",
    "正在检查厨具和食材":"調理器具と食材を確認中",
    "正在自动继续":"自動で続行中","正在复核结算菜名":"結果の料理名を再確認中",
    "食材上限":"食材品質上限","食材品质上限":"食材品質上限",
    "批量解锁":"一括レシピ探索","自由烹饪":"フリーモード",
    "分类尚未达到解锁等级，跳过整类。":"の解放レベル未到達のためスキップ",
    "分类未解锁":"カテゴリ未解放","本屏为等级锁定菜谱，跳过":"このページはレベル制限のためスキップ",
    "本屏没有待掌握菜谱":"このページに未習得レシピはありません",
    "识别可用食材":"使用可能な食材を確認","准备盘点食材":"食材の確認を準備中",
    "盘点中断":"食材確認を中断","盘点":"食材確認","正在核对":"確認中",
    "正在切换到":"切り替え中：","切换到":"切り替え：",
    "已领取产物，未确认解锁":"料理は獲得済み、レシピ解放は未確認",
    "保留尝试记录，继续下一道":"試行記録を保持し、次の料理へ",
    "清空槽位并重新配料":"食材枠を空にして再選択",
    "本轮待掌握菜谱已处理完":"今回の未習得レシピの処理完了",
    "当前没有更多可解锁菜谱":"現在解放できるレシピはこれ以上ありません",
    "未发现待掌握菜谱":"未習得レシピは見つかりませんでした",
    "当前库存和设置下无可解锁菜谱":"現在の在庫・設定では解放できるレシピがありません",
    "已达到本次制作上限":"今回の調理回数上限に到達",
    "本轮候选已处理完":"今回の候補レシピの処理完了",
    "无法保存已掌握菜谱，暂停以免重复制作":"習得記録を保存できないため重複調理を防止して停止",
    "探索页面发生变化，停止操作。":"料理探求画面が変化したため停止しました。",
    "未确认制作条件。":"調理条件を確認できませんでした。",
    "制作结果未确认，停止继续投料。":"調理結果を確認できないため停止しました。",
    "未明确识别到「可烹饪1份」":"1回分であることを確認できません",
    "已取消制作":"調理を中止しました",
    "未能确认食材槽已清空，本菜不再继续投料。":"食材枠が空になったことを確認できないため調理を停止しました。",
    "厨具切换或收起失败，请检查底部厨具选择栏。":"調理器具の切り替えを確認できません。下部の器具選択欄を確認してください。",
    "食材槽数量与本次选择不符。":"選択した食材数が一致しません。",
    "食材分类发生变化。":"食材カテゴリが変化しました。",
    "库存变化或数量未确认。":"在庫または数量の変化を確認できません。",
    "分类或食材位置已变化。":"カテゴリまたは食材位置が変化しました。",
    "未能点击食材。":"食材を選択できませんでした。",
    "开始烹饪的点击未成功。":"調理開始を押せませんでした。",
    "未允许自动消耗紫色或金色食材。":"紫・金品質の自動消費は許可されていません。",
    "食材超过本次自动投料上限。":"食材品質が今回の上限を超えています。",
    "请在菜谱列表或自由烹饪界面启动该模式。":"料理一覧またはフリーモードでこの機能を開始してください。",
    "未确认已进入自由烹饪。":"フリーモードへの移動を確認できませんでした。",
    "请在菜谱列表选中一道待掌握的菜谱。":"料理一覧で未習得レシピを選択してください。",
    "请选中一道待掌握的菜谱后启动自动探索。":"未習得レシピを選択してから自動探索を開始してください。",
    "菜谱选择发生变化，取消本次选料。":"選択レシピが変化したため食材選択を中止しました。",
    "当前选中菜谱有变化，已取消点击。":"選択レシピが変化したためクリックを中止しました。",
    "点击「探索菜肴」未成功。":"「調理してみる」を押せませんでした。",
    "配方或解锁资料尚不完整":"配合または解放情報が不足しています",
    "需先获取食谱（邻友或任务解锁）":"ご近所さんやタスクからレシピ入手が必要です",
    "本轮找到":"今回の確認数：","未识别到":"認識できません：","没有可用库存":"使用可能な在庫がありません",
    "请查看上方未选用原因":"選択されなかった理由を確認してください",
    "无法自动探索":"自動探索できません","需要":"必要：","当前":"現在の","要求":"条件：",
    "待掌握":"未習得","已掌握":"習得済み","已完成":"完了","跳过":"スキップ",
    "首次制作":"初回制作","获得物品":"アイテムゲット","探索成功":"料理成功","投料":"食材選択",
    "煮锅":"鍋","烤箱":"オーブン","榨汁机":"ミキサー","特优（紫色）":"紫品質","顶级（金色）":"金品質",
    "白色":"白品質","蓝色":"青品質","紫色":"紫品質","金色":"金品質",
    "小麦":"小麦","水稻":"イネ","稻米":"イネ","瘦小":"小さな","其他":"その他","全部":"全部","谷物":"穀物",
    "水生生物":"魚類","海岸生物":"沿岸生物","水果类":"果実類","鲜花":"花","蔬菜类":"野菜類",
    "简单":"簡単","招牌":"看板","宴客":"饗宴","分类":"カテゴリ","菜谱":"レシピ","厨具":"調理器具",
    "食材品质":"食材品質","已记录":"確認済み","已找到":"確認済み","解锁":"解放","未确认":"未確認",
    "份食材":"食材","数量":"数量","可用食材":"使用可能な食材","组":"組",
}


def recipe_overlay_text(text, japanese=False):
    if not japanese:
        return text
    # Full templates first, then single-pass longest-match substitution of the
    # canonical names/labels and simple status terms. Never transform OCR.
    patterns = (
        (r"正在进入「([^」]+)」的选料页", r"「\1」の食材選択画面へ移動中"),
        (r"正在寻找第 (\d+/\d+) 份食材", r"食材を探しています（\1）"),
        (r"在「([^」]+)」寻找([^·\n]+)", r"「\1」から\2を検索中 "),
        (r"再次确认「([^」]+)」中的([^\n]+)", r"「\1」の\2を再確認中"),
        (r"第 (\d+) 屏", r"\1ページ目"),
        (r"(\d+) 道", r"\1品"),
        (r"(\d+)星", r"★\1"),
        (r"第 (\d+/\d+) 张", r"\1枚目"),
        (r"已记录 (\d+) 组可用食材", r"使用可能な食材 \1組を確認済み"),
        (r"已找到 (\d+) 道待掌握菜谱", r"未習得レシピ \1品を確認済み"),
        (r"本轮找到 (\d+) 道待掌握菜谱", r"今回の未習得レシピ \1品"),
        (r"解锁 (\d+) 道 · 跳过 (\d+) 道", r"解放 \1品 · スキップ \2品"),
    )
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)
    translations = JA_INGREDIENT_LABELS | JA_OVERLAY_WORDS | JA_DISPLAY_NAMES
    rx = re.compile("|".join(re.escape(phrase) for phrase in sorted(translations, key=len, reverse=True)))
    return rx.sub(lambda match: translations[match.group(0)], text)


def recipe_card(recipe: dict[str, Any], t: CookingText = CookingText()) -> str:
    appliance = APPLIANCES.get(recipe["appliance"])
    header = t(recipe["name"]) + (f"  ·  {t(appliance)}" if appliance else "")
    note = recipe.get("note") or ""
    if not recipe["ingredients"]:
        return f"{header}\n{t(note or '暂无可确认的解锁资料')}"
    lines = [header]
    for slot in recipe["ingredients"]:
        quality = QUALITY.get(slot["quality"])
        lines.append(f"{t(slot['label'])} ×1" + (f"  {t(quality)}" if quality else ""))
    if "获得" in note or "解锁" in note:
        lines.append(t(note))
    return "\n".join(lines)


def overlay_frame(frame, profile):
    if frame is None or frame.ndim != 3 or not frame.size:
        return None
    try:
        viewport, valid = parse_game_frame(frame, profile)
    except NavigationError:
        return None
    if profile == DisplayProfile.FULLSCREEN or viewport.is_ultrawide or viewport.left > 0:
        # 21:9 frames are squeezed into the 1280x720 reference frame just like
        # 16:10 ones; a plain aspect check would reject them outright.
        return viewport.normalize(valid)
    height, width = frame.shape[:2]
    if abs(width / height - 16 / 9) > 0.025:
        return None
    if (width, height) == (1280, 720):
        return frame
    return cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)


def dish_title_roi(roi, sx, sy, *, picker=False):
    """The picker header sits on the left HUD; the selected dish is on the centre panel."""
    x, y, w, h = roi
    left = hud_x(x, sx) if picker else panel_x(x, sx)
    top = round(y * sy)
    bottom = y + h if picker else round(360 + (y+h-360)*sy)
    return left, top, round(w*sx), bottom-top


def exploration_teal_ratio(frame, vision: CookingVision, roi, anchor: int) -> float:
    """Cheap visual prefilter; an OCR label is still required for recognition."""
    x, y, w, h = vision.hud_roi(roi, vertical_anchors=(anchor,))
    if not (frame.ndim == 3 and 0 <= x < x + w <= frame.shape[1] and 0 <= y < y + h <= frame.shape[0]):
        return 0.0
    hsv = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
    teal = ((hsv[:, :, 0] >= 80) & (hsv[:, :, 0] <= 105)
            & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 120))
    return float(teal.mean())


def read_dish(
    runtime: Runtime, vision: CookingVision, frame, *, horizontal_scale: float = 1.0, vertical_scale: float = 1.0,
) -> str:
    normalized = overlay_frame(frame, runtime.display_profile)
    if normalized is None:
        return ""

    def read_roi(roi):
        x, y, width, height = dish_title_roi(
            roi, horizontal_scale, vertical_scale, picker=roi != TITLE_ROI)
        title = normalized[y:y + height, x:x + width]
        title = cv2.resize(title, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        hits = runtime.ocr(frame=title, roi=(0, 0, title.shape[1], title.shape[0]))
        return recipe_title_from_hits(hits)

    if vision.detect_explore_button(normalized):
        return cast(str, read_roi(TITLE_ROI))
    if vision.detect_cook_button(normalized):
        dish = read_exploration_picker(read_roi)
        if dish:
            return cast(str, dish)

    elif exploration_teal_ratio(normalized, vision, (129, 10, 98, 27), 0) >= .20:
        # The picker banner stays teal even when the start button is disabled.
        dish = read_exploration_picker(read_roi, japanese_only=True)
        if dish:
            return cast(str, dish)

    # Avoid OCR on every non-cooking poll: the exploration button is teal.
    if exploration_teal_ratio(normalized, vision, (1030, 632, 230, 72), 720) < .20:
        return ""

    def hud_has_label(roi, label, anchor):
        x, y, width, height = vision.hud_roi(roi, vertical_anchors=(anchor,))
        crop = normalized[y:y+height, x:x+width]
        if not crop.size:
            return False
        zoom = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        hits = runtime.ocr(frame=zoom, roi=(0, 0, zoom.shape[1], zoom.shape[0]))
        return any(h.score >= .75 and recipe_key(h.text) == recipe_key(label) for h in hits)

    if (hud_has_label((1038, 12, 115, 35), "料理スキル", 0)
            and hud_has_label((1030, 632, 230, 72), "調理してみる", 720)):
        return cast(str, read_roi(TITLE_ROI))
    return ""


@agent_action("obsyc.recipe_hint")
class RecipeHintAction(CustomAction):
    def run(self, context, argv):
        return self.run_overlay(context)

    def run_overlay(self, context):
        runtime = Runtime(context)
        controller = runtime.controller
        info = controller.info
        if sys.platform != "win32" or not is_win32_controller_info(info):
            runtime.log("菜谱解锁提示需要连接 Windows 游戏窗口。")
            return False

        from obsyc.agent.recipe_hint_window import (
            Overlay, configure_dpi, game_exists, game_is_foreground, restore_dpi, service_messages,
        )

        t = CookingText.load()
        recipes_path = RESOURCE / "data" / "cuisine_recipes.json"
        data = json.loads(recipes_path.read_text(encoding="utf-8"))
        recipes = {recipe_key(recipe["name"]): recipe for recipe in data}
        scale = {"value": 1.0, "vertical": 1.0}
        vision = CookingVision(horizontal_scale_fn=lambda: scale["value"], vertical_scale_fn=lambda: scale["vertical"])

        def read_text(crop):
            image = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            hits = runtime.ocr(frame=image, roi=(0, 0, image.shape[1], image.shape[0]))
            return max(hits, key=lambda hit: hit.score).text if hits else ""

        hwnd = info["hwnd"]
        prev_dpi = configure_dpi()
        japanese = recipe_overlay_japanese()
        overlay = None
        previous = ""
        waiting = True
        try:
            overlay = Overlay()
            runtime.log("菜谱解锁提示已启动。请切到游戏并选择「待掌握」菜肴。")
            while not runtime.stopped and game_exists(hwnd):
                service_messages()
                if not game_is_foreground(hwnd):
                    overlay.hide()
                    previous = ""
                    runtime.sleep(0.15)
                    continue
                captured = controller.post_screencap().wait()
                raw = controller.cached_image if captured.succeeded else None
                if raw is not None:
                    try:
                        from obsyc.agent.game_view import require_game_frame
                        viewport = require_game_frame(raw, runtime.display_profile)
                        scale.update(value=viewport.horizontal_scale, vertical=viewport.vertical_scale)
                    except NavigationError:
                        scale.update(value=1.0, vertical=1.0)
                frame = overlay_frame(raw, runtime.display_profile) if raw is not None else None
                text = read_dish(runtime, vision, frame, horizontal_scale=scale["value"], vertical_scale=scale["vertical"])
                if waiting and not text and frame is not None and frame.size:
                    view = frame
                    capability_x = hud_x(1038, scale["value"])
                    capability_w = max(1, round((1153 - 1038) * scale["value"]))
                    capability = recipe_key(read_text(
                        view[12:47, capability_x:capability_x + capability_w]))
                    if (vision.detect_cook_button(view) or vision.detect_explore_button(view)
                            or any(label in capability for label in ("烹饪能力", "料理スキル"))):
                        waiting = False
                    elif game_is_foreground(hwnd) and not runtime.stopped:
                        overlay.display(hwnd, recipe_overlay_text(t("等待进入烹饪界面\n请打开烹饪界面并选择待掌握菜谱"), japanese))
                        runtime.sleep(0.5)
                        continue
                if text:
                    waiting = False
                key = recipe_key(text)
                if key and key == previous and game_is_foreground(hwnd) and not runtime.stopped:
                    recipe = recipes.get(key)
                    if recipe:
                        card = japanese_recipe_card(recipe, text) if japanese else recipe_card(recipe, t)
                    else:
                        card = f"{text}\n{t('暂无匹配的本地配方')}"
                    overlay.display(hwnd, recipe_overlay_text(card, japanese))
                else:
                    overlay.hide()
                previous = key
                runtime.sleep(0.2)
        finally:
            if overlay is not None:
                overlay.close()
            restore_dpi(prev_dpi)
        return True
