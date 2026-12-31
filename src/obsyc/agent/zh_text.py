"""Zero-dependency Traditional-to-Simplified Chinese & zh-TW regional OCR normalization.

Registration-free module shared by `daily/runtime.py`, `fish_rarity.py`, `creature_catalog.py`,
`fishing_vision.py`, `ui_overlays.py`, `harvest_vision.py`, `stamina/vision.py`,
`network_recovery.py`, `recipe_survey.py`, `daily/ui.py`, `daily/catalog.py`,
`action/assist/`, and action modules.

Design goals:
- Keep raw `OCRHit.text` intact for diagnostics, UIDs, English text, and custom player names.
- Normalize Traditional Chinese glyphs and verified official zh-TW regional terms (sourced from
  HoYoverse `zh-tw` announcements, `client/src/data/handbook/*.json`, and gameta.gg `zh-hant`
  game data) to Obsyc's canonical Simplified Chinese keywords during text matching.
- Never alter canonical Simplified Chinese keywords or ASCII / English strings.
"""
from __future__ import annotations

import re

# Parallel Traditional -> Simplified character table (966 verified mappings,
# covering all `fish_rarity._TRAD_TO_SIMP` entries plus game UI, dialogue, handbook,
# recipe, crop, and system-modal vocabulary across zh-TW).
_TRAD_CHARS = (
    "丟並亂亞佇佈佔併來係俠倉個們倫側偵偽傑傘備傳傷傾僅價儀億儘償優儲兇兌兒內兩冊冪凈凍別刪則剎剛剝創劃劇劍劑勁動務勝勢勵勻匯區協卻參"
    "叢吳員問啓啟喚單嗆嗎嗚嘗嘮噴嚇嚕嚴囉國圍園圓圖團執堅報場塊塗墊墻壓壘壞壯壺壽夠夢夥夾奧婦嬌學宮實寧審寫寬寵寶將專尋對導屆層屬島嶺"
    "嶼巖帥師帳帶幀幣幫幹幾庫廚廠廣廳張強彈彌彎彙彥彿後徑從復徹悶惡愛態慣慮慶憊憑憶應懲懶懷懸戰戲戶拋捲掃掛採換揮損搖搶摯撈撫撲撻撿擁"
    "擇擊擋擔據擠擬擴擷擺擻擾攏攔攜攝攢攤攪敗數斂斕斬斷於時晝暈暉暢暫暱曆曉曠曬書會東柵桿梔條棄棟棧棲業極榮構槍樁樂標樣樸樹橋機橢橫檔"
    "檢檯檳檻櫃櫥櫻欄權歐歡歲歷歸殘殺殼氣氾決沒沖況洩涼淨淵淺減渦測湊湧湯準溝溫滄滅滯滲滾滿漁漢漣漲漸漿潔潛潤潰澆澗澤澱濃濕濤濫濱濾瀏"
    "瀕瀝瀰灑灘灣災為烏無煙煥熒熗熱熾燈燉燒燜營燦燭燴爍爐爛爭爲爺爾牆牽犧狀猶猻獅獎獨獲獵現瑩瑪璣環產畢畫異當疊療癮發皚皺盜盞盡監盤眾"
    "睜瞭矯碩確碼磚磯礎礙礦礫祕禍禦禮禿種稱穀積穩穫窮競筆筍節範築篤篩簍簡簽簾籃籤糧糾紀約紅紉紋納紐純紗紙級紛細終組絆結絕絡絢給絨統絲"
    "絳綁經綜綠綫維網綴綺綻綿緊緋緒線締緣編緩緯練緹縫縮縱總績織繞繡繩繪繫繭繳繼繽續纖罰罵罷羅羈羣義習翹聞聯聲聳職聽脅脈脫脹腦腳膚膠膩"
    "膽臉臟臥臨臺與興舉舊艷莧華萊萬葉葷蒼蓋蓮蔔蔥蔭蕁蕩薈薑薦薩藍藝藥藷蘆蘊蘋蘭蘿處虛號蛺蛻蝕蝦蝸螞螢蟄蟲蟶蟻蠶蠻衆術衛衝裏補裝裡製複"
    "褲襪襲見規視親覺覽觀觸訂計訊討訓託記訟訪設許訴診註詐評詞詠詢試詮話該詳誌認誕誘語誠誤說説誰課誹誼調談請論諾謂謗講謝謠謹謾證識譜譯"
    "議護譽讀變讓讚豎豐豔豬貍貓貝負財貨販貪貫責貴貶買費貼賀資賞賣賦質賬賭賴賺購賽贈贊贏趕趨跡踐蹟蹤躉躍車軌軍軒軟軸較載輔輕輝輪輯輸輻"
    "轉轟辦辭農迴這連週進遊運過達違遙遜遞遠適遲遷選遺邁還邊邏郵鄉鄭鄰醃醜醫醬釀釁釋釐釘針釣鈍鈕鈴鉀鉆鉗鉤銀銅銘銜銳銷銼鋪鋸錄錐錘錢錦"
    "錨錯錶鍋鍬鍵鍾鎖鎬鎮鏈鏟鏡鐘鐵鐺鑑鑒鑰鑷鑽長門閃閉開閑閒間閘閥閱閲閾闊闔關陣陰陳陸陽隊階隕際隨險隱隻雖雙雛雜雞離難雲電霧靈靚靜鞦"
    "韆韌韓韻響頁頂項順須預頑頓領頭頸頻顆題額顏願類顧顯風飄飛飢飪飯飲飼飽飾餃餅養餑餓餘餚餡館饋饑饒馬駐駛騎騙騷驅驍驕驗驚驛驟髏體髮鬆"
    "鬍鬚鬥鬧魚魨魷鮃鮍鮑鮪鮭鮮鯉鯊鯔鯗鯛鯧鯨鯷鯽鰈鰉鰍鰓鰟鰣鰨鰩鰭鰺鰻鰾鱂鱈鱒鱔鱖鱗鱧鱷鱸鳥鳳鳴鴉鴛鴦鴻鵑鵝鵲鶴鷹鸚鹹鹽麗麥麪麵麼黃"
    "點齊齒齡龍龜"
)
_SIMP_CHARS = (
    "丢并乱亚伫布占并来系侠仓个们伦侧侦伪杰伞备传伤倾仅价仪亿尽偿优储凶兑儿内两册幂净冻别删则刹刚剥创划剧剑剂劲动务胜势励匀汇区协却参"
    "丛吴员问启启唤单呛吗呜尝唠喷吓噜严罗国围园圆图团执坚报场块涂垫墙压垒坏壮壶寿够梦伙夹奥妇娇学宫实宁审写宽宠宝将专寻对导届层属岛岭"
    "屿岩帅师帐带帧币帮干几库厨厂广厅张强弹弥弯汇彦佛后径从复彻闷恶爱态惯虑庆惫凭忆应惩懒怀悬战戏户抛卷扫挂采换挥损摇抢挚捞抚扑挞捡拥"
    "择击挡担据挤拟扩撷摆擞扰拢拦携摄攒摊搅败数敛斓斩断于时昼晕晖畅暂昵历晓旷晒书会东栅杆栀条弃栋栈栖业极荣构枪桩乐标样朴树桥机椭横档"
    "检台槟槛柜橱樱栏权欧欢岁历归残杀壳气泛决没冲况泄凉净渊浅减涡测凑涌汤准沟温沧灭滞渗滚满渔汉涟涨渐浆洁潜润溃浇涧泽淀浓湿涛滥滨滤浏"
    "濒沥弥洒滩湾灾为乌无烟焕荧炝热炽灯炖烧焖营灿烛烩烁炉烂争为爷尔墙牵牺状犹狲狮奖独获猎现莹玛玑环产毕画异当叠疗瘾发皑皱盗盏尽监盘众"
    "睁了矫硕确码砖矶础碍矿砾秘祸御礼秃种称谷积稳获穷竞笔笋节范筑笃筛篓简签帘篮签粮纠纪约红纫纹纳纽纯纱纸级纷细终组绊结绝络绚给绒统丝"
    "绛绑经综绿线维网缀绮绽绵紧绯绪线缔缘编缓纬练缇缝缩纵总绩织绕绣绳绘系茧缴继缤续纤罚骂罢罗羁群义习翘闻联声耸职听胁脉脱胀脑脚肤胶腻"
    "胆脸脏卧临台与兴举旧艳苋华莱万叶荤苍盖莲卜葱荫荨荡荟姜荐萨蓝艺药薯芦蕴苹兰萝处虚号蛱蜕蚀虾蜗蚂萤蛰虫蛏蚁蚕蛮众术卫冲里补装里制复"
    "裤袜袭见规视亲觉览观触订计讯讨训托记讼访设许诉诊注诈评词咏询试诠话该详志认诞诱语诚误说说谁课诽谊调谈请论诺谓谤讲谢谣谨谩证识谱译"
    "议护誉读变让赞竖丰艳猪狸猫贝负财货贩贪贯责贵贬买费贴贺资赏卖赋质账赌赖赚购赛赠赞赢赶趋迹践迹踪趸跃车轨军轩软轴较载辅轻辉轮辑输辐"
    "转轰办辞农回这连周进游运过达违遥逊递远适迟迁选遗迈还边逻邮乡郑邻腌丑医酱酿衅释厘钉针钓钝钮铃钾钻钳钩银铜铭衔锐销锉铺锯录锥锤钱锦"
    "锚错表锅锹键锺锁镐镇链铲镜钟铁铛鉴鉴钥镊钻长门闪闭开闲闲间闸阀阅阅阈阔阖关阵阴陈陆阳队阶陨际随险隐只虽双雏杂鸡离难云电雾灵靓静秋"
    "千韧韩韵响页顶项顺须预顽顿领头颈频颗题额颜愿类顾显风飘飞饥饪饭饮饲饱饰饺饼养饽饿余肴馅馆馈饥饶马驻驶骑骗骚驱骁骄验惊驿骤髅体发松"
    "胡须斗闹鱼鲀鱿鲆鲏鲍鲔鲑鲜鲤鲨鲻鲞鲷鲳鲸鳀鲫鲽鳇鳅鳃鳑鲥鳎鳐鳍鲹鳗鳔鳉鳕鳟鳝鳜鳞鳢鳄鲈鸟凤鸣鸦鸳鸯鸿鹃鹅鹊鹤鹰鹦咸盐丽麦面面么黄"
    "点齐齿龄龙龟"
)

TRAD_TO_SIMP: dict[int, int] = str.maketrans(_TRAD_CHARS, _SIMP_CHARS)

# Verified official zh-TW -> zh-CN UI / system wording aliases applied AFTER `to_simplified()`.
# Ordered longest-first at compile time; chosen to avoid ever colliding with valid zh-CN text.
ZH_UI_REGIONAL_ALIASES: dict[str, str] = {
    # Official HoYoverse / Petit Planet zh-TW UI terms
    "奇物百货": "奇物商城",
    "连线生机值": "联机生机值",
    "点击画面继续": "点击屏幕继续",
    "点击画面领取": "点击屏幕领取",
    "显示滑鼠": "显示鼠标",
    "资源档案": "资源文件",
    "载入中": "加载中",
    "按赞": "点赞",
    "储值": "充值",
    # Official Taiwan system / network / login modal phrasing
    "与伺服器中断连线": "与服务器断开",
    "与伺服器断开": "与服务器断开",
    "伺服器连线失败": "服务器连接失败",
    "伺服器断开": "服务器断开",
    "网路连线异常": "网络连接异常",
    "网路连线失败": "网络连接失败",
    "网路连线中断": "网络连接中断",
    "网路连线已断开": "网络连接已断开",
    "网路异常": "网络异常",
    "网路波动": "网络波动",
    "网路断开": "网络断开",
    "网路中断": "网络中断",
    "网路错误": "网络错误",
    "请检查网路": "请检查网络",
    "重新连线": "重新连接",
    "连线异常": "连接异常",
    "连线失败": "连接失败",
    "连线中断": "连接中断",
    "连线已断开": "连接已断开",
    "连线断开": "连接断开",
    "连线逾时": "连接超时",
    "中断连线": "连接中断",
    "请重新登入": "请重新登录",
    "重新登入": "重新登录",
    "密码登入": "密码登录",
    "扫码登入": "扫码登录",
    "返回登入": "返回登录",
    "伺服器": "服务器",
    "网路": "网络",
    "逾时": "超时",
    "登入": "登录",
    "滑鼠": "鼠标",
    "萤幕": "屏幕",
    "视窗": "窗口",
    "帐号": "账号",
}

_UI_ALIAS_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(ZH_UI_REGIONAL_ALIASES, key=len, reverse=True))
)

# Official zh-TW -> zh-CN crop, ingredient, and cooking dish aliases (applied AFTER `to_simplified()`,
# cross-checked against `client/src/data/handbook/cookingDetails.json` and gameta.gg `zh-hant`).
ZH_RECIPE_AND_CROP_ALIASES: dict[str, str] = {
    # Crops & ingredients
    "马铃薯": "土豆",
    "凤梨": "菠萝",
    "高丽菜": "卷心菜",
    "小黄瓜": "黄瓜",
    "酪梨": "牛油果",
    "菇类": "蘑菇",
    # Dishes whose zh-TW localization differs beyond glyph simplification
    "三色果米制糕点": "三色果米糕",
    "乡村风味粥": "乡野粥",
    "云朵小饼乾": "云朵小饼干",
    "卡拉红酱炖肉": "卡拉红汁炖肉",
    "四季蔬果汤": "四时蔬果汤",
    "塔法果昔": "塔法果一杯",
    "奇迹盛宴大串烧": "奇迹盛宴大烤串",
    "奇迹盛宴串炸碗": "奇迹盛宴炸串碗",
    "家常什锦饮品": "家常什锦饮",
    "恰卡拉卡贝羹": "恰卡贝羹",
    "新春水饺": "新春饺子",
    "梦幻什锦饮品": "梦幻什锦饮",
    "梦幻冲击马铃薯派": "梦幻冲击土豆派",
    "梦幻流心凤梨塔": "梦幻流心菠萝挞",
    "梦幻番茄汤面": "梦幻番茄汤汁面",
    "梦幻草莓奶油蛋糕": "梦幻草莓奶蛋糕",
    "梦幻蒜蓉海鲜咖哩": "梦幻蒜蓉海鲜咖",
    "海岸风情串烧": "海岸风情烤串",
    "综合海鲜面": "海鲜大铺面",
    "炽汁多果串烧": "炽汁多果烤串",
    "珍稀什锦饮品": "珍稀什锦饮",
    "茄茄擂椒饭": "茄茄擂辣饭",
    "草莓奶油蛋糕": "草莓奶蛋糕",
    "凤梨烩饭": "菠萝烩饭",
    "蒜香流心奶油面包": "蒜香流心奶面包",
    "蔬山马铃薯泥": "蔬山土豆泥",
    "蔬食风烤鱼": "蔬风烤鱼",
    "蕈菇果蔬串烧": "蘑菇果蔬烤串",
    "露营简易烤鱼": "露营方便烤鱼",
    "香米制糕点": "香米糕",
}

_RECIPE_ALIAS_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(ZH_RECIPE_AND_CROP_ALIASES, key=len, reverse=True))
)


def to_simplified(text: str) -> str:
    """Translate Traditional Chinese characters to Simplified Chinese (ASCII/English untouched)."""
    if not text or text.isascii():
        return text
    return text.translate(TRAD_TO_SIMP)


def normalize_zh_ocr(text: str) -> str:
    """Normalize Traditional Chinese glyphs and verified zh-TW UI terms to canonical Simplified."""
    if not text or text.isascii():
        return text
    simplified = text.translate(TRAD_TO_SIMP)
    return _UI_ALIAS_RE.sub(lambda m: ZH_UI_REGIONAL_ALIASES[m.group(0)], simplified)


def normalize_zh_recipe_name(text: str) -> str:
    """Normalize Traditional Chinese glyphs and official zh-TW dish/crop names to canonical Simplified."""
    if not text or text.isascii():
        return text
    simplified = text.translate(TRAD_TO_SIMP)
    direct = ZH_RECIPE_AND_CROP_ALIASES.get(simplified)
    if direct is not None:
        return direct
    return _RECIPE_ALIAS_RE.sub(lambda m: ZH_RECIPE_AND_CROP_ALIASES[m.group(0)], simplified)


def zh_text_matches(
    text: str,
    pattern: str,
    *,
    exact: bool = False,
    ignore_case: bool = False,
) -> bool:
    """Match OCR `text` against `pattern`, accepting both Simplified and Traditional Chinese."""
    if not text or not pattern:
        return False
    raw_text = text.casefold() if ignore_case else text
    raw_pat = pattern.casefold() if ignore_case else pattern
    if raw_text == raw_pat if exact else raw_pat in raw_text:
        return True
    if text.isascii() and pattern.isascii():
        return False
    norm_text = normalize_zh_ocr(raw_text)
    norm_pat = normalize_zh_ocr(raw_pat)
    return norm_text == norm_pat if exact else norm_pat in norm_text
