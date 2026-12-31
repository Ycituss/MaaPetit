import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createHash } from 'node:crypto';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import en from '@/i18n/locales/en-US';
import ja from '@/i18n/locales/ja-JP';
import ko from '@/i18n/locales/ko-KR';
import zh from '@/i18n/locales/zh-CN';
import tw from '@/i18n/locales/zh-TW';
import { CROP_CATALOG, localizeCropPlantName, MUTANT_COLOR_TAGS } from '@/catalog/cropPlanting';
import i18n, { setLanguage, type SupportedLanguage } from '@/i18n';
import { RECIPES, filterRecipes, getApplianceLabel, getBuffFamilyLabel, getCategoryLabel, getQualityLabel, getRecipeBuffLabel, getRecipeDetailNote, getRecipeName, getRecipeNote, getRecipeTagLabel, getSlotLabel } from '@/catalog/recipes';
import { FLOWER_FAMILIES, FLOWER_RECIPES, getFamilyColorTiers, getFamilyRecipes, getFlowerIconName } from '@/catalog/flowerHybrid';
import { getColorName, getFamilyName, getFlowerDisplayName } from '@/catalog/flowerLabels';
import { daysUntilBirthday, handbookCreatureDescription, handbookName, handbookRecipeDescription, localizedItemName, matchesHandbookQuery, neighborBondUnlock, neighborText, vietnameseName } from '@/catalog/gameNames';
import { marksOf } from '@/records/marks/handbookMarks';
import { cookingDetails, cookingItems, recipeByName, recipeUsesItem } from '@/catalog/handbookCooking';
import { creatures, creatureSets } from '@/catalog/handbookCreatures';
import { filterCreatures, type CreatureFilters } from '@/records/creaturePlan/creatureFilters';
import { cropDetails, recipesForCrop } from '@/catalog/handbookCrops';
import { flowerIsletName, flowerTargets, localizeFlowerText } from '@/catalog/handbookFlowers';
import { resolveHandbookIcon } from '@/components/items/handbookIcons';
import { HandbookItemIcon } from '@/components/items/HandbookItemIcon';
import { filterNeighbors, getCompanions, neighbors } from '@/catalog/handbookNeighbors';
import { filterIslets, galaxies, getIsletCreatureIds, getIsletTiers, getSimilarIslets, isletById, islets, isletsForCreature, regions, starItems, starMaps } from '@/catalog/handbookStarsea';

afterEach(() => vi.unstubAllGlobals());

describe('handbook catalog integration', () => {
  it('resolves exact names, aliases and unknown icons without guessing by substring', () => {
    expect(resolveHandbookIcon('  和煦花果茶  ')?.label).toBe('和煦花果茶');
    for (const color of ['白', '紫', '嫣红', '炽橙', '奶桃', '霞粉', '绮霞', '黄']) {
      expect(resolveHandbookIcon(`${color}马齿苋`)?.label).toBe(`${color}大花马齿苋`);
    }
    expect(resolveHandbookIcon('紫紫罗兰')?.label).toBe('紫罗兰');
    for (const plant of ['银杏树', '栀子花丛', '杜鹃花丛', '龙血树', '仙人掌', '迎客松', '沙漠玫瑰丛', '鹤望兰丛', '南天竹丛']) {
      expect(resolveHandbookIcon(plant)?.label).toBe(`${plant}种子`);
    }
    expect(resolveHandbookIcon('不存在的和煦花果茶')).toBeNull();
    expect(resolveHandbookIcon('constructor')).toBeNull();
  });

  it('indexes all workbench icons from the existing wiki table', () => {
    const names = [
      ...RECIPES.map((recipe) => recipe.name),
      ...Object.values(cookingItems).map((item) => item.name),
      ...FLOWER_FAMILIES.flatMap(({ id }) => getFamilyColorTiers(id).map(({ color }) => getFlowerIconName(id, color))),
      ...CROP_CATALOG.flatMap((crop) => [crop.name, ...crop.fruits.map((fruit) => fruit.name)]),
      ...Object.values(cropDetails).map((crop) => crop.seedName),
      ...neighbors.map((neighbor) => neighbor.names['zh-CN']),
      ...creatures.map((creature) => creature.names['zh-CN']),
      ...Object.values(starItems).map((item) => item['zh-CN']),
    ];
    expect(names.filter((name) => !resolveHandbookIcon(name))).toEqual([]);
  });

  it('uses the canonical Wiki file hash path and unique portrait art for every creature', async () => {
    const { default: iconPaths } = await import('@/data/aggregatorWikiIcons.json');
    const stems = new Map<string, string>();
    for (const creature of creatures) {
      const name = creature.names['zh-CN'];
      const rel = iconPaths[name as keyof typeof iconPaths];
      const hash = createHash('md5').update(name + '.png').digest('hex');
      expect(rel, name).toMatch(new RegExp('^' + hash[0] + '/' + hash.slice(0, 2) + '/'));
      const stem = rel.split('/').pop()!;
      expect(stems.get(stem), `${name} duplicates ${stems.get(stem)}`).toBeUndefined();
      stems.set(stem, name);
    }
    // Issue #648: verify corrected BWIKI sprites for all 10 re-uploaded fish.
    expect(iconPaths['鳄雀鳝']).toBe('6/60/ntnh81cnd52jh6l20tl94ad6vo2a4wc.png');
    expect(iconPaths['红纹鳜']).toBe('2/2e/poz2h8ne5vdlryjc07nswfuxxw6v7wr.png');
    expect(iconPaths['鳕鱼']).toBe('6/60/l8c1buogx586pe3ybzenfcornwg3k9k.png');
    expect(iconPaths['鳇鱼']).toBe('9/91/fkqhcat6stiet8sdo121791uqfu6xne.png');
    expect(iconPaths['蓝鳍金枪鱼']).toBe('2/2f/4k2zkicsmgunp6pln5jxeyvfr3jqb60.png');
    expect(iconPaths['黄鳍金枪鱼']).toBe('a/a6/a4m5ltpikepg7yxwep0f2qmx23fdlpe.png');
    expect(iconPaths['多宝鱼']).toBe('d/dc/gqms2hlvxeewxburvqqj9i448nh4686.png');
    expect(iconPaths['狮鲆']).toBe('8/8a/i9hiudhpqbhfj3icdq3y5qkg0cz0ll2.png');
    expect(iconPaths['鞭尾魟']).toBe('6/69/13uoc5lujnkqtw3orppvfkpv93knm48.png');
    expect(iconPaths['写鲤']).toBe('b/bc/rpb63hd81lkvoc2iymfycb9id03xofd.png');
  });

  it('renders a clear image placeholder for an unmapped handbook item', () => {
    const markup = renderToStaticMarkup(
      createElement(HandbookItemIcon, { name: '未收录的手册图片' }),
    );
    expect(markup).toContain('lucide-image-off');
    expect(markup).not.toContain('<img');
  });

  it('keeps the 165 existing recipes, with 146 enriched recipes and price-sorted slots', () => {
    expect(RECIPES).toHaveLength(165);
    expect(RECIPES.filter((recipe) => cookingDetails[recipe.name])).toHaveLength(146);
    expect(Object.keys(cookingItems)).toHaveLength(395);
    const tea = recipeByName.get('和煦花果茶')!;
    const [first, second] = cookingDetails[tea.name].slotItems;
    expect(first).toHaveLength(128);
    expect(second).toHaveLength(93);
    expect(first.map((id) => cookingItems[id].price)).toEqual(first.map((id) => cookingItems[id].price).sort((a, b) => a - b));
    expect(recipeUsesItem(tea, '30161')).toBe(true);
    expect(recipeUsesItem(tea, 'nonexistent')).toBe(false);
  });

  it('adds six petunia colors with the three in-game breeding formulas', () => {
    expect(FLOWER_FAMILIES).toHaveLength(14);
    expect(FLOWER_FAMILIES.flatMap(({ id }) => getFamilyColorTiers(id))).toHaveLength(93);
    expect(getFamilyColorTiers('petunia')).toEqual([
      { color: 'white', generation: 0 }, { color: 'red', generation: 0 }, { color: 'purple', generation: 0 },
      { color: 'light_purple', generation: 1 }, { color: 'morning_glory', generation: 1 }, { color: 'light_blue', generation: 2 },
    ]);
    expect(getFamilyRecipes('petunia').map((r) => [r.parentA, r.parentB, r.result])).toEqual([
      ['white', 'red', 'morning_glory'],
      ['purple', 'purple', 'light_purple'],
      ['morning_glory', 'light_purple', 'light_blue'],
    ]);
    expect(FLOWER_RECIPES.filter((recipe) => recipe.family === 'petunia')).toHaveLength(3);
  });

  it('matches direct and category-based recipe slots to crop fruits and returns real recipe IDs', () => {
    expect(CROP_CATALOG).toHaveLength(17);
    expect(CROP_CATALOG.flatMap((crop) => crop.fruits)).toHaveLength(153);
    expect(CROP_CATALOG.flatMap((crop) => crop.mutants)).toHaveLength(68);
    const wheat = recipesForCrop(30212);
    expect(wheat.map((recipe) => recipe.id)).toEqual(expect.arrayContaining([
      '乡蔬小麦面', '海鲜大铺面', '暖暖阳汤面', '沁凉水果面',
    ]));
    expect(wheat.some((recipe) => recipe.name === '汤汁番茄鱼')).toBe(false);
    expect(recipesForCrop(-1)).toEqual([]);
    expect(CROP_CATALOG.filter((crop) => recipesForCrop(crop.seedId).length === 0)).toEqual([]);
  });

  it('keeps all ten neighbors and resolves their recipes and encounters', () => {
    expect(neighbors).toHaveLength(10);
    expect(filterNeighbors('manna').map(({ id }) => id)).toEqual(['manna']);
    expect(filterNeighbors('')).toEqual(neighbors);
    for (const neighbor of neighbors) {
      expect(recipeByName.has(neighbor.recipe.names['zh-CN'])).toBe(true);
      expect(neighbor.encounterIsletIds.every((id) => isletById.get(id)?.neighbors.includes(neighbor.id))).toBe(true);
    }
    const companions = getCompanions('ore');
    expect(companions.map(({ rank }) => rank)).toEqual([2, 2, 1, 1, 1]);
  });

  it('scopes shared home creatures and applies all creature filters together', () => {
    expect(creatures).toHaveLength(317);
    expect(creatureSets.size).toBe(27);
    const filters: CreatureFilters = {
      area: 'hexia', query: 'Fire Eel', kind: 'fish', progress: 'all', season: 'spring', time: 'night', weather: 'rain', rank: '2',
    };
    expect(filterCreatures(filters, new Set()).map((item) => item.id)).toEqual(['41009']);
    expect(filterCreatures({ ...filters, area: 'tafa' }, new Set())).toHaveLength(1);
    expect(filterCreatures({ ...filters, area: 'starsea' }, new Set())).toHaveLength(0);
    expect(filterCreatures({ ...filters, time: 'day' }, new Set())).toHaveLength(0);
    expect(filterCreatures({ ...filters, progress: 'owned' }, new Set(['41009']))).toHaveLength(1);
  });

  it('keeps the star map coordinates, specialty links and bidirectional creature matches', () => {
    expect(galaxies).toHaveLength(2);
    expect(regions).toHaveLength(3);
    expect(islets).toHaveLength(45);
    expect(Object.keys(starItems)).toHaveLength(167);
    expect(starMaps['hexia-h84'].verified).toBe(false);
    for (const region of regions) {
      const map = starMaps[region.id];
      expect(filterIslets(region.id, '')).toHaveLength(12);
      expect(Object.keys(map.points)).toEqual(expect.arrayContaining(region.isletIds));
      expect(map.gates.every((gate) => Boolean(starMaps[gate.to]))).toBe(true);
    }
    const flowerLinks = islets.flatMap((islet) => islet.specialties.flatMap(({ link }) => link?.kind === 'flower' ? [link.id] : []));
    expect(flowerLinks.filter((link) => !flowerTargets.has(link))).toEqual([]);
    const ore = isletById.get('ashen-ore')!;
    const creatureId = getIsletCreatureIds(ore)[0];
    expect(isletsForCreature(creatureId)).toContain(ore);
    expect(getSimilarIslets(ore).every(({ islet, common }) => islet.id !== ore.id && common > 0)).toBe(true);
    expect(filterIslets('hexia-h83', '灰矿屿')).toContain(ore);
    expect(getIsletTiers(ore)).toEqual([55, 35, 10]);
    expect(getIsletTiers(isletById.get('insect-chorus')!)).toEqual([]);
    expect(getIsletTiers(isletById.get('fenced-yard-luca')!)).toEqual([55, 35, 10]);
    expect(getIsletTiers(isletById.get('fjord')!)).toEqual([55, 35, 8, 2]);
  });

  it('counts only the marks of what it has, and computes birthdays using calendar days', () => {
    const at = '2026-01-01T00:00:00Z';
    const met = (marks: Record<string, string>) => [...marksOf({ marks: { neighbor: marks }, whole: { neighbor: true }, old_lists: {} }, { id: 'neighbor', ids: new Set(['manna']) }).marked];
    expect([met({ manna: at, unknown: at }), met({})]).toEqual([['manna'], []]);
    expect(daysUntilBirthday(2, 22, new Date(2026, 1, 22, 22))).toBe(0);
    expect(daysUntilBirthday(1, 1, new Date(2026, 11, 31))).toBe(1);
    expect(daysUntilBirthday(2, 29, new Date(2027, 11, 31))).toBe(60);
  });

  it('keeps all five handbook locale leaf keys and interpolation variables in sync', () => {
    function signature(value: object, prefix = ''): Record<string, string[]> {
      return Object.fromEntries(Object.entries(value).flatMap(([key, entry]) => {
        const path = prefix + key;
        if (typeof entry === 'string') return [[path, (entry.match(/\{\{\s*\w+\s*\}\}/g) ?? [])
          .map((token) => token.slice(2, -2).trim()).sort()]];
        return Object.entries(signature(entry, path + '.'));
      }));
    }

    for (const locale of [en, ja, ko, tw]) {
      expect(signature(locale.handbook)).toEqual(signature(zh.handbook));
    }
  });
});

describe('Vietnamese handbook names', () => {
  it('translates neighbor handbook texts from gameta in the Vietnamese UI only', () => {
    expect(neighborText('阿蛮', 'vi-VN')).toBe('Mannie');
    expect(neighborText('敲矿高手', 'vi-VN')).toBe('Cao Thủ Đập Quặng');
    expect(neighborText('#黑色', 'vi-VN')).toBe('Đen');
    expect(neighborText('交换联络方式', 'vi-VN')).not.toMatch(/[\u4e00-\u9fff]/);
    expect(neighborText('敲矿高手', 'zh-CN')).toBe('敲矿高手');
    const t = (key: string, options?: Record<string, unknown>) => `${key}:${String(options?.quest ?? options?.step)}`;
    expect(neighborBondUnlock('完成《慧眼，识演员》后可升级', t, 'vi-VN')).toBe('handbook.bondUnlockQuest:Mắt Tinh Nhận Diện Diễn Viên');
    expect(neighborBondUnlock('与友邻在星海再会后可升级', t, 'vi-VN')).toBe('handbook.bondUnlockAfter:Gặp Lại Hàng Xóm Tại Biển Sao');
    expect(neighborBondUnlock('完成《慧眼，识演员》后可升级', t, 'zh-CN')).toBe('完成《慧眼，识演员》后可升级');
  });

  it('covers every hobby, nickname, ability and bond quest of the neighbor handbook', () => {
    const t = (key: string) => key;
    for (const neighbor of neighbors) {
      for (const text of [neighbor.nickname, ...neighbor.hobbies, ...neighbor.abilities.flatMap((a) => [a.name, a.desc])]) {
        expect(neighborText(text, 'vi-VN'), text).not.toMatch(/[\u4e00-\u9fff]/);
      }
      for (const { unlock } of neighbor.bond) expect(neighborBondUnlock(unlock, t, 'vi-VN'), unlock).not.toMatch(/[\u4e00-\u9fff]/);
    }
  });

  it('finds neighbors by Vietnamese hobby in the Vietnamese UI', () => {
    const previous = i18n.language;
    (i18n as { language: string }).language = 'vi-VN';
    try {
      expect(filterNeighbors('dap quang').map((n) => n.id)).toContain('manna');
    } finally {
      (i18n as { language: string }).language = previous;
    }
  });

  it('covers every creature, neighbor, enriched recipe and flower variant with an official name', () => {
    for (const item of creatures) expect(vietnameseName(item.names['zh-CN']), item.names.en).toBeTruthy();
    for (const neighbor of neighbors) {
      expect(vietnameseName(neighbor.names['zh-CN']), neighbor.names.en).toBeTruthy();
      expect(vietnameseName(neighbor.recipe.names['zh-CN']), neighbor.recipe.names.en).toBeTruthy();
    }
    for (const name of Object.keys(cookingDetails)) expect(vietnameseName(name), name).toBeTruthy();
    for (const entry of [...galaxies, ...regions, ...islets]) expect(vietnameseName(entry.names['zh-CN']), entry.names.en).toBeTruthy();
    for (const crop of CROP_CATALOG) {
      expect(vietnameseName(crop.name), crop.name).toBeTruthy();
      for (const mutant of crop.mutants) expect(vietnameseName(mutant.name), mutant.name).toBeTruthy();
    }
    for (const family of FLOWER_FAMILIES) {
      for (const { color } of getFamilyColorTiers(family.id)) {
        expect(vietnameseName(getFlowerIconName(family.id, color)), `${family.id}:${color}`).toBeTruthy();
      }
    }
  });

  it('covers every creature and enriched recipe description in Vietnamese without Chinese', () => {
    const han = /[\u4e00-\u9fff]/;
    for (const item of creatures) {
      expect(item.description, item.id).toBeTruthy();
      const viDesc = handbookCreatureDescription(item.id, item.description!, 'vi-VN');
      expect(viDesc, item.id).toBeTruthy();
      expect(viDesc, item.id).not.toBe(item.description!.en);
      expect(viDesc, item.id).not.toMatch(han);
      expect(handbookCreatureDescription(item.id, item.description!, 'en-US')).toBe(item.description!.en);
      expect(handbookCreatureDescription(item.id, item.description!, 'zh-CN')).toBe(item.description!['zh-CN']);
    }
    for (const [name, detail] of Object.entries(cookingDetails)) {
      expect(detail.description, name).toBeTruthy();
      const viDesc = handbookRecipeDescription(name, detail.description!, 'vi-VN');
      expect(viDesc, name).toBeTruthy();
      expect(viDesc, name).not.toBe(detail.description!.en);
      expect(viDesc, name).not.toMatch(han);
      expect(handbookRecipeDescription(name, detail.description!, 'en-US')).toBe(detail.description!.en);
      expect(handbookRecipeDescription(name, detail.description!, 'zh-CN')).toBe(detail.description!['zh-CN']);
    }
  });

  it('resolves Vietnamese names, falls back to English and searches without diacritics', () => {
    const names = { 'zh-CN': '小麦', 'zh-TW': '小麥', en: 'Wheat' };
    expect(handbookName(names, 'vi-VN')).toBe('Lúa Mì');
    expect(handbookName(names, 'en-US')).toBe('Wheat');
    expect(handbookName(names, 'zh-TW')).toBe('小麥');
    expect(handbookName({ 'zh-CN': '未收录', 'zh-TW': '未收錄', en: 'Unlisted' }, 'vi-VN')).toBe('Unlisted');
    const spring = creatureSets.get('94001')!;
    expect(handbookName(spring.names, 'vi-VN')).toBe('Cá Bơi Nước Xuân');
    expect(handbookName(spring.names, 'ja-JP')).toBe('春の水を泳ぐ魚');
    expect(handbookName(spring.names, 'ko-KR')).toBe('봄물에 노니는 물고기');
    expect(handbookName(spring.names, 'en-US')).toBe('Springtide Roamers');
    for (const set of creatureSets.values()) {
      const vi = handbookName(set.names, 'vi-VN');
      expect(vi, set.id).not.toBe(set.names.en);
      expect(vi, set.id).not.toMatch(/[\u4e00-\u9fff]/);
      expect(handbookName(set.names, 'ja-JP'), set.id).not.toBe(set.names.en);
      expect(handbookName(set.names, 'ko-KR'), set.id).not.toBe(set.names.en);
    }
    expect(localizedItemName('瘦小小麦', 'Stunted Wheat', 'vi-VN')).toBe('Lúa Mì Nhỏ Còm');
    expect(localizedItemName('苹果', 'Apple', 'vi-VN')).toBe('Apple');
    expect(localizedItemName('小麦', 'Wheat', 'zh-CN')).toBe('小麦');
  });

  describe('with the Vietnamese UI', () => {
    let previous: SupportedLanguage = 'en-US';
    beforeEach(() => {
      previous = (i18n.language || 'en-US') as SupportedLanguage;
      setLanguage('vi-VN');
    });
    afterEach(() => setLanguage(previous));

    it('searches official names with or without diacritics only in the Vietnamese UI', () => {
      expect(matchesHandbookQuery('lua mi', '小麦', 'Wheat')).toBe(true);
      expect(matchesHandbookQuery('Lúa Mì', '小麦', 'Wheat')).toBe(true);
      expect(matchesHandbookQuery('ca chua', '小麦', 'Wheat')).toBe(false);
      setLanguage('zh-CN');
      expect(matchesHandbookQuery('lua mi', '小麦', 'Wheat')).toBe(false);
      const fish = creatures.find((item) => item.kind === 'fish')!;
      expect(matchesHandbookQuery('ca', fish.names['zh-CN'], fish.names.en)).toBe(matchesHandbookQuery('ca', fish.names['zh-CN'], fish.names.en, fish.names['zh-TW']));
      expect(vietnameseName(fish.names['zh-CN'])?.startsWith('Cá')).toBe(true);
    });

    it('shows every recipe label, buff, tag, slot and note in Vietnamese without Chinese', () => {
      const han = /[一-鿿]/;
      const recipe = recipeByName.get('和煦花果茶')!;
      expect(getCategoryLabel('signature')).toBe('Món Chủ Đạo');
      expect(getApplianceLabel('juicer')).toBe('Máy Ép Trái Cây');
      expect(getQualityLabel('gold')).toBe('Đặc Biệt');
      expect(getBuffFamilyLabel('fishing')).toBe('Sức Mạnh Câu Cá');
      expect(getRecipeDetailNote('斜杠两侧食材任选其一。')).not.toMatch(han);
      expect(getRecipeName(recipe)).not.toMatch(han);
      for (const item of RECIPES) {
        const texts = [
          getRecipeName(item), getCategoryLabel(item.category), getQualityLabel(item.quality),
          getApplianceLabel(item.appliance), getRecipeBuffLabel(item), getRecipeNote(item),
          ...item.tags.map(getRecipeTagLabel), ...item.ingredients.map(getSlotLabel),
          ...(cookingDetails[item.name]?.notes ?? []).map(getRecipeDetailNote),
        ];
        for (const text of texts) expect(text, `${item.name}: ${text}`).not.toMatch(han);
      }
      setLanguage('zh-CN');
      expect(getCategoryLabel('signature')).toBe('招牌菜');
      expect(getRecipeDetailNote('斜杠两侧食材任选其一。')).toBe('斜杠两侧食材任选其一。');
    });

    it('matches already-localized Vietnamese values without diacritics', () => {
      expect(matchesHandbookQuery('cuc trang', 'Cúc Trắng')).toBe(true);
      expect(matchesHandbookQuery('tim', 'Tím')).toBe(true);
      expect(matchesHandbookQuery('cuc trang', getFamilyName('daisy'))).toBe(true);
      setLanguage('en-US');
      expect(matchesHandbookQuery('cuc trang', 'Cúc Trắng')).toBe(false);
    });

    it('shows flower family names and Vietnamese colour words for every variant', () => {
      expect(getFamilyName('lily')).toBe('Bách Hợp');
      expect(getFamilyName('sunflower')).toBe('Hoa Hướng Dương');
      expect(getColorName('lily', 'yellow')).toBe('Vàng');
      expect(getFlowerDisplayName('lily', 'yellow')).toBe('Bách Hợp Vàng');
      expect(getColorName('violet', 'purple')).toBe('Tím');
      for (const family of FLOWER_FAMILIES) {
        for (const { color } of getFamilyColorTiers(family.id)) {
          const name = getColorName(family.id, color);
          expect(name, `${family.id}:${color}`).toBeTruthy();
          // The plain purple violet is officially just "Violet".
          if (family.id !== 'violet' || color !== 'purple') expect(getFlowerDisplayName(family.id, color)).toContain(name);
        }
      }
    });

    it('translates known flower data text and hides Chinese-only notes outside Chinese UIs', () => {
      const t = (key: string) => `t:${key}`;
      expect(localizeFlowerText('格连商店', t, 'vi-VN')).toBe('t:flowerWorkbench.seedShopGlenn');
      expect(localizeFlowerText('碎钱', t, 'en-US')).toBe('t:flowerWorkbench.currencyCoins');
      expect(localizeFlowerText('未知来源', t, 'vi-VN')).toBeUndefined();
      expect(localizeFlowerText('未知来源', t, 'zh-CN')).toBe('未知来源');
      const islet = islets[0];
      expect(flowerIsletName({ id: islet.id, name: islet.names['zh-CN'] }, 'en-US')).toBe(islet.names.en);
      expect(flowerIsletName({ id: 'missing', name: '未知' }, 'en-US')).toBe('未知');
    });

    it('finds cooking recipes by the Vietnamese name shown on the card', () => {
      const recipe = RECIPES.find((item) => vietnameseName(item.name))!;
      const shown = getRecipeName(recipe);
      expect(shown).toBe(vietnameseName(recipe.name));
      expect(filterRecipes({ query: shown }).map((item) => item.id)).toContain(recipe.id);
      const unaccented = shown.normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd').replace(/Đ/g, 'D');
      expect(filterRecipes({ query: unaccented }).map((item) => item.id)).toContain(recipe.id);
    });

    it('resolves all 68 Radiant Kings, crop inducing plants, flower names, and creature/recipe descriptions across en-US, zh-TW, ja-JP, ko-KR, and vi-VN', () => {
      const han = /[\u4e00-\u9fff]/;
      for (const locale of ['en-US', 'zh-TW', 'ja-JP', 'ko-KR', 'vi-VN'] as const) {
        setLanguage(locale);
        // Every crop's 4 Radiant Kings should localize cleanly
        for (const crop of CROP_CATALOG) {
          for (const mutant of crop.mutants) {
            const loc = localizedItemName(mutant.name, undefined, locale);
            expect(loc, `${locale} ${mutant.name}`).toBeTruthy();
            if (locale === 'en-US' || locale === 'ko-KR' || locale === 'vi-VN') {
              expect(loc, `${locale} ${mutant.name}`).not.toMatch(han);
            }
          }
        }
        // Every mutant color tag's trees/bushes & crops should localize cleanly
        for (const tagInfo of MUTANT_COLOR_TAGS) {
          for (const plant of [...tagInfo.treesAndBushes, ...tagInfo.crops]) {
            const loc = localizeCropPlantName(plant, locale);
            expect(loc, `${locale} ${plant}`).toBeTruthy();
            if (locale === 'en-US' || locale === 'ko-KR' || locale === 'vi-VN') {
              expect(loc, `${locale} ${plant}`).not.toMatch(han);
            }
          }
        }
        // Spot-check flowers, recipes, creatures, and descriptions
        expect(getFlowerDisplayName('moon_rose', 'pink')).toBeTruthy();
        if (locale === 'en-US' || locale === 'ko-KR' || locale === 'vi-VN') {
          expect(getFlowerDisplayName('moon_rose', 'pink')).not.toMatch(han);
        }
        const koi = creatures.find((c) => c.names['zh-CN'] === '三色锦鲤')!;
        expect(handbookName(koi.names, locale)).toBeTruthy();
        if (locale === 'ja-JP' || locale === 'ko-KR' || locale === 'vi-VN') {
          const desc = handbookCreatureDescription(koi.id, koi.description!, locale);
          expect(desc).toBeTruthy();
          expect(desc).not.toBe(koi.description!.en);
        }
      }
    });
  });
});

describe('Obsyc-exclusive recipe reverse lookup', () => {
  const exclusive = RECIPES.filter((recipe) => !cookingDetails[recipe.name]);

  it.each([
    ['30215', ['新春饺子', '姜饼曲奇', '琉璃水果派']], // Wheat
    ['30161', ['羊羊得意糕']], // Apple, quality 0
    ['120110', ['羊羊得意糕']], // Strawberry, quality 1
    ['120112', ['羊羊得意糕', '潮汐优格', '琉璃水果派']], // Strawberry, quality 2
    ['120113', ['羊羊得意糕', '潮汐优格', '琉璃水果派']], // Strawberry, quality 3
    ['120027', ['新春汤圆', '羊羊得意糕', '年有余庆羹', '新春饺子']], // Rice
    ['120096', ['新春饺子']], // Corn also counts as grain in the cooking catalog
    ['41002', ['年有余庆羹', '新春饺子']], // Grass carp
    ['41270', ['年有余庆羹', '新春饺子']], // Salmon
    ['43029', ['潮汐优格']], // Pearl oyster
    ['43075', ['潮汐优格']], // Coconut snail
    ['2000051', ['姜饼曲奇']], // Egg
    ['2000052', ['姜饼曲奇', '琉璃水果派']], // Milk
    ['43011', []], // Shrimp
    ['43041', []], // Crab
    ['43014', []], // Sea urchin
    ['30220', []], // Tomato
    ['56216', []], // Gold-quality flower
    ['42015', []], // Listed in starsea, but not a cooking item
    ['999999999', []],
  ] as const)('matches only the expected exclusive recipes for item %s', (itemId, expected) => {
    expect(exclusive).toHaveLength(19);
    expect(exclusive.filter((recipe) => recipeUsesItem(recipe, itemId)).map((recipe) => recipe.name)).toEqual(expected);
  });

  it('leaves recipes without slots unmatched for every ingredient', () => {
    const noSlots = exclusive.filter((recipe) => recipe.ingredients.length === 0);
    expect(noSlots.filter((recipe) => recipe.category === 'miracle')).toHaveLength(8);
    expect(noSlots.filter((recipe) => recipe.category === 'mysterious')).toHaveLength(4);
    for (const recipe of noSlots) {
      expect(Object.keys(cookingItems).filter((id) => recipeUsesItem(recipe, id)), recipe.name).toEqual([]);
    }
  });

  it('uses only the exact slot lists for all 146 enriched recipes', () => {
    const enriched = RECIPES.filter((recipe) => cookingDetails[recipe.name]);
    expect(enriched).toHaveLength(146);
    for (const recipe of enriched) {
      const listed = [...new Set(cookingDetails[recipe.name].slotItems.flat())].sort();
      expect(Object.keys(cookingItems).filter((id) => recipeUsesItem(recipe, id)).sort(), recipe.name).toEqual(listed);
      expect(recipeUsesItem(recipe, '999999999'), recipe.name).toBe(false);
    }
  });
});

describe('starsea source references', () => {
  it.each(['贝壳', '貝殼', 'Seashell'])('finds both islets by their unresolved shore item name %s', (query) => {
    expect(filterIslets('encounter', query).map(({ id }) => id)).toContain('duskshore');
    expect(filterIslets('taffeh-t31', query).map(({ id }) => id)).toContain('bluehole-cliffs');
  });
});
