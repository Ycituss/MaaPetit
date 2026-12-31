import { describe, expect, it } from 'vitest';
import { dislikeTests, giftPieces, giftUnlockHints, planGifts, possibleLikes, spareCount, type GiftGoal, type GiftLike, type GiftSupply, type MadeGift, type Receiver } from '@/records/giftPlan/giftPlan';

const like = (name: string, items: string[], more: Partial<GiftLike> = {}): GiftLike =>
  ({ reaction: 'like', key: `#${name}`, name, found: false, items: new Set(items), inferred: new Set(), ...more });
const person = (id: string, likes: GiftLike[], more: Partial<Receiver> = {}): Receiver =>
  ({ id, likes, dislikes: [], skipped: new Set(), ...more });
/** What it has is known by no id: that is only for what is noted afterwards */
const supply = ({ bag = {}, shop = {}, ...more }: { bag?: Record<string, [count: number, value: number | null]>; shop?: Record<string, number> } & Partial<Omit<GiftSupply, 'bag' | 'shop'>>): GiftSupply => ({
  bag: new Map(Object.entries(bag).map(([name, [count, value]]) => [name, { id: name, known: count, possible: count, value }])),
  ids: new Map(), made: new Map(), materials: new Map(), shop: new Map(Object.entries(shop)), purchases: 5, ...more,
});
const names = (receivers: Receiver[], have: GiftSupply, goal: GiftGoal = 'cost') => {
  const plan = planGifts(receivers, have, goal);
  return { ...Object.fromEntries([...plan.gifts].map(([id, { name }]) => [id, name])), 花费: plan.cost, 家数: plan.visits };
};

/** The same numbers every time, each below what is asked for. */
const randoms = (seed: number) => (n: number) => (seed = (seed * 48271) % 2147483647) % n;

describe('what can unlock one preference', () => {
  it('does not transfer observations to another neighbor or override a refusal', () => {
    const item = '沐芒浴缸';
    const likes = [like('浴缸', [item]), like('白色', [item])];
    const missed = person('heyu', likes, { dislikes: [{ key: '#荤菜', name: '荤菜', items: new Set([item]), found: false }] });
    expect(giftUnlockHints(missed, 'like', '#浴缸').get(item)).toEqual({ kind: 'blocked', by: '荤菜', reaction: 'dislike' });
    expect(giftUnlockHints(person('a', likes), 'like', '#浴缸').get(item)).toEqual({ kind: 'possible', by: '白色' });
    expect(giftUnlockHints(person('heyu', [likes[0]]), 'like', '#浴缸').get(item)).toEqual({ kind: 'clear' });
  });

  it('keeps an overlap possible even for an already unlocked tag, but never a returned or named favorite', () => {
    const green = like('绿色', ['椅子', '竹椅', '台灯', '牛油果'], { inferred: new Set(['绿花']) });
    const bamboo = like('竹制', ['竹椅', '台灯'], { found: true });
    const favorite = like('牛油果', ['牛油果'], { reaction: 'love', key: '123' });
    const receiver = person('a', [green, bamboo, favorite], {
      dislikes: [{ key: '#塑料', name: '塑料', items: new Set(['台灯']), found: false }],
    });
    expect(Object.fromEntries(giftUnlockHints(receiver, 'like', '#绿色'))).toEqual({
      椅子: { kind: 'clear' }, 竹椅: { kind: 'possible', by: '竹制' }, 台灯: { kind: 'blocked', by: '塑料', reaction: 'dislike' },
      牛油果: { kind: 'blocked', by: '牛油果' }, 绿花: { kind: 'inferred' },
    });
    expect(giftUnlockHints(receiver, 'dislike', '#塑料').size).toBe(0);
    expect(giftUnlockHints(receiver, 'love', '#绿色').size).toBe(0);
    expect(giftUnlockHints(receiver, 'love', '123').get('牛油果')).toEqual({ kind: 'clear' });
  });
});

describe('what to give the neighbors today', () => {
  it('puts something new before something cheap', () => {
    const heyu = person('heyu', [like('白色', ['石头'], { found: true }), like('水景', ['水缸'])]);
    expect(names([heyu], supply({ bag: { 石头: [9, 1], 水缸: [1, 76] } }))).toEqual({ heyu: '水缸', 花费: 76, 家数: 0 });
  });

  it('does not promise something new when nobody noted whether it was found out', () => {
    const heyu = person('heyu', [like('白色', ['石头'], { unsure: true }), like('水景', ['水缸'])]);
    const gift = (receiver: Receiver, bag: Record<string, [number, number]>) => planGifts([receiver], supply({ bag }), 'cost').gifts.get('heyu');
    expect(gift(heyu, { 石头: [9, 1], 水缸: [1, 76] })).toMatchObject({ name: '水缸', fresh: true, doubtful: false });
    expect(gift(heyu, { 石头: [9, 1] })).toMatchObject({ name: '石头', fresh: true, doubtful: true });
    // It may count for the one that is not known, and tell nothing new.
    const both = person('heyu', [like('白色', ['水缸'], { unsure: true }), like('水景', ['水缸'])]);
    expect(gift(both, { 水缸: [1, 76] })).toMatchObject({ match: { name: '水景' }, fresh: true, doubtful: true });
  });

  it('uses an outfit bought for neighbors first where it discovers something, and keeps it elsewhere', () => {
    const have = { ...supply({ shop: { 水缸: 20 } }), bag: new Map([['睡袍', { id: '1', known: 2, possible: 2, value: 500, outfit: true }], ['石头', { id: '2', known: 9, possible: 9, value: 300 }]]) };
    const fresh = person('a', [like('浪漫', ['睡袍', '石头', '水缸'])]);
    const known = person('b', [like('白色', ['睡袍', '石头'], { found: true })]);
    expect(names([fresh, known], have)).toEqual({ a: '睡袍', b: '石头', 花费: 800, 家数: 0 });
  });

  it('never gives what is disliked, even when it is loved too', () => {
    const heyu = person('heyu', [like('绿色', ['斗笠', '盆栽'], { reaction: 'love' })], { dislikes: [{ key: '#古典', name: '古典', found: false, items: new Set(['斗笠']) }] });
    expect(names([heyu], supply({ bag: { 斗笠: [1, 1], 盆栽: [1, 50] } }))).toMatchObject({ heyu: '盆栽' });
    expect(planGifts([heyu], supply({ bag: { 斗笠: [1, 1] } }), 'cost').gifts.size).toBe(0);
  });

  it('shares single pieces so that everyone finds out something', () => {
    // Taking the cheapest for the first one would leave the second one with nothing.
    const a = person('a', [like('木制', ['凳子', '桌子'])]);
    const b = person('b', [like('绿色', ['凳子'])]);
    expect(names([a, b], supply({ bag: { 凳子: [1, 10], 桌子: [1, 12] } }))).toEqual({ a: '桌子', b: '凳子', 花费: 22, 家数: 0 });
    expect(names([a, b], supply({ bag: { 凳子: [2, 10], 桌子: [1, 12] } }))).toEqual({ a: '凳子', b: '凳子', 花费: 20, 家数: 0 });
  });

  it('spends the least, or goes to the fewest shops', () => {
    const a = person('a', [like('白色', ['杯子', '水缸'])]);
    const b = person('b', [like('水景', ['水缸'])]);
    const c = person('c', [like('木制', ['黑板', '木架'])]);
    const d = person('d', [like('运动', ['黑板'])]);
    const shop = { 杯子: 50, 水缸: 380, 黑板: 230, 木架: 20 };
    expect(names([a, b, c, d], supply({ shop }))).toEqual({ a: '杯子', b: '水缸', c: '木架', d: '黑板', 花费: 680, 家数: 4 });
    expect(names([a, b, c, d], supply({ shop }), 'visits')).toEqual({ a: '水缸', b: '水缸', c: '黑板', d: '黑板', 花费: 1220, 家数: 2 });
  });

  it('goes out only for something new when the goal is to stay home', () => {
    const a = person('a', [like('白色', ['杯子'])]);
    const b = person('b', [like('木制', ['凳子', '木架'], { found: true })]);
    const have = supply({ bag: { 凳子: [1, 90] }, shop: { 杯子: 50, 木架: 20 } });
    expect(names([a, b], have, 'visits')).toEqual({ a: '杯子', b: '凳子', 花费: 140, 家数: 1 });
    expect(names([a, b], have)).toEqual({ a: '杯子', b: '木架', 花费: 70, 家数: 2 });
  });

  it('buys no more pieces than are left today', () => {
    const people = ['a', 'b', 'c', 'd'].map((id) => person(id, [like('白色', ['杯子'])]));
    const plan = planGifts(people, supply({ shop: { 杯子: 50 }, purchases: 3 }), 'visits');
    expect([plan.gifts.size, plan.visits, plan.cost]).toEqual([3, 1, 150]);
    expect(planGifts(people, supply({ shop: { 杯子: 50 }, purchases: 0 }), 'cost').gifts.size).toBe(0);
  });

  it('lets those choose first who can find out something, when there are too many to try everything', () => {
    const known = Array.from({ length: 20 }, (_, i) => person(`k${i}`, [like('白色', ['杯子'], { found: true })]));
    const fresh = Array.from({ length: 5 }, (_, i) => person(`n${i}`, [like('水景', ['水缸'])]));
    const plan = planGifts([...known, ...fresh], supply({ shop: { 杯子: 1, 水缸: 300 } }), 'cost');
    expect([[...plan.gifts.keys()], plan.visits, plan.cost]).toEqual([fresh.map(({ id }) => id), 1, 1500]);
  });

  it('does not use the same materials twice', () => {
    const a = person('a', [like('草', ['草球', '草席'])]);
    const b = person('b', [like('木', ['草椅'])]);
    const made: GiftSupply['made'] = new Map([
      ['草球', { source: 'craft', materials: new Map([['50000', 15]]), value: 15 }],
      ['草椅', { source: 'craft', materials: new Map([['50000', 10]]), value: 10 }],
    ]);
    const have = supply({ made, materials: new Map([['50000', 20]]), bag: { 草席: [1, 40] } });
    expect(names([a, b], have)).toEqual({ a: '草席', b: '草椅', 花费: 50, 家数: 0 });
    expect(names([a], have)).toMatchObject({ a: '草球' });
  });

  it('lets no one go without because of materials that are enough for something smaller', () => {
    // Together the cheaper ones take 15 of the 10: a gets by with less, and b has nothing else.
    const a = person('a', [like('木', ['柜子', '架子'])]);
    const b = person('b', [like('木', ['桌子'])]);
    const wood = (count: number, value: number): MadeGift => ({ source: 'craft', materials: new Map([['30104', count]]), value });
    const made = new Map([['柜子', wood(8, 16)], ['架子', wood(3, 60)], ['桌子', wood(7, 14)]]);
    expect(names([a, b], supply({ made, materials: new Map([['30104', 10]]) }))).toEqual({ a: '架子', b: '桌子', 花费: 74, 家数: 0 });
  });

  it('uses what is only a guess, or has no known price, last', () => {
    const a = person('a', [like('白色', ['杯子'], { inferred: new Set(['白玫瑰']) })]);
    const have = { 白玫瑰: [9, 1] as [number, number], 杯子: [1, 500] as [number, number] };
    expect(names([a], supply({ bag: have }))).toMatchObject({ a: '杯子' });
    expect(planGifts([a], supply({ bag: { 白玫瑰: [9, 1] } }), 'cost').gifts.get('a')).toMatchObject({ name: '白玫瑰', doubtful: true, fresh: true });
    const b = person('b', [like('肥料袋', ['肥料']), like('白色', ['杯子'])]);
    expect(names([b], supply({ bag: { 肥料: [9, null], 杯子: [1, 500] } }))).toMatchObject({ b: '杯子' });
  });

  it.each([
    // In the game it was one of the two each time: black slippers counted as black, a blue dress counted as a dress.
    ['the one found out before is further up on the page', [like('黑色', ['黑拖鞋', '黑板'], { found: true }), like('拖鞋', ['黑拖鞋', '黄拖鞋'])]],
    ['the one found out before is further down', [like('拖鞋', ['黑拖鞋', '黄拖鞋']), like('黑色', ['黑拖鞋', '黑板'], { found: true })]],
    ['neither was found out', [like('拖鞋', ['黑拖鞋', '黄拖鞋']), like('黑色', ['黑拖鞋'])]],
  ])('is not sure of something new when a gift fits two likes: %s', (_, likes) => {
    const gift = (bag: Record<string, [number, number]>) => planGifts([person('manna', likes)], supply({ bag }), 'cost').gifts.get('manna');
    // It goes before what shows nothing new, and after what surely does. The reason given is one that is still to be found out.
    expect(gift({ 黑拖鞋: [1, 90], 黑板: [1, 10] })).toMatchObject({ name: '黑拖鞋', match: { found: false }, fresh: true, doubtful: true });
    expect(gift({ 黑拖鞋: [1, 10], 黄拖鞋: [1, 90] })).toMatchObject({ name: '黄拖鞋', match: { name: '拖鞋' }, fresh: true, doubtful: false });
  });

  it('expects nothing new of a gift whose likes were all found out', () => {
    const manna = person('manna', [like('黑色', ['黑拖鞋'], { found: true }), like('拖鞋', ['黑拖鞋'], { found: true })]);
    expect(planGifts([manna], supply({ bag: { 黑拖鞋: [1, 50] } }), 'cost').gifts.get('manna')).toMatchObject({ match: { name: '黑色' }, fresh: false, doubtful: false });
  });

  it('counts what is loved as that, whatever else it fits', () => {
    const msafiri = (found: boolean) => person('msafiri', [like('风滚草', ['风滚草'], { reaction: 'love', found }), like('藤草', ['风滚草'], { found: !found })]);
    const gift = (found: boolean) => planGifts([msafiri(found)], supply({ bag: { 风滚草: [1, 9] } }), 'cost').gifts.get('msafiri');
    expect(gift(false)).toMatchObject({ match: { name: '风滚草' }, fresh: true, doubtful: false });
    expect(gift(true)).toMatchObject({ match: { name: '风滚草' }, fresh: false, doubtful: false });
  });

  it('knows what a flower counts for only when its colours do not matter', () => {
    const guess = (more: Partial<GiftLike> = {}) => like('红色', [], { inferred: new Set(['玫瑰']), ...more });
    const flowers = (more: Partial<GiftLike> = {}) => like('鲜花', ['玫瑰'], more);
    const counted = (likes: GiftLike[]) => {
      const { match, fresh, doubtful } = planGifts([person('a', likes)], supply({ bag: { 玫瑰: [1, 9] } }), 'cost').gifts.get('a')!;
      return { as: match.name, fresh, doubtful };
    };
    // Perhaps red, which was found out or would be found out instead.
    expect(counted([guess({ found: true }), flowers()])).toEqual({ as: '鲜花', fresh: true, doubtful: true });
    expect(counted([guess(), flowers()])).toEqual({ as: '鲜花', fresh: true, doubtful: true });
    expect(counted([flowers(), guess()])).toEqual({ as: '鲜花', fresh: true, doubtful: true });
    expect(counted([flowers()])).toEqual({ as: '鲜花', fresh: true, doubtful: false });
    expect(counted([guess(), flowers({ found: true })])).toEqual({ as: '红色', fresh: true, doubtful: true });
    expect(counted([flowers({ found: true }), guess()])).toEqual({ as: '红色', fresh: true, doubtful: true });
    expect(counted([flowers({ found: true }), guess({ found: true })])).toEqual({ as: '鲜花', fresh: false, doubtful: false });
    // A guess that it is loved takes nothing away from what it surely fits.
    expect(possibleLikes([guess({ reaction: 'love' }), flowers()], '玫瑰').map(({ name }) => name)).toEqual(['红色', '鲜花']);
    expect(possibleLikes([flowers()], '石头')).toEqual([]);
  });

  it('has something made that was never collected only when nothing else is there', () => {
    const a = person('a', [like('木制', ['凳子', '书柜'])]);
    const made: GiftSupply['made'] = new Map([['书柜', { source: 'craft', materials: new Map([['30104', 3]]), value: 6, untried: true }]]);
    const have = { made, materials: new Map([['30104', 9]]) };
    expect(names([a], supply({ ...have, bag: { 凳子: [1, 90] } }))).toMatchObject({ a: '凳子' });
    expect(planGifts([a], supply(have), 'cost').gifts.get('a')).toMatchObject({ name: '书柜', untried: true });
  });

  it('gives what is there before the same thing is made, even when making it costs less', () => {
    const [a, b] = ['a', 'b'].map((id) => person(id, [like('烧烤', ['烤串'])]));
    const made = new Map<string, MadeGift>([['烤串', { source: 'cook', materials: new Map([['30161', 1]]), value: 4 }]]);
    const have = (count: number, more: Record<string, [number, number]> = {}) => supply({ made, materials: new Map([['30161', 9]]), bag: { 烤串: [count, 5], ...more } });
    const sources = (receivers: Receiver[], stock: GiftSupply) => [...planGifts(receivers, stock, 'cost').gifts.values()].map(({ source, cost }) => [source, cost]);
    // It costs what another one would cost, as that is what it takes to have it again.
    expect(sources([a], have(1))).toEqual([['bag', 4]]);
    expect(sources([a, b], have(4))).toEqual([['bag', 4], ['bag', 4]]);
    // One is not enough for two, and the last piece may have to stay.
    expect(sources([a, b], have(1)).sort()).toEqual([['bag', 4], ['cook', 4]]);
    const last = have(1);
    last.bag.get('烤串')!.keepLast = true;
    expect(sources([a], last)).toEqual([['cook', 4]]);
    // Nobody is told to make something else to save less than that.
    const c = person('c', [like('烧烤', ['烤串', '烤鱼'])]);
    expect(planGifts([c], have(1, { 烤鱼: [1, 4.5] }), 'cost').gifts.get('c')).toMatchObject({ name: '烤串', source: 'bag', cost: 4 });
    // It is worth its own price when that is less, or when nobody knows whether another one can be made.
    made.set('烤串', { ...made.get('烤串')!, value: 6 });
    expect(sources([a], have(1))).toEqual([['bag', 5]]);
    made.set('烤串', { ...made.get('烤串')!, value: 4, untried: true });
    expect(sources([a], have(1))).toEqual([['bag', 5]]);
  });

  it('leaves out what was put aside', () => {
    const a = person('a', [like('木制', ['凳子', '桌子'])], { skipped: new Set(['凳子']) });
    expect(names([a], supply({ bag: { 凳子: [1, 10], 桌子: [1, 12] } }))).toMatchObject({ a: '桌子' });
  });

  it('leaves one piece of what is not to be given away altogether, however many want it', () => {
    const people = ['a', 'b', 'c'].map((id) => person(id, [like('木制', ['桌子'])]));
    const given = [1, 2, 3, 4].map((count) => {
      const have = supply({ bag: { 桌子: [count, 12] } });
      have.bag.get('桌子')!.keepLast = true;
      return planGifts(people, have, 'cost').gifts.size;
    });
    expect(given).toEqual([0, 1, 2, 3]);
  });

  it('says how many of a piece it takes in all, and how many of them from where', () => {
    const three = ['a', 'b', 'c'].map((id) => person(id, [like('木制', ['凳子'])]));
    const made = new Map<string, MadeGift>([['凳子', { source: 'craft', materials: new Map([['30104', 1]]), value: 10 }]]);
    const plan = planGifts(three, supply({ bag: { 凳子: [1, 1] }, made, materials: new Map([['30104', 9]]) }), 'cost');
    expect([giftPieces(plan, '凳子'), giftPieces(plan, '凳子', 'bag'), giftPieces(plan, '凳子', 'craft'), giftPieces(plan, '桌子')]).toEqual([3, 1, 2, 0]);
  });

  it('knows how many can be given when the last one stays, and that nobody knows, when nobody does', () => {
    expect([3, 1, 0].map((n) => spareCount({ known: n, possible: n, keepLast: true }))).toEqual([2, 0, 0].map((n) => ({ known: n, possible: n })));
    expect(spareCount({ known: 1, possible: Infinity, keepLast: true })).toEqual({ known: 0, possible: Infinity });
    expect(spareCount({ known: 1, possible: 1 })).toEqual({ known: 1, possible: 1 });
  });

  it('is as good as trying everything', () => {
    const random = randoms(5);
    for (let round = 0; round < 60; round++) {
      const goods = Array.from({ length: 6 }, (_, i) => `物${i}`);
      const people = Array.from({ length: 4 }, (_, i) => person(`p${i}`, [
        like('新', goods.filter(() => random(4) === 0)), like('旧', goods.filter(() => random(3) === 0), { found: true })]));
      const bag = Object.fromEntries(goods.filter(() => random(2)).map((name) => [name, [1 + random(2), 1 + random(50)] as [number, number]]));
      const shop = Object.fromEntries(goods.filter(() => random(2)).map((name) => [name, 1 + random(50)]));
      const made = Object.fromEntries(goods.filter(() => random(3) === 0).map((name) => [name, 1 + random(50)]));
      const have = supply({ bag, shop, purchases: random(4), materials: new Map(Object.keys(made).map((name) => [`做${name}`, 9])),
        made: new Map(Object.entries(made).map(([name, value]) => [name, { source: 'cook', materials: new Map([[`做${name}`, 1]]), value }])) });
      type Choice = [name: string, source: 'bag' | 'cook' | 'shop'] | null;
      // What is given away can be made again, so it costs no more than that.
      const price = ([name, source]: NonNullable<Choice>) => (source === 'shop' ? shop[name] : source === 'cook' ? made[name] : Math.min(bag[name][1], made[name] ?? Infinity));
      for (const goal of ['cost', 'visits'] as const) {
        // [new, given, first goal, second goal]; the larger one of the first difference is better
        const score = (picks: Choice[]) => {
          const bought = picks.filter((pick) => pick?.[1] === 'shop').map((pick) => pick![0]);
          for (const name of goods) if (picks.filter((pick) => pick?.[0] === name && pick[1] === 'bag').length > (bag[name]?.[0] ?? 0)) return null;
          if (bought.length > have.purchases) return null;
          const cost = picks.reduce((sum, pick) => sum + (pick ? price(pick) : 0), 0);
          const visits = new Set(bought).size;
          const doubts = picks.filter((pick, i) => pick && people[i].likes.every(({ items }) => items.has(pick[0]))).length;
          return [picks.filter((pick, i) => pick && people[i].likes[0].items.has(pick[0])).length, picks.filter(Boolean).length, -doubts,
            ...(goal === 'cost' ? [-cost, -visits] : [-visits, -cost])];
        };
        const better = (a: number[], b: number[]) => { const i = a.findIndex((v, n) => v !== b[n]); return i >= 0 && a[i] > b[i]; };
        let best = score([null, null, null, null])!;
        const walk = (picks: Choice[]) => {
          if (picks.length === people.length) { const s = score(picks); if (s && better(s, best)) best = s; return; }
          walk([...picks, null]);
          const wanted = new Set(people[picks.length].likes.flatMap(({ items }) => [...items]));
          for (const name of wanted) for (const [source, some] of [['bag', bag], ['cook', made], ['shop', shop]] as const) if (some[name]) walk([...picks, [name, source]]);
        };
        walk([]);
        const plan = planGifts(people, have, goal);
        const mine = [[...plan.gifts.values()].filter(({ fresh }) => fresh).length, plan.gifts.size, -[...plan.gifts.values()].filter(({ doubtful }) => doubtful).length, ...(goal === 'cost' ? [-plan.cost, -plan.visits] : [-plan.visits, -plan.cost])];
        expect(mine.map((v) => v + 0), `${round} ${goal}`).toEqual(best.map((v) => v + 0));
      }
    }
  });
});

describe('what is promised, whatever there is', () => {
  /** Some neighbors, and a lot of things made from the same few materials, which can be given themselves, too. */
  function anyDay(random: (n: number) => number, count = 8) {
    const goods = Array.from({ length: 60 }, (_, i) => `物${i}`);
    const some = (one: number) => goods.filter(() => random(one) === 0);
    const materials = new Map(['木', '草', '石'].map((id) => [id, random(25)]));
    const have = supply({
      bag: Object.fromEntries([...some(8).map((name) => [name, [1 + random(3), 1 + random(90)]]), ...[...materials].filter(([, count]) => count).map(([id, count]) => [id, [count, 2]])]),
      made: new Map(some(2).map((name): [string, MadeGift] => {
        const needs = new Map([...materials.keys()].filter(() => random(2)).map((id) => [id, 1 + random(12)]));
        return [name, { source: random(3) ? 'craft' : 'cook', materials: needs.size ? needs : new Map([['木', 3]]), value: 1 + random(90) }];
      }).filter(([, { materials: needs }]) => [...needs].every(([id, count]) => materials.get(id)! >= count))),
      materials, shop: Object.fromEntries(some(20).map((name) => [name, 1 + random(90)])), purchases: random(6),
    });
    for (const held of have.bag.values()) {
      held.keepLast = random(3) === 0;
      // Of some it is only known how many were read, or that there is one.
      if (random(5) === 0) Object.assign(held, { possible: Infinity }, random(2) ? {} : { known: 1 });
    }
    const people = Array.from({ length: count }, (_, i) => person(`p${i}`, [
      like('新', some(4)), like('旧', [...some(4), ...[...materials.keys()].filter(() => random(4) === 0)], { found: true })], {
      dislikes: [{ key: '#反感', name: '反感', found: false, items: new Set(some(12)) }], skipped: new Set(some(12)),
    }));
    return { people, have };
  }

  function promise({ people, have }: ReturnType<typeof anyDay>, goal: GiftGoal, round: number) {
    const { gifts, cost, visits } = planGifts(people, have, goal);
    const left = new Map(have.materials);
    const use = (id: string, count: number) => left.set(id, (left.get(id) ?? 0) - count);
    for (const { name, source } of gifts.values()) {
      if (source === 'bag' && have.materials.has(name)) use(name, 1);
      else if (source === 'cook' || source === 'craft') for (const [id, count] of have.made.get(name)!.materials) use(id, count);
    }
    expect(Math.min(...left.values()), `round ${round}: ${JSON.stringify([...gifts])}`).toBeGreaterThanOrEqual(0);
    for (const [name, { known, keepLast }] of have.bag) {
      const sources = [...gifts.values()].filter((gift) => gift.name === name).map(({ source }) => source);
      const taken = sources.filter((source) => source === 'bag').length;
      const spare = Math.max(0, known - (keepLast ? 1 : 0));
      expect(taken).toBeLessThanOrEqual(spare);
      if (sources.some((source) => source === 'cook' || source === 'craft')) expect(taken, `round ${round}: ${name} is made while there is some`).toBe(spare);
    }
    const bought = [...gifts.values()].filter(({ source }) => source === 'shop').map(({ name }) => name);
    expect(bought.length).toBeLessThanOrEqual(have.purchases);
    expect([cost, visits]).toEqual([[...gifts.values()].reduce((sum, gift) => sum + gift.cost!, 0), new Set(bought).size]);
    for (const { id, likes, dislikes, skipped } of people) {
      const name = gifts.get(id)?.name;
      if (name) expect([likes.some(({ items }) => items.has(name)), dislikes[0].items.has(name), skipped.has(name)]).toEqual([true, false, false]);
    }
  }

  it.for(['cost', 'visits'] as const)('is there, once for everyone who gets it (%s)', (goal) => {
    const random = randoms(goal.length);
    for (let round = 0; round < 150; round++) promise(anyDay(random), goal, round);
  });

  it.for([31, 18])('is there for %i neighbors, too, and before anybody waits', (count) => {
    const random = randoms(count);
    let longest = 0;
    for (let round = 0; round < 4; round++) {
      const day = anyDay(random, count);
      const began = performance.now();
      promise(day, round % 2 ? 'cost' : 'visits', round);
      longest = Math.max(longest, performance.now() - began);
    }
    expect(longest).toBeLessThan(3000); // less than half a second on an idle computer
  });
});

it('tries a dislike with something held that is not liked as well, if there is one', () => {
  const heyu = person('heyu', [like('绿色', ['斗笠'])], { dislikes: [
    { key: '#古典', name: '古典', found: false, items: new Set(['斗笠', '屏风']) }, { key: '#荤菜', name: '荤菜', found: true, items: new Set(['烤肉']) },
    { key: '#塑料', name: '塑料', found: false, items: new Set(['时钟']) }] });
  expect(dislikeTests(heyu, supply({ bag: { 斗笠: [1, 1], 屏风: [1, 42], 烤肉: [1, 5] } }))).toEqual([{ key: '#古典', name: '古典', item: '屏风' }]);
  expect(dislikeTests(heyu, supply({ bag: { 斗笠: [1, 1] } }))).toEqual([{ key: '#古典', name: '古典', item: '斗笠' }]);
});
