import type { OptionValue } from './interface';
import { isLinuxOS, isTauri, isWindowsOS } from '@/utils/paths';

export type ExplorationCategory = 'explore' | 'activity' | 'claim';

const allAgentFeatures = [
  {
    key: 'AssistDialogue',
    category: 'explore' as ExplorationCategory,
    label: '自动对话',
    description: '检测到对白气泡时自动推进对白并按设置处理选项。',
    defaultValue: true,
  },
  {
    key: 'AssistPickup',
    category: 'explore' as ExplorationCategory,
    label: '自动拾取',
    description: '检测到「[F] 拾取 / 采集 / 收获」提示时自动按交互键拾取，不会误触 NPC 对话。',
    defaultValue: false,
  },
  {
    key: 'AssistPlanetGift',
    category: 'explore' as ExplorationCategory,
    label: '自动赠礼',
    description: '靠近赠礼台时自动赠送友情惊喜礼盒，赠送后暂停识别 5 秒。',
    defaultValue: false,
  },
  {
    key: 'AssistAutoJump',
    category: 'explore' as ExplorationCategory,
    label: '自动跳跃',
    description: '跑图经过低矮障碍或草丛弹出右侧黄色跳跃提示时自动按空格翻越。',
    defaultValue: false,
  },
  {
    key: 'AssistAutoSprint',
    category: 'explore' as ExplorationCategory,
    label: '自动疾跑',
    description: '游戏在前台时，移动中识别右下角跑步图标，自动按 Shift 疾跑。',
    defaultValue: false,
  },
  {
    key: 'AssistAutoEat',
    category: 'explore' as ExplorationCategory,
    label: '自动吃食物',
    description: '力气为 0 且已配置快捷食物时自动按 Z 吃食物，未配置食物时自动跳过。',
    defaultValue: false,
  },
  {
    key: 'AssistFishing',
    category: 'activity' as ExplorationCategory,
    label: '自动提竿',
    description: '手动抛竿后监测咬钩图标，自动按住左键收线并防红线断线，支持后台自动收线。',
    defaultValue: false,
  },
  {
    key: 'AssistAutoCatch',
    category: 'activity' as ExplorationCategory,
    label: '自动赶海',
    description: '手持赶海钳且画面出现黄色捕捉提示图标时自动按左键捕捉。',
    defaultValue: false,
  },
  {
    key: 'AssistAutoBug',
    category: 'activity' as ExplorationCategory,
    label: '自动捕虫',
    description: '手持捕虫网且画面出现黄色蝴蝶捕捉提示图标时自动按左键捕捉。',
    defaultValue: false,
  },
  {
    key: 'AssistItemLabels',
    category: 'activity' as ExplorationCategory,
    label: '物品名浮窗',
    description: '在岛建和背包显示物品名，Ctrl+F 查找，格连商店显示记录的数量。',
    defaultValue: false,
  },
  {
    key: 'AssistFlowerPairs',
    category: 'activity' as ExplorationCategory,
    label: '花卉杂交助手',
    description: '同时开启物品名浮窗，按 Ctrl+D 在 Obsyc 查看配对。先翻看背包花种，再看岛建植物。',
    defaultValue: false,
  },
  {
    key: 'AssistHarvestStats',
    category: 'activity' as ExplorationCategory,
    label: '常驻收获统计',
    description: '常驻监测左侧获得提示与焕彩对白，自动记录手动或辅助获得的钓鱼、赶海与捕虫收获。',
    defaultValue: true,
  },
  {
    key: 'AssistRhythm',
    category: 'activity' as ExplorationCategory,
    label: '自动节奏挑战',
    description: '参加阿莱舞台「节奏挑战」时识别主持人动作并按节拍自动按键；默认音频识别，可改用视觉识别。',
    defaultValue: false,
  },
  {
    key: 'AssistCooking',
    category: 'activity' as ExplorationCategory,
    label: '辅助做菜',
    description: '做菜时自动按 Esc 跳过烹饪过场并关闭「获得物品」页，不抢鼠标。',
    defaultValue: false,
  },
  {
    key: 'AssistCrafting',
    category: 'activity' as ExplorationCategory,
    label: '辅助制作',
    description: '手工制作确认后自动按 Esc 跳过制作动画并点「继续制作」回到图桌列表，不误伤其他过场。',
    defaultValue: false,
  },
  {
    key: 'AssistFertilizerReminder',
    category: 'activity' as ExplorationCategory,
    label: '配肥提醒',
    description: '手动点击「开始配肥」后自动计时，在肥料桶查看进度，到期通过已配置的渠道提醒。',
    defaultValue: false,
  },
  {
    key: 'AssistFootprints',
    category: 'claim' as ExplorationCategory,
    label: '络米足迹自动领取',
    description: '手动打开络米足迹时自动领取可见常驻卡片与每日绕圈奖励，领完不强制关闭页面。',
    defaultValue: false,
  },
  {
    key: 'AssistEncyclopedia',
    category: 'claim' as ExplorationCategory,
    label: '万象收藏自动领取',
    description: '手动打开万象收藏或分类子页时自动领取橙色礼物角标与收集度奖励，领完不强制关闭页面。',
    defaultValue: false,
  },
] as const;

// Wayland controllers cannot verify a foreground mouse click. Preserve the saved
// preference when a configuration is opened on a different platform.
export const canObserveFertilizer = typeof window === 'undefined' || !isTauri() || !isLinuxOS();
export const canLabelItems = typeof window !== 'undefined' && isTauri() && isWindowsOS();
export const agentExplorationFeatures = allAgentFeatures.filter(
  feature => (feature.key !== 'AssistFertilizerReminder' || canObserveFertilizer)
    && (canLabelItems || (feature.key !== 'AssistItemLabels' && feature.key !== 'AssistFlowerPairs')),
);

// Desktop-only preference. Do not send a timer or a mute flag to the ObsycFramework pipeline.
export const canRemindStarOrder = typeof window !== 'undefined' && isTauri() && isWindowsOS();
// All clients round-trip the same preferences. Only Windows desktop exposes the timer.
const allExplorationFeatures = [
  ...allAgentFeatures,
  {
    key: 'AssistStarOrder', category: 'claim', defaultValue: false,
    label: '星订单整点提醒', description: '整点显示铃铛，可单独静音。',
  },
] as const;
export const explorationFeatures = canRemindStarOrder ? allExplorationFeatures : agentExplorationFeatures;

export type ExplorationFeature = typeof explorationFeatures[number]['key'];
export interface QuietPeriod {
  from: number;
  until: number;
}

// Keep the first period in the original fields so single-period settings round-trip.
export interface StarOrderOptions extends QuietPeriod {
  fishing: boolean;
  minimum: number;
  quiet: boolean;
  extraQuiet?: QuietPeriod[];
}

export const maxStarOrderQuietPeriods = 4;
export const starOrderPrices = [150, 200, 300, 400, 450, 600, 750, 800, 1000];
export const defaultStarOrderOptions: StarOrderOptions = {
  fishing: false, minimum: 600, quiet: false, from: 23, until: 8,
};

function normalizeOrderOptions(value: Partial<StarOrderOptions>): StarOrderOptions {
  const validHour = (hour: unknown) => typeof hour === 'number' && Number.isInteger(hour) && hour >= 0 && hour < 24;
  const extraQuiet = Array.isArray(value.extraQuiet)
    ? value.extraQuiet.filter(period => validHour(period?.from) && validHour(period?.until))
      .slice(0, maxStarOrderQuietPeriods - 1)
    : [];
  return {
    fishing: value.fishing === true,
    minimum: typeof value.minimum === 'number' && starOrderPrices.includes(value.minimum) ? value.minimum : 600,
    quiet: value.quiet === true,
    from: validHour(value.from) ? value.from! : 23,
    until: validHour(value.until) ? value.until! : 8,
    ...(extraQuiet.length ? { extraQuiet } : {}),
  };
}

export type ExplorationSettings = Record<ExplorationFeature, boolean> & {
  starOrderMuted?: boolean;
  starOrderOptions?: StarOrderOptions;
};
export const EXPLORATION_INSTANCE_ID = 'obsyc-exploration';

export function hasAgentExploration(settings: ExplorationSettings): boolean {
  return agentExplorationFeatures.some(({ key }) => settings[key]);
}

export function normalizeExplorationSettings(
  saved?: Partial<ExplorationSettings>,
  legacy?: Record<string, OptionValue>,
): ExplorationSettings {
  const settings: ExplorationSettings = Object.fromEntries(allExplorationFeatures.map(({ key, defaultValue }) => {
    const old = legacy?.[key];
    const value = typeof saved?.[key] === 'boolean' ? saved[key]
      : old?.type === 'switch' ? old.value
      : old?.type === 'select' ? old.caseName === 'Yes' : defaultValue;
    return [key, value];
  })) as Record<ExplorationFeature, boolean>;
  settings.starOrderMuted = saved?.starOrderMuted === true;
  if (saved?.starOrderOptions) settings.starOrderOptions = normalizeOrderOptions(saved.starOrderOptions);
  return settings;
}
