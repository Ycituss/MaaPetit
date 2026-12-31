import { useTranslation } from 'react-i18next';
import { StatusBadge } from './StatusBadge';

export type GameLanguageEvidence = 'required' | 'chinese-text';

const chineseRecognitionTasks = new Set([
  'claim_mail', 'claim_events', 'claim_footprints', 'claim_encyclopedia', 'claim_bazaar_daily',
  'redeem_codes', 'open_meteors', 'npc_chat', 'npc_visit', 'auto_navigate', 'auto_recovery',
  'cooking_recipe_scan_next', 'cooking_inventory_scan_next',
  'glen_auto_select_daily_fish', 'shop_item_scan', 'daily_routine',
]);

export function GameLanguageNotice({ evidence, id }: { evidence: GameLanguageEvidence; id?: string }) {
  const { t, i18n } = useTranslation();
  if (i18n.language === 'zh-CN') return null;
  return (
    <span id={id} data-game-language={evidence} className="inline-flex max-w-full min-w-0">
      <StatusBadge
        tone="warning"
        className="!h-auto min-h-[22px] max-w-full !whitespace-normal !leading-tight py-0.5"
        tooltip={evidence === 'chinese-text' ? t('common.gameLanguageChineseTextHint') : undefined}
      >
        {t(evidence === 'required' ? 'common.gameLanguageRequired' : 'common.gameLanguageChineseText')}
      </StatusBadge>
    </span>
  );
}

export function TaskGameLanguageNotice({ taskName }: { taskName: string }) {
  return chineseRecognitionTasks.has(taskName) ? <GameLanguageNotice evidence="chinese-text" /> : null;
}
