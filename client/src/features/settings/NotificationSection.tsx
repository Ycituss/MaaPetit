import { MAX_NOTIFICATION_CHANNELS } from '@/utils/notificationConfig';
import { useSettingMatch } from './settingFilter';
import { ActionMenu } from '@/components/ui/ActionMenu';
import { SegmentedButton } from '@/components/ui/Segmented';
import { DisclosureChevron } from '@/components/ui/Disclosure';
import { defaultWebhookBody } from '@/notifications/webhook';
import { NotificationPreview } from '@/features/settings/notification/NotificationPreview';
import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ConfirmDialog } from '@/components/ui/ConfirmDialog';
import { isTauri } from '@/utils/paths';
import { hasLockedSecrets, isChannelLocked } from '@/utils/lockedSecrets';
import { Plus, QrCode, Send } from 'lucide-react';
import { createQqBinding, type BindingView } from '@/features/settings/notification/qqBinding';
import { QqBotKeyPanel } from '@/features/settings/notification/qqBotKey/QqBotKeyPanel';
import { openUrl } from '@tauri-apps/plugin-opener';
import clsx from 'clsx';

import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import { generateId } from '@/utils/generateId';
import type { ExternalNotificationConfig } from '@/types/config';
import { duplicateChannelIds, inspectChannel } from '@/notifications/channel';
import { availableChannels, channelLabels } from '@/features/settings/notification/channelLabels';
import { FishingNotifications, SubscriptionLinks } from '@/features/settings/notification/FishingNotifications';
import { QqMarkdownPreview } from '@/features/settings/notification/QqMarkdownPreview';
import { ChannelAutomatic } from '@/features/settings/notification/ChannelAutomatic';
import { WebhookAccess } from '@/features/settings/notification/WebhookAccess';
import { useDesktopNotification } from '@/features/settings/notification/useDesktopNotification';
import { useWeixinPanel } from '@/features/settings/notification/weixin/useWeixinPanel';
import { SwitchButton } from '@/components/ui/FormControls';
import { HelpTip } from '@/components/ui/HelpTip';
import { reportPreview } from '@/services/reportPreview';

import { DeliveryReceipt, LatestDelivery, NotificationHistory } from '@/features/settings/notification/DeliveryReceipt';
import { Segmented } from '@/components/ui/Segmented';
import { useNotificationHistory } from '@/features/settings/notification/useNotificationHistory';
import { channelKey } from '@/notifications/delivery';
import { testExternalNotification } from '@/services/sendExternalNotification';

function scanning(phase?: BindingView['phase']) {
  return phase === 'waiting' || phase === 'scanned';
}

const bindingLabels = {
  scanned: 'notification.qqBindScanned',
  waiting: 'notification.qqBindWaiting',
  expired: 'notification.qqBindExpired',
  changed: 'notification.qqBindChanged',
  error: 'notification.failedBind',
};

const inputClassName =
  'w-full rounded-md border border-border-strong bg-bg-elevated px-3 py-2 text-xs font-mono text-text-primary placeholder:text-text-muted mp-field';
const labelClassName = 'inline-flex items-center gap-1 text-xs font-semibold text-text-secondary mb-1';

function newDraft(id: string, type: Exclude<ExternalNotificationConfig['type'], 'qqBot'>): ExternalNotificationConfig {
  switch (type) {
    case 'customWebhook': return { id, type, url: '', headers: '', body: defaultWebhookBody() };
    case 'serverChanMax': return { id, type, sendKey: '' };
    case 'telegram': return { id, type, enabled: false, botToken: '', chatId: '', messageThreadId: '' };
    case 'bark': return { id, type, enabled: false, deviceKey: '', group: '', level: 'active' };
  }
}

function hasDraftInput(config: ExternalNotificationConfig) {
  switch (config.type) {
    case 'customWebhook':
      return config.url.trim() || config.headers.trim() || (config.body.trim() && config.body.trim() !== defaultWebhookBody());
    case 'serverChanMax': return config.sendKey.trim();
    case 'telegram': return config.botToken.trim() || config.chatId.trim() || config.messageThreadId.trim();
    case 'bark': return config.deviceKey.trim() || config.group.trim() || config.level !== 'active';
  }
}

export function NotificationSection() {
  const show = useSettingMatch();
  const { t } = useTranslation();
  const {
    language,
    externalNotification,
    setExternalNotificationDelivery,
    addExternalNotificationConfig,
    updateExternalNotificationConfig,
    removeExternalNotificationConfig,
    notificationHistory,
    lockedSecrets,
    secretStoreError,
    resetLockedConfigSecrets,
  } = useAppStore(
    useShallow((state) => ({
      language: state.language,
      externalNotification: state.externalNotification,
      setExternalNotificationDelivery: state.setExternalNotificationDelivery,
      addExternalNotificationConfig: state.addExternalNotificationConfig,
      updateExternalNotificationConfig: state.updateExternalNotificationConfig,
      removeExternalNotificationConfig: state.removeExternalNotificationConfig,
      notificationHistory: state.notificationDeliveryHistory,
      lockedSecrets: state.lockedSecrets,
      secretStoreError: state.secretStoreError,
      resetLockedConfigSecrets: state.resetLockedConfigSecrets,
    })),
  );
  const desktop = isTauri();
  const local = useDesktopNotification(desktop, language);
  const deliveryHistory = useNotificationHistory(
    notificationHistory.latest?.source === 'test' ? notificationHistory.latest : null,
    local.testRevision,
  );
  const { delivery, configs: savedChannels } = externalNotification;
  // Opening an editor must not create a saved destination or turn on delivery.
  const [drafts, setDrafts] = useState<{
    config: ExternalNotificationConfig;
    deliveryAtOpen: typeof delivery;
  }[]>([]);
  const configs = [...savedChannels, ...drafts.map(draft => draft.config)];
  const hasLocked = hasLockedSecrets(lockedSecrets);
  const [showResetConfirm, setShowResetConfirm] = useState(false);
  const [resettingLocked, setResettingLocked] = useState(false);
  const [binding, setBinding] = useState<BindingView>();
  const [expandedOverrides, setExpandedOverrides] = useState<Record<string, boolean>>({});
  const [{ start: startBind, stop: stopBindPolling }] = useState(() =>
    createQqBinding(setBinding, id => setExpandedOverrides(prev => ({ ...prev, [id]: false }))),
  );
  useEffect(() => () => stopBindPolling(), [stopBindPolling]);

  const isChannelExpanded = (config: ExternalNotificationConfig, configured: boolean): boolean => {
    const bindPhase = binding?.id === config.id ? binding.phase : undefined;
    if (scanning(bindPhase)) return true;
    const override = expandedOverrides[config.id];
    if (typeof override === 'boolean') return override;
    return !configured && config.type === 'qqBot';
  };

  const isDraft = (config: ExternalNotificationConfig) => drafts.some(draft => draft.config === config);

  const discardDraft = (id: string) => {
    setDrafts(previous => previous.filter(draft => draft.config.id !== id));
  };

  const toggleChannelExpanded = (config: ExternalNotificationConfig, configured: boolean) => {
    const next = !isChannelExpanded(config, configured);
    if (!next) {
      stopBindPolling(config.id);
      if (isDraft(config)) discardDraft(config.id);
    }
    setExpandedOverrides((prev) => ({ ...prev, [config.id]: next }));
  };

  const saveNewChannel = (config: ExternalNotificationConfig, deliveryAtOpen: typeof delivery) => {
    if (!addExternalNotificationConfig(config)) return false;
    // A later preference edit or host reload supersedes the add-time default.
    if (config.enabled !== false && !delivery.enable && deliveryAtOpen === delivery) {
      setExternalNotificationDelivery({ enable: true });
    }
    return true;
  };

  const openEditor = (type: ExternalNotificationConfig['type']) => {
    const id = generateId();
    if (type === 'qqBot') {
      // QR binding updates an existing channel by id.
      if (!saveNewChannel({ id, type, format: 'plain', appId: '', appSecret: '', userOpenid: '' }, delivery)) return;
    } else {
      const config = newDraft(id, type);
      setDrafts(previous => [...previous, { config, deliveryAtOpen: delivery }]);
    }
    setExpandedOverrides(previous => ({ ...previous, [id]: true }));
  };

  const editChannel = (config: ExternalNotificationConfig) => {
    const draft = drafts.find(item => item.config.id === config.id);
    if (!draft) {
      updateExternalNotificationConfig(config.id, config);
      return;
    }
    if (hasDraftInput(config) && saveNewChannel(config, draft.deliveryAtOpen)) {
      discardDraft(config.id);
    } else {
      setDrafts(previous => previous.map(item => item.config.id === config.id ? { ...item, config } : item));
    }
  };

  const channelName = (config: ExternalNotificationConfig) => {
    return t(channelLabels[config.type]);
  };

  const { detailLevel, includeFishingStats } = delivery;
  const preview = useMemo(
    () => reportPreview(language, detailLevel, includeFishingStats),
    [language, detailLevel, includeFishingStats],
  );
  const progressPreview = reportPreview(language, detailLevel, includeFishingStats, 'progress');
  const weixin = useWeixinPanel(preview);
  const [previewFormat, setPreviewFormat] = useState<'plain' | 'markdown' | 'json'>('plain');
  const [previewKind, setPreviewKind] = useState<'end' | 'interval' | 'tree'>('end');
  const showStats = show('notification.reportGroup', 'notificationReport.includeFishingStats', 'notification.fishing');
  const showFishing = show(
    'notification.reportGroup', 'notification.fishing', 'notification.special', 'radiantCatch.style',
    'notificationReport.catchPreviewTitle', 'notification.intervals',
  );
  const showReport = showStats || showFishing || show('notificationReport.detailLevel', 'notificationReport.previewTitle', 'notification.qqFormat');
  const showDesktop = desktop && local.visible;
  const formatOnly = !show('notification.addDestination') && show('notification.qqFormat');
  const destinations = availableChannels(t, desktop, local.supported).flatMap(({ kind, label }) => {
    if (kind === 'systemNotification') {
      return showDesktop ? [] : [{ id: kind, label, onSelect: local.add }];
    }
    if (kind === 'clawbotLive') return weixin.add ? [weixin.add] : [];
    return [{ id: kind, label, disabled: hasLocked || configs.length >= MAX_NOTIFICATION_CHANNELS, onSelect: () => openEditor(kind) }];
  });
  const samples = [
    { kind: 'interval', example: progressPreview, label: t('notificationReport.intervalPreview') },
    { kind: 'tree', example: reportPreview(language, detailLevel, includeFishingStats, 'tree'), label: t('notificationReport.treePreview') },
    { kind: 'end', example: preview, label: t('notificationReport.endPreview') },
  ] as const;
  const duplicates = duplicateChannelIds(configs);
  const channels = configs.map((config, index) => {
    const repeated = configs.some(other => other !== config && other.type === config.type);
    const name = channelName(config);
    const label = repeated ? `${name} #${index + 1}` : name;
    const channelLocked = isChannelLocked(lockedSecrets, config.id, index);
    const { issue, summary } = channelLocked
      ? { issue: undefined, summary: t('notification.lockedChannelSummary') }
      : inspectChannel(config);
    const duplicate = duplicates.has(config.id);
    const configured = !duplicate && !issue;
    const active = desktop && delivery.enable && configured && !channelLocked && config.enabled !== false;
    const subtitle = summary ?? (configured ? t('notification.channelConfigured') : undefined);
    return { config, label, summary: subtitle, channelLocked, configured, issue, active, duplicate };
  });
  const targets = channels.filter(channel => channel.active).map(channel => channel.label);
  if (delivery.enable && local.active) targets.push(t(channelLabels.systemNotification));
  const receivers = delivery.enable && weixin.automatic ? ['ClawBot', ...targets] : targets;

  return (
    <section id="section-notification" className="mp-set-section-compact space-y-3">
      {show() && !desktop && <p className="text-xs text-text-secondary">{t('notification.hiddenFields')}</p>}
      <h2 className="text-base font-bold text-text-primary">{t('settings.nav.notification')}</h2>
      <div hidden={!show('notification.enable')} className="mp-card">
        <div className="mp-set-row">
          <div className="mp-set-row-left">
            <div className="mp-set-row-label">
              <span>{t('notification.enable')}</span>
              <HelpTip alwaysVisible content={t('notification.enableHint')} />
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton
              ariaLabel={t('notification.enable')}
              value={delivery.enable}
              onChange={(v) => setExternalNotificationDelivery({ enable: v })}
            />
          </div>
        </div>
      </div>
      <div hidden={!show('notification.enable')} className="space-y-1 text-xs leading-5 text-text-secondary empty:hidden" role="status">
        {delivery.enable && <p className="font-medium text-text-primary">{!desktop ? t('notification.desktopStatus')
          : receivers.length ? t('notification.receivers', { names: receivers.join(' · ') })
          : t('notification.noTargets')}</p>}
        {desktop && weixin.problem && <p className="text-warning">ClawBot · {t(`notification.${weixin.problem}`)}</p>}
      </div>

      <h3 hidden={!show('notification.sendWhenComplete', 'notification.sendWhenError', 'notification.sendWhenStopped')} className="text-sm font-bold text-text-primary">{t('redesign.nav.instances')}</h3>
      <div hidden={!show('notification.sendWhenComplete', 'notification.sendWhenError', 'notification.sendWhenStopped')} className="mp-card">
        <div hidden={!show('notification.sendWhenComplete')} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className={clsx('mp-set-row-label', !delivery.enable && '!text-text-muted')}>
              <span>{t('notification.sendWhenComplete')}</span>
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton
              ariaLabel={t('notification.sendWhenComplete')}
              value={delivery.sendWhenComplete}
              onChange={(v) => setExternalNotificationDelivery({ sendWhenComplete: v })}
              disabled={!delivery.enable}
            />
          </div>
        </div>
        <div hidden={!show('notification.sendWhenError')} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className={clsx('mp-set-row-label', !delivery.enable && '!text-text-muted')}>
              <span>{t('notification.sendWhenError')}</span>
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton
              ariaLabel={t('notification.sendWhenError')}
              value={delivery.sendWhenError}
              onChange={(v) => setExternalNotificationDelivery({ sendWhenError: v })}
              disabled={!delivery.enable}
            />
          </div>
        </div>
        <div hidden={!show('notification.sendWhenStopped')} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className={clsx('mp-set-row-label', !delivery.enable && '!text-text-muted')}>
              <span>{t('notification.sendWhenStopped')}</span>
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton
              ariaLabel={t('notification.sendWhenStopped')}
              value={delivery.sendWhenStopped}
              onChange={(v) => setExternalNotificationDelivery({ sendWhenStopped: v })}
              disabled={!delivery.enable}
            />
          </div>
        </div>
      </div>

      {showReport && <h3 className="text-sm font-bold text-text-primary">{t('notification.reportGroup')}</h3>}
      {showReport && <div className="mp-card">
        <div hidden={!show('notification.reportGroup', 'notificationReport.detailLevel')} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className="mp-set-row-label">
              <span>{t('notificationReport.detailLevel')}</span>
            </div>
          </div>
          <div className="mp-set-row-right">
            <Segmented
              semantic="toggle"
              ariaLabel={t('notificationReport.detailLevel')}
              value={delivery.detailLevel}
              onChange={(value) => setExternalNotificationDelivery({ detailLevel: value })}
              options={[
                { value: 'detailed', label: t('notificationReport.detailDetailed') },
                { value: 'compact', label: t('notificationReport.detailCompact') },
              ]}
            />
          </div>
        </div>
        {show('notification.reportGroup', 'notificationReport.previewTitle', 'notification.qqFormat') && <NotificationPreview id="notification-report-preview" title={t('notificationReport.previewTitle')}>
          <p className="text-xs text-text-muted">{t('notificationReport.previewHint')}</p>
          <div className="mp-segmented flex-wrap self-start" role="group" aria-label={t('notification.qqFormat')}>
            {(['plain', 'markdown', 'json'] as const).map(item => (
              <SegmentedButton key={item} active={item === previewFormat}
                onClick={() => setPreviewFormat(item)}>
                {item === 'plain' ? t('notification.qqPlain') : item === 'markdown' ? 'QQ Markdown' : 'Webhook JSON'}
              </SegmentedButton>
            ))}
          </div>
          <div className="mp-segmented flex-wrap self-start" role="group" aria-label={t('notificationReport.previewTitle')}>
            {samples.map(({ kind, label }) => (
              <SegmentedButton key={kind}
                active={kind === previewKind}
                onClick={() => setPreviewKind(kind)}>
                {label}
              </SegmentedButton>
            ))}
          </div>
          {samples.map(({ kind, example, label }) => (
            <figure key={kind} hidden={kind !== previewKind} className="m-0 min-w-0">
              <figcaption className="sr-only">{label}</figcaption>
              <div className="rounded-lg border border-border bg-bg-canvas p-3 text-sm leading-6 text-text-primary">
                {previewFormat === 'markdown' ? (
                  <QqMarkdownPreview markdown={example.markdown} />
                ) : (
                  <pre className="whitespace-pre-wrap break-words font-sans">
                    {previewFormat === 'json'
                      ? defaultWebhookBody(example, 2)
                      : [example.title, example.content].join('\n')}
                  </pre>
                )}
              </div>
            </figure>
          ))}
        </NotificationPreview>}
        <div hidden={!showStats} className="mp-set-row">
          <div className="mp-set-row-left">
            <div className="mp-set-row-label">
              <span>{t('notificationReport.includeFishingStats')}</span>
            </div>
          </div>
          <div className="mp-set-row-right">
            <SwitchButton
              ariaLabel={t('notificationReport.includeFishingStats')}
              value={delivery.includeFishingStats}
              onChange={(v) => setExternalNotificationDelivery({ includeFishingStats: v })}
            />
          </div>
        </div>
        {showFishing && <FishingNotifications whale={delivery.radiantWhale === true}
          onStyleChange={radiantWhale => setExternalNotificationDelivery({ radiantWhale })}
          language={language} enabled={delivery.sendOnRadiantCatch !== false} automatic={delivery.enable}
          targets={desktop ? receivers : undefined}
          onChange={sendOnRadiantCatch => setExternalNotificationDelivery({ sendOnRadiantCatch })} />}
      </div>}

      {desktop && show() && (
        <>
          <h3 className="text-sm font-bold text-text-primary">{t('redesign.nav.aggregator')}</h3>
          <SubscriptionLinks />
        </>
      )}

      {hasLocked && (
        <div className="mp-card p-4 border border-warning/40 bg-warning/5 space-y-2">
          <div className="text-sm font-semibold text-warning">
            {t('config.lockedSecretsBanner', { count: lockedSecrets.length })}
          </div>
          <p className="text-xs text-text-secondary leading-5">
            {t('config.lockedSecretsDetail')}
            {secretStoreError ? ` (${secretStoreError})` : ''}
          </p>
          {desktop && (
            <div className="pt-1">
              <button
                type="button"
                disabled={resettingLocked || Boolean(secretStoreError)}
                data-mp-tooltip={secretStoreError ?? undefined}
                onClick={() => setShowResetConfirm(true)}
                className="mp-btn mp-btn-sm text-error border-error/40 hover:bg-error/10 disabled:opacity-60"
              >
                {t('config.resetLockedSecretsButton')}
              </button>
            </div>
          )}
        </div>
      )}

      <ConfirmDialog
        open={showResetConfirm}
        title={t('config.resetLockedSecretsTitle')}
        message={t('config.resetLockedSecretsConfirm')}
        confirmText={t('config.resetLockedSecretsButton')}
        cancelText={t('common.cancel')}
        destructive
        onCancel={() => setShowResetConfirm(false)}
        onConfirm={() => {
          setShowResetConfirm(false);
          setResettingLocked(true);
          void resetLockedConfigSecrets().finally(() => setResettingLocked(false));
        }}
      />

      <div hidden={!show('notification.addDestination')} className="flex items-center justify-between gap-3">
        <h3 className="text-sm font-bold text-text-primary">
          {t('notification.channelsTitle', { count: savedChannels.length + Number(desktop && weixin.bound) + Number(showDesktop) })}
        </h3>
        <ActionMenu
          icon={<Plus className="size-4" />}
          label={t('notification.addDestination')}
          showLabel
          variant="secondary"
          items={destinations}
        />
      </div>
      {show('notification.addDestination') && !delivery.enable && !hasLocked && (
        <p className="text-xs text-warning">{t('notification.addWarning')}</p>
      )}

      {show('notification.addDestination') && showDesktop && local.panel}
      {show('notification.addDestination') && desktop && weixin.panel}

      {show('notification.addDestination', 'notification.qqFormat') && channels.map(({ config, label, summary, channelLocked, configured, issue, duplicate }, index) => {
        if (formatOnly && config.type !== 'qqBot') return null;
        const formatControls = config.type === 'qqBot' && !duplicate && !channelLocked && (
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label={t('notification.qqFormat')}>
            <span className="text-xs text-text-secondary">{t('notification.qqFormat')}</span>
            {(['plain', 'markdown'] as const).map((format) => (
              <button
                key={format}
                type="button"
                aria-pressed={(config.format ?? 'plain') === format}
                className={clsx('mp-btn mp-btn-sm', (config.format ?? 'plain') === format && 'mp-btn-selected')}
                onClick={() => editChannel({ ...config, format })}
              >
                {format === 'plain' ? t('notification.qqPlain') : 'Markdown'}
              </button>
            ))}
          </div>
        );
        const channelDelivery = notificationHistory.manual.get(channelKey(config));
        const testing = channelDelivery?.result === null;
        const bindState = config.type === 'qqBot' && binding?.id === config.id ? binding : undefined;
        // A blank Web form may represent credentials already held by the host.
        const incompleteTelegram = config.type === 'telegram' && !configured && !config.enabled
          && (desktop || isDraft(config) || Boolean(config.botToken || config.chatId || config.messageThreadId));
        const incompleteBark = config.type === 'bark' && !configured && !config.enabled
          && (desktop || isDraft(config) || Boolean(config.deviceKey) || (issue !== undefined && issue !== 'missing'));
        const expanded = !duplicate && !channelLocked && isChannelExpanded(config, configured);
        const awaitingScan = scanning(bindState?.phase);
        const statusText = duplicate ? t('notification.duplicateId') : channelLocked ? t('config.lockedBadge')
          : bindState ? (expanded && !awaitingScan ? null : t(bindingLabels[bindState.phase]))
          : issue && (desktop || issue !== 'missing') ? t(`notification.${issue}`)
          : !desktop && !(config.type === 'qqBot' && configured) ? t('notification.unavailable') : null;

        return (
          <article key={JSON.stringify([config.id, duplicate ? index : null])} className="mp-card">
            <div className="px-4 py-3 flex flex-wrap items-center justify-between gap-4">
              <div className="min-w-0 flex-1 basis-48 flex items-center gap-3">
                <div className="min-w-0 flex-1 flex flex-col gap-0.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-text-primary truncate">
                      {label}
                    </span>
                    {statusText && <span className="text-xs text-warning">{statusText}</span>}
                  </div>
                  <div
                    className={clsx(
                      'text-xs text-text-muted truncate tabular-nums',
                      configured && 'font-mono',
                    )}
                  >
                    {awaitingScan && !channelLocked
                      ? t('notification.qqScanTip')
                      : summary ?? (!bindState && t(desktop ? 'notification.setup' : 'notification.desktopStatus'))}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <ChannelAutomatic
                  channel={label}
                  disabled={channelLocked || duplicate || incompleteTelegram || incompleteBark}
                  value={!duplicate && config.enabled !== false}
                  onChange={(enabled) => editChannel({ ...config, enabled })}
                />
                {configured && (
                  <button
                    hidden={!expanded}
                    type="button"
                    onClick={() => void testExternalNotification(config, language)}
                    disabled={testing || channelLocked}
                    className="mp-btn mp-btn-sm disabled:opacity-60 [&[hidden]]:!hidden"
                  >
                    <Send className="w-3.5 h-3.5" />
                    <span>{t('notification.sendTest')}{config.type === 'qqBot' && config.format === 'markdown' && ' · Markdown'}</span>
                  </button>
                )}
                {(expanded || (duplicate && !channelLocked)) && (
                  <button
                    type="button"
                    onClick={() => {
                      stopBindPolling(config.id);
                      if (isDraft(config)) discardDraft(config.id);
                      else removeExternalNotificationConfig(config.id, index);
                    }}
                    className="mp-btn mp-btn-sm mp-btn-ghost text-error hover:text-error"
                  >
                    {t('common.delete')}
                  </button>
                )}
                <button
                  type="button"
                  disabled={channelLocked || duplicate}
                  aria-expanded={expanded}
                  onClick={() => toggleChannelExpanded(config, configured)}
                  className="mp-btn mp-btn-sm mp-btn-ghost"
                >
                  <span>{expanded ? t('notification.collapse') : t('notification.edit')}</span>
                  <DisclosureChevron expanded={expanded} />
                </button>
              </div>
            </div>

            {formatOnly && !expanded && formatControls && (
              <div className="px-4 py-4 border-t border-border space-y-3">{formatControls}</div>
            )}
            {expanded && (
              <div className="px-4 py-4 border-t border-border bg-bg-canvas space-y-3">
                {config.type === 'customWebhook' && (
                  <>
                    <div>
                      <label className={labelClassName}>{t('notification.webhookUrl')}</label>
                      <input
                        type="url"
                        value={config.url}
                        onChange={(e) => {
                          editChannel({
                            ...config,
                            url: e.target.value,
                          });
                        }}
                        disabled={channelLocked || hasLocked}
                        placeholder={
                          channelLocked || hasLocked
                            ? t('config.lockedSecretPlaceholder')
                            : 'https://'
                        }
                        className={inputClassName}
                      />
                    </div>
                    <div>
                      <label className={labelClassName}>{t('notification.webhookHeaders')}</label>
                      <textarea
                        value={config.headers}
                        onChange={(e) =>
                          editChannel({
                            ...config,
                            headers: e.target.value,
                          })
                        }
                        disabled={channelLocked || hasLocked}
                        placeholder={
                          channelLocked || hasLocked
                            ? t('config.lockedSecretPlaceholder')
                            : t('notification.webhookHeadersPlaceholder')
                        }
                        rows={2}
                        className={inputClassName}
                      />
                    </div>
                    <div>
                      <label className={labelClassName}>
                        <span>{t('notification.webhookBody')}</span>
                        <HelpTip alwaysVisible content={t('notification.webhookBodyHint')} />
                      </label>
                      <textarea
                        value={config.body}
                        onChange={(e) =>
                          editChannel({
                            ...config,
                            body: e.target.value,
                          })
                        }
                        disabled={channelLocked || hasLocked}
                        placeholder={
                          channelLocked || hasLocked
                            ? t('config.lockedSecretPlaceholder')
                            : undefined
                        }
                        rows={3}
                        className={inputClassName}
                      />
                    </div>
                    {desktop && configured && <WebhookAccess config={config} preventGrant={hasLocked} />}
                  </>
                )}

                {config.type === 'telegram' && (
                  <div className="space-y-3">
                    {(['botToken', 'chatId', 'messageThreadId'] as const).map(field => (
                      <label key={field} className="block">
                        <span className={labelClassName}>{t('notification.' + field)}</span>
                        <input
                          type={field === 'botToken' ? 'password' : 'text'}
                          autoComplete="off"
                          spellCheck={false}
                          value={config[field]}
                          onChange={event => editChannel({
                            ...config, [field]: event.target.value, enabled: false,
                          })}
                          disabled={channelLocked || hasLocked}
                          placeholder={channelLocked || hasLocked ? t('config.lockedSecretPlaceholder') : undefined}
                          className={inputClassName}
                        />
                      </label>
                    ))}
                    <p className="text-xs leading-5 text-text-secondary">{t('notification.telegramHint')}</p>
                    {!desktop && <p className="text-xs text-warning">{t('notification.telegramWebHint')}</p>}
                  </div>
                )}

                {config.type === 'bark' && (
                  <div className="space-y-3">
                    <label className="block">
                      <span className={labelClassName}>{t('notification.barkDeviceKey')}</span>
                      <input
                        type="password"
                        autoComplete="off"
                        spellCheck={false}
                        value={config.deviceKey}
                        onChange={event => editChannel({
                          ...config, deviceKey: event.target.value, enabled: false,
                        })}
                        disabled={channelLocked || hasLocked}
                        placeholder={channelLocked || hasLocked ? t('config.lockedSecretPlaceholder') : t('notification.barkDeviceKeyPlaceholder')}
                        className={inputClassName}
                      />
                    </label>
                    <label className="block">
                      <span className={labelClassName}>{t('notification.barkGroup')}</span>
                      <input
                        type="text"
                        autoComplete="off"
                        spellCheck={false}
                        value={config.group}
                        onChange={event => editChannel({
                          ...config, group: event.target.value,
                        })}
                        disabled={channelLocked || hasLocked}
                        placeholder={channelLocked || hasLocked ? t('config.lockedSecretPlaceholder') : 'Obsyc'}
                        className={inputClassName}
                      />
                    </label>
                    <div className="space-y-1.5" role="group" aria-label={t('notification.barkLevel')}>
                      <span className={labelClassName}>{t('notification.barkLevel')}</span>
                      <div className="flex flex-wrap items-center gap-2">
                        {(['active', 'timeSensitive', 'passive', 'critical'] as const).map((level) => (
                          <button
                            key={level}
                            type="button"
                            disabled={channelLocked || hasLocked}
                            aria-pressed={(config.level || 'active') === level}
                            className={clsx('mp-btn mp-btn-sm disabled:opacity-50', (config.level || 'active') === level && 'mp-btn-selected')}
                            onClick={() => editChannel({ ...config, level })}
                          >
                            {t(`notification.barkLevels.${level}`)}
                          </button>
                        ))}
                      </div>
                    </div>
                    <p className="text-xs leading-5 text-text-secondary">{t('notification.barkHint')}</p>
                    {!desktop && <p className="text-xs text-warning">{t('notification.barkWebHint')}</p>}
                  </div>
                )}

                {config.type === 'serverChanMax' && (
                  <div className="space-y-3">
                    <div>
                      <label className={labelClassName}>
                        <span>{t('notification.serverChanSendKey')}</span>
                      </label>
                      <input
                        type="password"
                        autoComplete="off"
                        spellCheck={false}
                        aria-label={t('notification.serverChanSendKey')}
                        value={config.sendKey}
                        onChange={(e) => {
                          editChannel({
                            ...config,
                            sendKey: e.target.value,
                          });
                        }}
                        disabled={channelLocked || hasLocked}
                        placeholder={
                          channelLocked || hasLocked
                            ? t('config.lockedSecretPlaceholder')
                            : t('notification.serverChanSendKeyPlaceholder')
                        }
                        className={inputClassName}
                      />
                    </div>
                    <p className="text-xs leading-5 text-text-secondary">
                      {t('notification.serverChanSendKeyHint')}{' '}
                      <button
                        type="button"
                        className="underline underline-offset-2 hover:text-text-primary"
                        onClick={() => {
                          const url = 'https://doc.max.ft07.com/quickstart/';
                          if (isTauri()) void openUrl(url);
                          else window.open(url, '_blank', 'noopener,noreferrer');
                        }}
                      >
                        {t('notification.serverChanDocs')}
                      </button>
                    </p>
                  </div>
                )}

                {config.type === 'qqBot' && (() => {
                  // A new Web binding has complete credentials until the next redacted reload.
                  const bound = configured && !channelLocked;
                  return (
                    <div className="space-y-3">
                      {formatControls}
                      {config.format === 'markdown' && (
                        <p className="text-xs leading-5 text-text-secondary">{t('notification.qqMarkdownHint')}</p>
                      )}
                      <QqBotKeyPanel config={config} disabled={channelLocked || hasLocked}
                        onSelect={() => {
                          setExpandedOverrides(prev => ({ ...prev, [config.id]: true }));
                          stopBindPolling(config.id);
                        }}>
                      {!bindState && (
                        <>
                          <p className="text-xs leading-5 text-text-secondary">
                            {t('notification.qqBindHint')}
                          </p>
                          {bound ? (
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="text-xs font-medium text-success">
                                {t('notification.qqBoundInfo', {
                                  appId: config.appId,
                                  tail: config.userOpenid.slice(-6),
                                })}
                              </span>
                              <button
                                type="button"
                                disabled={channelLocked || hasLocked}
                                onClick={() => void startBind(config)}
                                className="mp-btn mp-btn-sm disabled:opacity-50"
                              >
                                <QrCode className="w-3.5 h-3.5" />
                                <span>{t('notification.qqRebind')}</span>
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              disabled={channelLocked || hasLocked}
                              onClick={() => void startBind(config)}
                              className="mp-btn mp-btn-sm disabled:opacity-50"
                            >
                              <QrCode className="w-3.5 h-3.5" />
                              <span>{t('notification.qqBindButton')}</span>
                            </button>
                          )}
                        </>
                      )}

                      {bindState && (
                        <div className="flex flex-wrap items-start gap-5">
                          {awaitingScan &&
                            bindState.qrImage && (
                              <div className="w-[144px] h-[144px] p-2 rounded-md border border-border-strong bg-white shrink-0 flex items-center justify-center">
                                <img
                                  src={bindState.qrImage}
                                  alt={t('notification.qqScanTip')}
                                  className="w-full h-full object-contain"
                                />
                              </div>
                            )}
                          <div className="flex-1 min-w-[220px] space-y-2">
                            {awaitingScan && (
                              <>
                                <div className="text-sm font-semibold text-text-primary">
                                  {t('notification.qqScanTip')} ·{' '}
                                  {bindState.phase === 'scanned'
                                    ? t('notification.qqBindScanned')
                                    : t('notification.qqBindWaiting')}
                                </div>
                                <p className="text-xs leading-5 text-text-secondary">
                                  {t('notification.qqBindHint')}
                                </p>
                                {bindState.qrUrl && (
                                  <button
                                    type="button"
                                    onClick={() => isTauri() ? void openUrl(bindState.qrUrl) : void window.open(bindState.qrUrl, '_blank', 'noopener,noreferrer')}
                                    className="mp-btn mp-btn-sm"
                                  >
                                    {t('notification.qqOpenBindPage')}
                                  </button>
                                )}
                              </>
                            )}
                            {!awaitingScan && (
                              <>
                                <p role="status" className="text-xs text-error">
                                  {bindState.phase === 'error' && bindState.message
                                    ? t('notification.qqBindFailed', { error: bindState.message })
                                    : t(bindingLabels[bindState.phase])}
                                </p>
                                <button
                                  type="button"
                                  onClick={() => void startBind(config)}
                                  className="mp-btn mp-btn-sm"
                                >
                                  <QrCode className="w-3.5 h-3.5" />
                                  <span>{t('notification.qqBindButton')}</span>
                                </button>
                              </>
                            )}
                          </div>
                        </div>
                      )}
                      </QqBotKeyPanel>
                    </div>
                  );
                })()}
              </div>
            )}

            {!duplicate && (testing || (!channelLocked && channelDelivery?.result)) && (
              <div className="px-4 py-2 border-t border-border bg-bg-elevated text-xs text-text-secondary">
                {testing && <div role="status">{t('notification.testSending')}</div>}
                {!channelLocked && channelDelivery?.result && <div><DeliveryReceipt result={channelDelivery.result} /></div>}
              </div>
            )}
          </article>
        );
      })}

      {show('notification.historyTitle') && 'snapshot' in deliveryHistory && (
        <>
          {deliveryHistory.status === 'stale' && (
            <p className="text-xs text-text-muted" role="status">{t('notification.historyStale')}</p>
          )}
          <NotificationHistory snapshot={deliveryHistory.snapshot} />
        </>
      )}
      {show('notification.historyTitle') && deliveryHistory.status === 'legacy' && <LatestDelivery latest={notificationHistory.latest} />}
      {show('notification.historyTitle') && deliveryHistory.status === 'unavailable' && (
        <p className="text-xs text-text-muted" role="status">{t('notification.historyUnavailable')}</p>
      )}

      <div hidden={!show()} className="mp-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="mp-card-title">{t('notification.botRemoteRedirectTitle')}</h3>
          <p className="text-xs text-text-muted">{t('notification.botRemoteRedirectHint')}</p>
        </div>
        <button
          type="button"
          className="mp-btn mp-btn-sm"
          onClick={() => useAppStore.getState().setSettingsTargetSection('remote#card-bot-control')}
        >
          {t('notification.botRemoteRedirectAction')} →
        </button>
      </div>
    </section>
  );
}
