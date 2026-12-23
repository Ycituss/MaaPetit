import { FloatingScroll } from '@/components/ui/FloatingScroll';
import { PageFrame, PageHeader, PageHeaderTabs } from '@/components/ui/PageFrame';
import { Button } from '@/components/ui/Button';
import { SettingsSearch, useSettingsSearch, useSettingsHighlights } from './settings/SettingsSearch';
import { SettingFilter, showAllSettings, type SettingMatch } from './settings/settingFilter';
import { settingsPages, resolveSettingsTarget, type SettingsNavIcon } from './settings/navigation';
import { Fragment, useState, useEffect, useLayoutEffect, useRef, useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Archive,
  ArrowLeft,
  Bell,
  Bot,
  FileText,
  Gauge,
  Gamepad2,
  Globe,
  Info,
  Keyboard,
  Layers,
  MessageSquareWarning,
  Monitor,
  Palette,
  Radio,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
  type LucideIcon,
} from 'lucide-react';
import clsx from 'clsx';
import { useIsMobile } from '@/hooks/useIsMobile';
import { useOptionalShell } from '@/components/shell/ShellContext';

import { useAppStore } from '@/stores/appStore';
import { useShallow } from 'zustand/react/shallow';
import type { FailureFeedback } from '@/utils/taskFailureFeedback';
import type { CustomAccent } from '@/themes';
import { isTauri } from '@/utils/paths';
import { playInterfaceEntry } from '@/utils/interfaceMotion';
import { SelectionIndicator } from '@/components/ui/SelectionIndicator';
import { ConfirmDialog } from './ConfirmDialog';
import {
  AppearanceSection,
  OverlaySection,
  GameEngineSection,
  TaskRuntimeSection,
  HotkeysPageSection,
  RemoteAccessSection,
  AiAssistantSection,
  PrivacySection,
  LogsStorageSection,
  BackupSection,
  BenchmarkSection,
  NetworkSection,
  GeneralSection,
  NotificationSection,
  UpdateSection,
  DebugSection,
  FeedbackSection,
  AboutSection,
  CustomAccentModal,
} from './settings';

const SETTINGS_NAV_ICONS: Record<SettingsNavIcon, LucideIcon> = {
  palette: Palette,
  sliders: SlidersHorizontal,
  layers: Layers,
  monitor: Monitor,
  gamepad: Gamepad2,
  keyboard: Keyboard,
  bell: Bell,
  radio: Radio,
  bot: Bot,
  shield: ShieldCheck,
  'file-text': FileText,
  archive: Archive,
  globe: Globe,
  refresh: RefreshCw,
  terminal: Terminal,
  gauge: Gauge,
  feedback: MessageSquareWarning,
  info: Info,
};
interface SettingsPageProps {
  onClose?: () => void;
}

export function SettingsPage({ onClose }: SettingsPageProps) {
  const { t } = useTranslation();
  const isDesktopShell = Boolean(useOptionalShell());
  const tauriRuntime = isTauri();
  const {
    setCurrentPage,
    projectInterface,
    customAccents,
    addCustomAccent,
    updateCustomAccent,
    removeCustomAccent,
    confirmBeforeDelete,
    language,
    interfaceMotionEnabled,
    settingsTargetSection,
    setSettingsTargetSection,
  } = useAppStore(
    useShallow((state) => ({
      setCurrentPage: state.setCurrentPage,
      projectInterface: state.projectInterface,
      customAccents: state.customAccents,
      addCustomAccent: state.addCustomAccent,
      updateCustomAccent: state.updateCustomAccent,
      removeCustomAccent: state.removeCustomAccent,
      confirmBeforeDelete: state.confirmBeforeDelete,
      language: state.language,
      interfaceMotionEnabled: state.interfaceMotionEnabled,
      settingsTargetSection: state.settingsTargetSection,
      setSettingsTargetSection: state.setSettingsTargetSection,
    })),
  );

  // 自定义强调色编辑状态
  const [isAccentModalOpen, setIsAccentModalOpen] = useState(false);
  const [editingAccent, setEditingAccent] = useState<CustomAccent | null>(null);
  const [pendingDeleteAccentId, setPendingDeleteAccentId] = useState<string | null>(null);
  const [undoDeletedAccent, setUndoDeletedAccent] = useState<CustomAccent | null>(null);
  const undoTimerRef = useRef<number | null>(null);

  // 打开创建模态框
  const openCreateAccentModal = useCallback(() => {
    setEditingAccent(null);
    setIsAccentModalOpen(true);
  }, []);

  // 打开编辑模态框
  const openEditAccentModal = useCallback((accent: CustomAccent) => {
    setEditingAccent(accent);
    setIsAccentModalOpen(true);
  }, []);

  // 关闭模态框
  const handleCloseAccentModal = useCallback(() => {
    setIsAccentModalOpen(false);
    setEditingAccent(null);
  }, []);

  // 保存强调色
  const handleSaveAccent = useCallback(
    (accent: CustomAccent) => {
      if (editingAccent) {
        updateCustomAccent(editingAccent.id, accent);
      } else {
        addCustomAccent(accent);
      }
    },
    [editingAccent, addCustomAccent, updateCustomAccent],
  );

  // 执行删除
  const performDeleteCustomAccent = useCallback(
    (id: string) => {
      const accent = customAccents.find((a) => a.id === id);
      if (!accent) return;

      if (undoTimerRef.current) {
        window.clearTimeout(undoTimerRef.current);
        undoTimerRef.current = null;
      }

      removeCustomAccent(id);
      setUndoDeletedAccent(accent);
      undoTimerRef.current = window.setTimeout(() => {
        setUndoDeletedAccent(null);
        undoTimerRef.current = null;
      }, 5000);
    },
    [customAccents, removeCustomAccent],
  );

  // 处理删除（可能需要确认）
  const handleDeleteAccent = useCallback(
    (id: string) => {
      if (confirmBeforeDelete) {
        setPendingDeleteAccentId(id);
      } else {
        performDeleteCustomAccent(id);
      }
    },
    [confirmBeforeDelete, performDeleteCustomAccent],
  );

  // 撤销删除
  const handleUndoDeleteAccent = useCallback(() => {
    if (!undoDeletedAccent) return;
    if (undoTimerRef.current) {
      window.clearTimeout(undoTimerRef.current);
      undoTimerRef.current = null;
    }
    addCustomAccent(undoDeletedAccent);
    setUndoDeletedAccent(null);
  }, [undoDeletedAccent, addCustomAccent]);

  useEffect(() => {
    return () => {
      if (undoTimerRef.current) window.clearTimeout(undoTimerRef.current);
    };
  }, []);

  const updates = Boolean(projectInterface?.mirrorchyan_rid || projectInterface?.github);
  const tocItems = useMemo(() => settingsPages(tauriRuntime, updates), [tauriRuntime, updates]);
  const [query, setQuery] = useState('');
  const [picked, setPicked] = useState('');
  const matches = useSettingsSearch(tocItems, query);
  const panesRef = useSettingsHighlights(matches?.size ? query : '');
  const visiblePages = matches ? tocItems.filter(item => matches.has(item.id)) : tocItems;
  const settingsNavLayoutKey = `${language}|${tocItems
    .map((item) => `${item.id}:${t(item.labelKey)}`)
    .join('|')}`;

  // 当前选中的单分组（左侧点击直接切换右侧渲染分组）
  const [failure, setFailure] = useState<FailureFeedback>();
  const [activeSection, setActiveSection] = useState('appearance');
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const settingsNavRef = useRef<HTMLElement>(null);
  const isMobile = useIsMobile();

  const originalSection = tocItems.find(item => item.id === activeSection)?.id ?? tocItems[0]?.id ?? '';
  const effectiveSection = (matches
    ? (matches.has(picked) ? picked : undefined)
      ?? (matches.get(activeSection)?.size ? activeSection : undefined)
      ?? visiblePages.find(item => matches.get(item.id)?.size)?.id
      ?? visiblePages[0]?.id
    : originalSection) ?? '';
  // Reuse the context when another keystroke leaves the same controls visible.
  const signature = [...(matches?.get(effectiveSection) ?? [])].join('\0');
  const match = useMemo<SettingMatch>(() => {
    if (!signature) return showAllSettings;
    const keys = new Set(signature.split('\0'));
    return (...names) => names.some(name => keys.has(name));
  }, [signature]);
  const changeQuery = useCallback((value: string) => {
    setDestination(undefined);
    setQuery(value);
    setPicked('');
    scrollContainerRef.current?.scrollTo({ top: 0 });
    settingsNavRef.current?.scrollTo({ top: 0 });
  }, []);
  const previousSectionRef = useRef(effectiveSection);

  useLayoutEffect(() => {
    if (previousSectionRef.current === effectiveSection) return;
    previousSectionRef.current = effectiveSection;
    if (matches) return;
    const animation = playInterfaceEntry(scrollContainerRef.current, interfaceMotionEnabled);
    return () => animation?.cancel();
  }, [effectiveSection, interfaceMotionEnabled, matches]);

  const [destination, setDestination] = useState<ReturnType<typeof resolveSettingsTarget>>();
  useEffect(() => {
    if (!destination || destination.section !== effectiveSection) return;
    const { anchor } = destination;
    if (!anchor) return;
    let card: HTMLElement | null = null;
    let timer: number | undefined;
    const highlight = ['ring-2', 'ring-accent'];
    const clear = () => card?.classList.remove(...highlight);
    const frame = requestAnimationFrame(() => {
      const pane = scrollContainerRef.current;
      if (!pane) return;
      card = document.getElementById(anchor);
      if (!card || !pane.contains(card)) return;
      for (let el: HTMLElement | null = card; el && el !== pane; el = el.parentElement) {
        if (el instanceof HTMLDetailsElement) el.open = true;
      }
      card.scrollIntoView({
        behavior: interfaceMotionEnabled ? 'smooth' : 'instant',
        block: 'center',
      });
      card.classList.add(...highlight);
      timer = window.setTimeout(clear, 1500);
    });
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(timer);
      clear();
    };
  }, [destination, effectiveSection, interfaceMotionEnabled]);
  const selectSection = useCallback((sectionId: string) => {
    if (matches) {
      setPicked(sectionId);
      scrollContainerRef.current?.scrollTo({ top: 0 });
      return;
    }
    if (sectionId !== 'feedback') setFailure(undefined);
    setDestination(undefined);
    setActiveSection(sectionId);
    scrollContainerRef.current?.scrollTo({ top: 0 });
  }, [matches]);

  // 由外部（如更新气泡里的加速下载入口）指定的目标分区，进入设置页后直接切换过去
  useEffect(() => {
    if (!settingsTargetSection) return;
    const target = resolveSettingsTarget(
      typeof settingsTargetSection === 'string' ? settingsTargetSection : 'feedback',
    );
    if (!projectInterface && target.section === 'update') return;
    if (tocItems.some((item) => item.id === target.section)) {
      setFailure(
        typeof settingsTargetSection === 'string' ? undefined : settingsTargetSection.failure,
      );
      setQuery('');
      setActiveSection(target.section);
      setDestination(target);
      scrollContainerRef.current?.scrollTo({ top: 0 });
    }
    setSettingsTargetSection(null);
  }, [projectInterface, settingsTargetSection, setSettingsTargetSection, tocItems]);

  // Keep the section the user was editing mounted while a query previews another one.
  // This also keeps drafts and avoids rebuilding the original controls on Escape.
  const sections = useMemo<Record<string, React.ReactNode>>(() => ({
    appearance: (
      <AppearanceSection
        onOpenCreateAccentModal={openCreateAccentModal}
        onOpenEditAccentModal={openEditAccentModal}
        onDeleteAccent={handleDeleteAccent}
      />
    ),
    startup: <GeneralSection />,
    overlays: <OverlaySection />,
    'game-engine': <GameEngineSection />,
    'task-runtime': <TaskRuntimeSection />,
    hotkeys: <HotkeysPageSection />,
    notification: <NotificationSection />,
    remote: <RemoteAccessSection />,
    'ai-assistant': <AiAssistantSection />,
    privacy: <PrivacySection />,
    logs: <LogsStorageSection />,
    backup: <BackupSection />,
    network: <NetworkSection />,
    update: <UpdateSection mode="update" />,
    benchmark: <BenchmarkSection />,
    debug: <DebugSection />,
    feedback: <FeedbackSection failure={failure} />,
    about: <AboutSection />,
  }), [openCreateAccentModal, openEditAccentModal, handleDeleteAccent, failure]);

  const mobileToolbar = isMobile && visiblePages.length > 0 && (
    <PageHeaderTabs
      overflowLabel={t('common.more')}
      ariaLabel={t('settings.title')}
      activeId={effectiveSection}
      items={visiblePages.map((item) => ({ id: item.id, content: t(item.labelKey), ariaLabel: t(item.labelKey) }))}
      layoutKey={visiblePages.map((item) => t(item.labelKey)).join('|')}
      onSelect={selectSection}
    />
  );

  return (
    <PageFrame split className="mp-motion-scope mp-settings">
      <PageHeader
        title={t('settings.title')}
        leading={
          !isDesktopShell ? (
            <Button
              variant="quiet"
              iconOnly
              icon={<ArrowLeft className="size-4" />}
              ariaLabel={t('common.backToTasks')}
              tooltip={t('common.backToTasks')}
              onClick={onClose ?? (() => setCurrentPage('main'))}
            />
          ) : undefined
        }
        context={effectiveSection === 'feedback' ? (
          <span className="max-sm:hidden text-xs text-text-muted whitespace-nowrap">
            {t('feedback.temporary')}
          </span>
        ) : undefined}
        navigation={isMobile ? mobileToolbar || undefined : <SettingsSearch value={query} onChange={changeQuery} />}
        actions={isMobile ? <SettingsSearch value={query} onChange={changeQuery} /> : undefined}
      />
      {/* 主体区域：左侧纯文本目录 + 右侧单分组全宽内容 */}
      <div ref={panesRef} className="mp-page-panes flex-1 min-h-0 flex overflow-hidden relative">
        {/* 桌面端：左侧固定目录索引 */}
        {!isMobile && (
          <FloatingScroll
            as="nav"
            frameClassName="w-[204px] shrink-0 border-r border-border/60 bg-bg-secondary/55 backdrop-blur-md"
            ref={settingsNavRef}
            aria-label={t('settings.title')}
            className="mp-pane-scroll relative flex flex-col gap-0.5 px-2.5 py-2.5"
          >
            {!matches && <SelectionIndicator
              containerRef={settingsNavRef}
              activeKey={effectiveSection}
              variant="nav"
              layoutKey={settingsNavLayoutKey}
              traverseOrdered
            />}
            {visiblePages.map((item, index) => {
              const isActive = effectiveSection === item.id;
              const Icon = SETTINGS_NAV_ICONS[item.icon];
              return (
                <Fragment key={item.id}>
                  {visiblePages[index - 1]?.group !== item.group && (() => {
                    const pinSupportBottom = !matches && index > 0 && item.group === 'support';
                    return (
                      <div
                        className={clsx(
                          'px-2.5 pb-1 text-caption font-semibold tracking-wide text-text-muted/85 select-none',
                          index ? 'pt-2.5 border-t border-border/50' : 'pt-0.5',
                          pinSupportBottom ? 'mt-auto' : index > 0 && 'mt-1',
                        )}
                      >
                        {t('settings.navGroups.' + item.group)}
                      </div>
                    );
                  })()}
                  <button
                    aria-current={isActive ? 'page' : undefined}
                    data-mp-tooltip={t(item.labelKey)}
                    type="button"
                    onClick={() => selectSection(item.id)}
                    data-selection-key={item.id}
                    className={clsx(
                      'relative z-[1] w-full h-[30px] shrink-0 flex items-center gap-2 px-2.5 rounded-md text-body text-left',
                      matches ? 'transition-none' : 'transition-colors',
                      isActive && matches && 'bg-[var(--mp-selected-bg)]',
                      isActive
                        ? 'text-accent font-semibold'
                        : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary',
                    )}
                  >
                    <Icon
                      className={clsx(
                        'w-[15px] h-[15px] shrink-0',
                        isActive ? 'text-accent' : 'text-text-muted',
                      )}
                      aria-hidden="true"
                    />
                    <span className="truncate">{t(item.labelKey)}</span>
                    {!!matches?.get(item.id)?.size && (
                      <span className="ml-auto pl-1.5 text-caption tabular-nums">{matches.get(item.id)?.size}</span>
                    )}
                  </button>
                </Fragment>
              );
            })}
          </FloatingScroll>
        )}

        {/* 右侧单分组全宽内容 */}
        <span className="sr-only" role="status">
          {tocItems.filter((item) => item.id === effectiveSection).map((item) => t(item.labelKey))}
        </span>
        <FloatingScroll className="mp-pane-scroll" ref={scrollContainerRef}>
          <div className="w-full min-h-[calc(100%-var(--mp-pane-inset))] flex flex-col px-3 py-4 md:px-6 md:py-5">
            {matches?.size === 0 && <p role="status" className="py-8 text-center text-text-muted">{t('settings.searchEmpty')}</p>}
            <div hidden={effectiveSection !== originalSection} className="contents">
              <SettingFilter.Provider value={effectiveSection === originalSection ? match : showAllSettings}>
                {sections[originalSection]}
              </SettingFilter.Provider>
            </div>
            {effectiveSection && effectiveSection !== originalSection && (
              <SettingFilter.Provider value={match}>{sections[effectiveSection]}</SettingFilter.Provider>
            )}
          </div>
        </FloatingScroll>
      </div>

      {/* 自定义强调色编辑模态框 */}
      <CustomAccentModal
        isOpen={isAccentModalOpen}
        editingAccent={editingAccent}
        onClose={handleCloseAccentModal}
        onSave={handleSaveAccent}
      />

      {/* 删除自定义强调色确认框 */}
      <ConfirmDialog
        open={pendingDeleteAccentId !== null}
        title={t('settings.deleteCustomAccent')}
        message={t('settings.deleteCustomAccentConfirm')}
        cancelText={t('common.cancel')}
        confirmText={t('common.confirm')}
        destructive
        onCancel={() => setPendingDeleteAccentId(null)}
        onConfirm={() => {
          if (pendingDeleteAccentId) performDeleteCustomAccent(pendingDeleteAccentId);
          setPendingDeleteAccentId(null);
        }}
      />

      {/* Undo 删除提示 */}
      {undoDeletedAccent && (
        <div className="fixed bottom-5 left-1/2 -translate-x-1/2 z-50">
          <div className="mxu-overlay-surface flex items-center gap-3 px-4 py-3 rounded-xl border border-border bg-bg-secondary shadow-2xl">
            <span className="text-sm text-text-secondary">
              {t('settings.customAccentDeleted', { name: undoDeletedAccent.name })}
            </span>
            <button
              type="button"
              onClick={handleUndoDeleteAccent}
              className="px-3 py-1.5 rounded-lg text-sm font-medium bg-bg-tertiary hover:bg-bg-hover text-text-secondary transition-colors"
            >
              {t('common.undo')}
            </button>
          </div>
        </div>
      )}
    </PageFrame>
  );
}
