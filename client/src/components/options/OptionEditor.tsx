import { GameLanguageNotice } from '@/components/ui/GameLanguageNotice';
import { NeighborGiftSelect, NeighborVisitEditor } from './NeighborVisitEditor';
import { SearchableSelect } from '@/components/ui/SearchableSelect';
import { DisclosureChevron } from '@/components/ui/Disclosure';
import {
  Suspense,
  useState,
  useMemo,
  useEffect,
  useRef,
  useId,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import {
  hasLockedSecrets,
  isDesktopSealedSecretValue,
  isGlobalPasswordOptionLocked,
  isPasswordOptionLocked,
  isSealedSecretValue,
  isSpecialTaskLocked,
} from '@/utils/lockedSecrets';
import { useAppStore } from '@/stores/appStore';
import {
  createDefaultOptionValue,
  isControllerAllowed,
  isResourceAllowed,
  findMxuOptionByKey,
  findSwitchCase,
  getCheckboxMaxCount,
  getCheckboxMinCount,
  countFilledInputs,
  getInputFieldPatternError,
  getInputMinFilled,
  normalizeInputFieldValue,
  nodeParams,
} from '@/tasks';
import { useShallow } from 'zustand/react/shallow';
import { loadIconAsDataUrl, resolveI18nText, useResolvedContent } from '@/services/contentResolver';
import type { OptionValue, CaseItem, InputItem, OptionDefinition } from '@/types/interface';
import clsx from 'clsx';
import {
  AlertCircle,
  Eye,
  EyeOff,
  CircleHelp,
  Loader2,
  FileText,
  Link,
  Check,
} from 'lucide-react';
import i18n, { getInterfaceLangKey } from '@/i18n';
import { screenshotDirectories } from '@/utils/screenshotFolder';
import { stripInlineRichText } from '@/utils/richText';
import { SwitchButton, TextInput, FileInput, TimeInput, HotkeyInput, ColorInput } from '@/components/ui/FormControls';
import { GameKeyInput } from './GameKeyInput';
import { CHOICE_CONTROLS, FIELD_CONTROLS } from './specialControls';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { RichLabel } from './RichLabel';
import { Tooltip } from '@/components/ui/Tooltip';
import { HelpTip } from '@/components/ui/HelpTip';

/** 判断 switch 类型的选项是否有子选项 */
export function switchHasNestedOptions(optionDef: OptionDefinition): boolean {
  if (optionDef.type !== 'switch') return false;
  // SwitchOption 的 cases 是 [CaseItem, CaseItem]，始终有两个元素
  return optionDef.cases.some((c: CaseItem) => c.option && c.option.length > 0);
}

/** 子选项展开按钮 */
function OptionCollapseArrow({
  collapsed,
  onToggle,
  disabled = false,
}: {
  collapsed: boolean;
  onToggle: () => void;
  disabled?: boolean;
}) {
  const { t } = useTranslation();
  return (
    <button
      type="button"
      onClick={(e) => {
        // 所在行整体点击会切换开关/下拉框，必须阻止冒泡
        e.stopPropagation();
        onToggle();
      }}
      disabled={disabled}
      aria-expanded={!collapsed}
      aria-label={collapsed ? t('optionEditor.expandOptions') : t('optionEditor.collapseOptions')}
      data-mp-tooltip={collapsed ? t('optionEditor.expandOptions') : t('optionEditor.collapseOptions')}
      // ml-auto：吸收行内剩余空白（label 受 max-w-[60%] 限制无法全部吸收），
      // 让箭头紧贴开关/下拉框，空隙只留在箭头左侧
      className="p-1 rounded-lg hover:bg-bg-hover flex-shrink-0 ml-auto disabled:cursor-not-allowed disabled:opacity-50"
    >
      <DisclosureChevron expanded={!collapsed} />
    </button>
  );
}

/** 异步加载图标组件 */
function AsyncIcon({
  icon,
  basePath,
  className,
}: {
  icon?: string;
  basePath: string;
  className?: string;
}) {
  const [iconUrl, setIconUrl] = useState<string | undefined>(undefined);

  useEffect(() => {
    if (!icon) {
      setIconUrl(undefined);
      return;
    }
    let cancelled = false;
    void loadIconAsDataUrl(icon, basePath).then((url) => {
      if (!cancelled) setIconUrl(url);
    });
    return () => {
      cancelled = true;
    };
  }, [icon, basePath]);

  if (!iconUrl) return null;
  return <img src={iconUrl} alt="" className={className} />;
}

interface OptionUsageHint {
  label: string;
  description: string;
}

interface OptionEditorProps {
  /** 全局作用域下可省略（值读写 store.globalOptionValues） */
  instanceId?: string;
  taskId?: string;
  optionKey: string;
  value?: OptionValue;
  /** 嵌套层级，用于缩进显示 */
  depth?: number;
  /** 是否禁用编辑（只读模式） */
  disabled?: boolean;
  /** 全局作用域：值读写 store.globalOptionValues，用于设置页全局设置编辑 */
  globalScope?: boolean;
  /** 是否继承父级不兼容状态 */
  controllerIncompatible?: boolean;
  /** 父级不兼容原因（用于嵌套提示文案） */
  parentIncompatibilityReason?: IncompatibilityReason;
  /** 选项的使用场景提示，保留编辑能力。 */
  inactiveHint?: OptionUsageHint;
  /** 同一选项在当前模式下的用途不同时，替换显示名称。 */
  labelOverride?: string;
}

type IncompatibilityReason = 'controller' | 'resource';

/** 显示带图标的标签（仅标签本身） */
function OptionLabel({
  label,
  icon,
  basePath,
}: {
  label: string;
  icon?: string;
  basePath: string;
}) {
  return (
    <div className="flex items-center gap-1.5 min-w-[80px]">
      {icon && (
        <AsyncIcon
          icon={icon}
          basePath={basePath}
          className="w-4 h-4 object-contain flex-shrink-0"
        />
      )}
      <RichLabel text={label} className="text-sm text-text-primary" />
    </div>
  );
}

/** 显示带图标的标签 + 控制器不兼容警告提示 */
function OptionLabelWithIncompatible({
  label,
  icon,
  basePath,
  incompatibleReason,
  description,
  translations,
  inactiveHint,
}: {
  label: string;
  icon?: string;
  basePath: string;
  incompatibleReason?: string;
  description?: string;
  translations?: Record<string, string>;
  inactiveHint?: OptionUsageHint;
}) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <OptionDescription description={description} basePath={basePath} translations={translations} label={i18n.t('taskRuntime.helpTipSuffix', { label: stripInlineRichText(label) })}>
        <OptionLabel label={label} icon={icon} basePath={basePath} />
      </OptionDescription>
      {inactiveHint && (
        <Tooltip content={inactiveHint.description}>
          <span tabIndex={0} className="cursor-help rounded-lg bg-bg-primary px-1.5 py-0.5 text-caption text-text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/50">
            {inactiveHint.label}
          </span>
        </Tooltip>
      )}
      {incompatibleReason && (
        <Tooltip content={incompatibleReason}>
          <AlertCircle className="w-3.5 h-3.5 text-warning flex-shrink-0" />
        </Tooltip>
      )}
    </div>
  );
}

// 界面展示：未选择控制器/资源时不标记为不兼容
function isOptionControllerIncompatible(
  optionDef: OptionDefinition | null | undefined,
  controllerName: string | undefined,
): boolean {
  return !isControllerAllowed(optionDef, controllerName, 'allow');
}

function isOptionResourceIncompatible(
  optionDef: OptionDefinition | null | undefined,
  resourceName: string | undefined,
): boolean {
  return !isResourceAllowed(optionDef, resourceName, 'allow');
}

/** 显示选项描述文本（支持文件/URL/直接文本，以及 Markdown/HTML 和本地图片） */
function OptionDescription({
  description,
  basePath,
  translations,
  label,
  inverted = false,
  children,
}: {
  description?: string;
  basePath: string;
  translations?: Record<string, string>;
  label?: string;
  inverted?: boolean;
  children?: ReactNode;
}) {
  const { t } = useTranslation();
  const resolved = useResolvedContent(description, basePath, translations);
  const preview = useRef<HTMLDialogElement>(null);
  const resolvedText = resolveI18nText(description, translations).trim();
  const imageOnly = Boolean(resolvedText && /^!\[[^\]]*\]\([^)]+\)$/.test(resolvedText));

  if (!description && !resolved.loading) return <>{children}</>;

  // Image-only help needs a visible affordance even outside a group/option row.
  if (imageOnly) {
    const illustration = resolved.html ? (
      <div className="[&_p]:m-0 [&_img]:block [&_img]:mx-auto [&_img]:max-w-full [&_img]:object-contain"
        dangerouslySetInnerHTML={{ __html: resolved.html }} />
    ) : resolved.error ? t('optionEditor.loadDescriptionFailed') : t('optionEditor.loadingDescription');
    return (
      <>
        {children}
        <Tooltip side="right" align="center" maxWidth="max-w-[calc(100vw-2rem)]"
          content={<div className="w-[min(540px,80vw)] [&_img]:max-h-[70vh]">{illustration}</div>}>
          <button type="button" aria-label={label} aria-haspopup="dialog"
            className="inline-flex shrink-0 items-center justify-center rounded p-0.5 text-text-muted hover:text-accent focus-visible:ring-2 focus-visible:ring-accent/50"
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              if (preview.current && !preview.current.open) {
                preview.current.showModal();
              }
            }}>
            <CircleHelp className="h-4 w-4" />
          </button>
        </Tooltip>
        {createPortal(
          <dialog ref={preview} aria-label={label}
            className="m-auto max-w-[94vw] cursor-zoom-out rounded-lg bg-bg-tertiary p-2 backdrop:bg-black/60 [&_img]:max-h-[88vh]"
            onClick={(event) => {
              event.stopPropagation();
              event.currentTarget.close();
            }}>
            {illustration}
          </dialog>, document.body,
        )}
      </>
    );
  }

  return (
    <HelpTip label={label} inverted={inverted} children={children} content={
    <div className="space-y-1">
      {resolved.loading && <div role="status" className="flex items-center gap-1.5 text-xs text-text-muted">
        <Loader2 className="w-3 h-3 animate-spin" /><span>{t('optionEditor.loadingDescription')}</span>
      </div>}
      {/* 来源提示 */}
      {resolved.loaded && resolved.type !== 'text' && (
        <div className="flex items-center gap-1 text-micro text-text-muted">
          {resolved.type === 'file' ? (
            <FileText className="w-3 h-3" />
          ) : (
            <Link className="w-3 h-3" />
          )}
          <span>
            {t(
              resolved.type === 'file'
                ? 'optionEditor.loadedFromFile'
                : 'optionEditor.loadedFromUrl',
            )}
          </span>
        </div>
      )}
      {/* 加载错误提示 */}
      {resolved.error && resolved.type !== 'text' && (
        <div role="alert" className="flex items-center gap-1 text-micro text-warning">
          <AlertCircle className="w-3 h-3" />
          <span>
            {t('optionEditor.loadDescriptionFailed')}: {resolved.error}
          </span>
        </div>
      )}
      {/* 内容 */}
      {resolved.html && (
        <div
          className="text-xs text-text-secondary [&_p]:my-0.5 [&_a]:text-accent [&_a]:hover:underline"
          dangerouslySetInnerHTML={{ __html: resolved.html }}
        />
      )}
    </div>
    } />
  );
}

/** 输入字段组件，支持验证 */
export function MaskedOptionInput({
  label, className, disabled, ...props
}: React.ComponentProps<typeof TextInput> & { label: string }) {
  const [revealed, setRevealed] = useState(false);

  useEffect(() => {
    if (disabled) setRevealed(false);
  }, [disabled]);

  const visible = revealed && !disabled;
  const hint = i18n.t(visible ? 'taskRuntime.hideInput' : 'taskRuntime.showInput', { label });
  const Icon = visible ? EyeOff : Eye;

  return (
    <div
      className={clsx('relative', className)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setRevealed(false);
      }}
    >
      <TextInput
        {...props}
        disabled={disabled}
        type={visible ? 'text' : 'password'}
        sensitive
        className="w-full !pr-9 [&::-ms-reveal]:hidden"
      />
      <button
        type="button"
        data-mp-tooltip={hint}
        aria-label={hint}
        aria-pressed={visible}
        disabled={disabled}
        onClick={() => setRevealed((current) => !current)}
        // Keep the centering offset when mp-motion-scope animates button translate on hover and press.
        className="absolute right-1 top-1/2 -translate-y-1/2! rounded p-1.5 text-text-muted hover:text-text-primary focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-50"
      >
        <Icon aria-hidden="true" className="h-4 w-4" />
      </button>
    </div>
  );
}

function InputField({
  input,
  defaultDirectory,
  value,
  onChange,
  langKey,
  resolveI18nText,
  basePath,
  disabled,
  isMxuOption = false,
  isHotkey = false,
  labelContent,
  forceError = false,
  minimumId,
  fieldName,
  locked,
  t,
}: {
  input: InputItem;
  defaultDirectory?: string;
  value: string;
  onChange: (val: string) => void;
  langKey: string;
  resolveI18nText: (text: string | undefined, lang: string) => string;
  basePath: string;
  disabled?: boolean;
  isMxuOption?: boolean;
  isHotkey?: boolean;
  labelContent?: ReactNode;
  forceError?: boolean;
  minimumId?: string;
  fieldName: string;
  locked: boolean;
  t?: (key: string) => string;
}) {
  // 对于 MXU 内置选项，使用 t() 翻译
  const errorId = useId();
  const inputLabel =
    isMxuOption && t
      ? t(input.label || input.name)
      : resolveI18nText(input.label, langKey) || input.name;
  const inputDescription =
    isMxuOption && t
      ? input.description
        ? t(input.description)
        : undefined
      : resolveI18nText(input.description, langKey);
  const patternMsg =
    isMxuOption && t
      ? input.pattern_msg
        ? t(input.pattern_msg)
        : undefined
      : resolveI18nText(input.pattern_msg, langKey);
  const inputPlaceholder =
    isMxuOption && t
      ? input.placeholder
        ? t(input.placeholder)
        : input.default || undefined
      : resolveI18nText(input.placeholder, langKey) || input.default || undefined;

  // 验证输入（忽略首尾空白；空值由选项级 min_filled 约束）
  const validationError = useMemo(() => {
    if (!getInputFieldPatternError(input, value)) return null;
    return patternMsg || i18n.t('taskRuntime.inputFormatError');
  }, [input, value, patternMsg]);
  const useValidatedNumericText = input.pipeline_type === 'int' && Boolean(input.verify);

  const describedBy = [validationError && errorId, minimumId, locked && `${errorId}-lock`]
    .filter(Boolean).join(' ') || undefined;
  const fieldProps = { ariaLabel: fieldName, describedBy, hasError: !!validationError || forceError };
  const controlClassName = labelContent
    ? 'min-w-0 flex-1 basis-0'
    : 'min-w-[min(12rem,100%)] flex-1 basis-[30%]';

  return (
    <div className="space-y-1">
      <div className={clsx('group/option flex items-center gap-3 min-w-0', !labelContent && 'flex-wrap')}>
        <div className={clsx('flex items-center gap-1.5 min-w-0',
          labelContent ? 'max-w-[50%] shrink-0' : 'flex-1 basis-[14rem]')}>
          {!labelContent && input.icon && (
            <AsyncIcon
              icon={input.icon}
              basePath={basePath}
              className="w-4 h-4 object-contain flex-shrink-0"
            />
          )}
          {labelContent || <RichLabel text={inputLabel} className="text-sm text-text-tertiary truncate" />}
          <HelpTip content={inputDescription} label={i18n.t('taskRuntime.helpTipSuffix', { label: stripInlineRichText(inputLabel) })} />
        </div>
        {isHotkey ? (
          <HotkeyInput
            {...fieldProps}
            value={value}
            onChange={onChange}
            placeholder={inputPlaceholder}
            disabled={disabled}
            className={controlClassName}
          />
        ) : input.input_type === 'key' ? (
          <GameKeyInput {...fieldProps} value={value} onChange={onChange} placeholder={inputPlaceholder}
            disabled={disabled} className={controlClassName} />
        ) : input.input_type === 'file' || input.input_type === 'directory' ? (
          <FileInput
            {...fieldProps}
            directory={input.input_type === 'directory'}
            defaultDirectory={defaultDirectory}
            value={value}
            onChange={onChange}
            placeholder={inputPlaceholder}
            disabled={disabled}
            className={controlClassName}
          />
        ) : input.input_type === 'color' ? (
          <ColorInput
            {...fieldProps}
            value={value}
            onChange={onChange}
            placeholder={inputPlaceholder}
            disabled={disabled}
            className={controlClassName}
          />
        ) : input.input_type === 'time' ? (
          <TimeInput
            {...fieldProps}
            value={value}
            onChange={onChange}
            disabled={disabled}
            className={controlClassName}
          />
        ) : input.password ? (
          <MaskedOptionInput
            label={stripInlineRichText(inputLabel)}
            value={value}
            onChange={onChange}
            placeholder={inputPlaceholder}
            disabled={disabled}
            {...fieldProps}
            className={controlClassName}
          />
        ) : (
          <TextInput
            value={value}
            onChange={onChange}
            placeholder={inputPlaceholder}
            disabled={disabled}
            {...fieldProps}
            className={controlClassName}
            type={input.pipeline_type === 'int' && !useValidatedNumericText ? 'number' : 'text'}
            inputMode={input.pipeline_type === 'int' ? 'numeric' : undefined}
            step={input.pipeline_type === 'int' && !useValidatedNumericText ? 1 : undefined}
            integerOnly={input.pipeline_type === 'int' && !useValidatedNumericText}
          />
        )}
      </div>
      {locked && <span id={`${errorId}-lock`} className="sr-only">{inputPlaceholder}</span>}
      {validationError && (
        <div role="alert" id={errorId} className="flex items-center gap-1 text-xs text-error justify-end">
          <AlertCircle className="w-3 h-3" />
          <span>{validationError}</span>
        </div>
      )}
    </div>
  );
}

export function OptionEditor({
  instanceId = '',
  taskId = '',
  optionKey,
  value,
  depth = 0,
  disabled = false,
  globalScope = false,
  controllerIncompatible = false,
  parentIncompatibilityReason,
  inactiveHint,
  labelOverride,
}: OptionEditorProps) {
  const minimumId = useId();
  const { t, i18n } = useTranslation();
  const {
    projectInterface,
    setTaskOptionValue,
    globalOptionValues,
    lockedSecrets,
    setGlobalOptionValue,
    resolveI18nText,
    language,
    basePath,
    interfaceTranslations,
    instances,
  } = useAppStore(
    useShallow((state) => ({
      projectInterface: state.projectInterface,
      setTaskOptionValue: state.setTaskOptionValue,
      globalOptionValues: state.globalOptionValues,
      lockedSecrets: state.lockedSecrets,
      setGlobalOptionValue: state.setGlobalOptionValue,
      resolveI18nText: state.resolveI18nText,
      language: state.language,
      basePath: state.basePath,
      interfaceTranslations: state.interfaceTranslations,
      instances: state.instances,
    })),
  );

  // 支持 MXU 内置选项定义（检查 optionKey 是否以 __MXU_ 开头）
  const isMxuOption = optionKey.startsWith('__MXU_');
  // 通过 optionKey 从所有注册的特殊任务中反查选项定义
  const mxuOptionDef = isMxuOption ? findMxuOptionByKey(optionKey) : null;
  const optionDef = isMxuOption ? mxuOptionDef : projectInterface?.option?.[optionKey];

  // 获取当前任务的所有选项值（用于嵌套选项）；全局作用域下取 globalOptionValues
  const allOptionValues = useMemo(() => {
    if (globalScope) return globalOptionValues;
    const instance = instances.find((i) => i.id === instanceId);
    const task = instance?.selectedTasks.find((t) => t.id === taskId);
    return task?.optionValues || {};
  }, [globalScope, globalOptionValues, instances, instanceId, taskId]);
  const instance = useMemo(
    () => instances.find((item) => item.id === instanceId),
    [instances, instanceId],
  );
  // 子选项折叠状态：任务作用域存 store（随配置持久化）；全局作用域用本地 state 兜底
  const collapsedOptions = useMemo(() => {
    if (globalScope) return undefined;
    const instance = instances.find((i) => i.id === instanceId);
    const task = instance?.selectedTasks.find((t) => t.id === taskId);
    return task?.collapsedOptions;
  }, [globalScope, instances, instanceId, taskId]);
  const [localCollapsed, setLocalCollapsed] = useState(false);

  if (!optionDef) return null;

  // 全局作用域下顶层值取自 globalOptionValues；否则用传入的 value
  const storedValue = globalScope ? (value ?? globalOptionValues[optionKey]) : value;
  // 首次启动可能还没有全局配置，开关和嵌套选项均应按清单默认值显示。
  const effectiveValue = storedValue ?? (globalScope && optionDef.type === 'switch'
    ? createDefaultOptionValue(optionDef)
    : undefined);
  // 统一提交入口：全局作用域写 globalOptionValues，否则写任务实例
  const commitOptionValue = (next: OptionValue) => {
    if (globalScope) {
      setGlobalOptionValue(optionKey, next);
    } else {
      setTaskOptionValue(instanceId, taskId, optionKey, next);
    }
  };

  const langKey = getInterfaceLangKey(language);
  // 对于 MXU 内置选项，使用 t() 翻译
  const target = allOptionValues.NpcVisit_Target;
  const matrix = allOptionValues.NpcVisit_EditMatrix;
  const row = optionKey === 'NpcVisit_Special' && !(matrix?.type === 'switch' && matrix.value)
    ? projectInterface?.option?.['NpcVisit_Row_' + (target?.type === 'select' ? target.caseName : 'yunguo')]
    : undefined;
  const ability = row?.type === 'checkbox' ? row.cases.find(c => c.name === 'special')?.label : undefined;
  const abilityLabel = ability && optionDef.label
    ? resolveI18nText(optionDef.label, langKey) + ' · ' + resolveI18nText(ability, langKey)
    : undefined;
  const optionLabel = labelOverride ?? abilityLabel ?? (isMxuOption
    ? t(optionDef.label || optionKey)
    : resolveI18nText(optionDef.label, langKey) || optionKey);
  const optionDescription = isMxuOption
    ? optionDef.description
      ? t(optionDef.description)
      : undefined
    : resolveI18nText(optionDef.description, langKey);
  const translations = interfaceTranslations[langKey];
  const currentControllerName = instance?.controllerName || projectInterface?.controller[0]?.name;
  const currentResourceName = instance?.resourceName || projectInterface?.resource[0]?.name;
  const selfControllerIncompatible = isOptionControllerIncompatible(
    optionDef,
    currentControllerName,
  );
  const selfResourceIncompatible = isOptionResourceIncompatible(optionDef, currentResourceName);
  const isOptionIncompatible =
    controllerIncompatible || selfControllerIncompatible || selfResourceIncompatible;
  const incompatibleReasonType: IncompatibilityReason | undefined = selfControllerIncompatible
    ? 'controller'
    : selfResourceIncompatible
      ? 'resource'
      : controllerIncompatible
        ? parentIncompatibilityReason
        : undefined;
  const incompatibleReason =
    incompatibleReasonType === 'controller'
      ? t('optionEditor.incompatibleController')
      : incompatibleReasonType === 'resource'
        ? t('optionEditor.incompatibleResource')
        : undefined;
  const unavailableAbility = optionKey === 'NpcVisit_NoAbility';
  const effectiveDisabled = disabled || isOptionIncompatible || unavailableAbility;

  // 获取当前选中的 case（用于渲染嵌套选项）
  const getSelectedCase = (): CaseItem | undefined => {
    if (optionDef.type === 'switch') {
      const isChecked = !unavailableAbility && effectiveValue?.type === 'switch' ? effectiveValue.value : false;
      return findSwitchCase(optionDef.cases, isChecked);
    }
    if (optionDef.type === 'select' || !optionDef.type) {
      const caseName =
        effectiveValue?.type === 'select'
          ? effectiveValue.caseName
          : optionDef.default_case || optionDef.cases?.[0]?.name;
      return optionDef.cases?.find((c) => c.name === caseName);
    }
    return undefined;
  };

  const selectedCase = getSelectedCase();
  const nestedOptionKeys = selectedCase?.option || [];

  // 当前选项的子选项是否处于折叠状态（缺省展开）
  const isCollapsed = globalScope ? localCollapsed : !!collapsedOptions?.[optionKey];
  const handleToggleCollapsed = () => {
    if (effectiveDisabled) return;
    if (globalScope) {
      setLocalCollapsed((prev) => !prev);
    } else {
      useAppStore.getState().toggleOptionCollapsed(instanceId, taskId, optionKey);
    }
  };

  if (!globalScope && optionKey === 'NpcVisit_EditMatrix' && projectInterface?.option?.NpcVisit_Row_yunguo) {
    return <NeighborVisitEditor
      options={projectInterface.option}
      values={allOptionValues}
      put={(key, next) => setTaskOptionValue(instanceId, taskId, key, next)}
      text={key => resolveI18nText(key, langKey) || key}
      disabled={effectiveDisabled}
      basePath={basePath || ''}
      single={<OptionEditor instanceId={instanceId} taskId={taskId}
        optionKey="NpcVisit_Target" value={allOptionValues.NpcVisit_Target} disabled={effectiveDisabled}/>}
    />;
  }

  // Switch 类型
  if (optionDef.type === 'switch') {
    const isChecked = !unavailableAbility && effectiveValue?.type === 'switch' ? effectiveValue.value : false;
    const handleToggleSwitch = () => {
      if (effectiveDisabled) return;
      commitOptionValue({
        type: 'switch',
        value: !isChecked,
      });
    };
    return (
      <div className={clsx('space-y-3', depth > 0 && 'ml-4 pl-3 border-l-2 border-border')}>
        <div
          className={clsx(
            'group/option flex items-center justify-between gap-3 rounded-lg px-2 py-1.5 -mx-2 transition-colors',
            !effectiveDisabled && 'cursor-pointer hover:bg-bg-hover',
            effectiveDisabled && 'cursor-not-allowed',
            unavailableAbility && 'opacity-40',
            isOptionIncompatible && 'opacity-60',
          )}
          onClick={(e) => {
            if ((e.target as HTMLElement).closest('a,button,input')) return;
            handleToggleSwitch();
          }}
        >
          <div className="min-w-0 flex-1 max-w-[60%]">
            <OptionLabelWithIncompatible
              label={optionLabel}
              icon={optionDef.icon}
              basePath={basePath}
              incompatibleReason={incompatibleReason}
              description={optionDescription}
              translations={translations}
              inactiveHint={inactiveHint}
            />
          </div>
          {nestedOptionKeys.length > 0 && (
            <OptionCollapseArrow
              collapsed={isCollapsed}
              onToggle={handleToggleCollapsed}
              disabled={effectiveDisabled}
            />
          )}
          <div className="flex-shrink-0">
            <SwitchButton
              value={isChecked}
              onChange={handleToggleSwitch}
              disabled={effectiveDisabled}
              ariaLabel={stripInlineRichText(optionLabel)}
            />
          </div>
        </div>
        {/* 渲染嵌套选项（可折叠，复用任务标题的 grid 展开动画） */}
        {nestedOptionKeys.length > 0 && (
          <div
            className="grid transition-[grid-template-rows] duration-150 ease-out"
            style={{ gridTemplateRows: isCollapsed ? '0fr' : '1fr' }}
          >
            <div className={clsx('min-h-0', isCollapsed ? 'overflow-hidden' : 'overflow-visible')}>
              <div className="space-y-3">
                {nestedOptionKeys.map((nestedKey) => (
                  <OptionEditor
                    key={nestedKey}
                    instanceId={instanceId}
                    taskId={taskId}
                    optionKey={nestedKey}
                    value={allOptionValues[nestedKey]}
                    depth={depth + 1}
                    disabled={effectiveDisabled}
                    globalScope={globalScope}
                    controllerIncompatible={isOptionIncompatible}
                    parentIncompatibilityReason={incompatibleReasonType}
                    inactiveHint={inactiveHint}
                  />
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  // Checkbox 类型 (多选)
  if (optionDef.type === 'checkbox') {
    const selectedCases =
      effectiveValue?.type === 'checkbox' ? effectiveValue.caseNames : optionDef.default_case || [];
    const selectedCount = new Set(selectedCases).size;
    const minCount = getCheckboxMinCount(optionDef);
    const maxCount = getCheckboxMaxCount(optionDef);
    const isBelowMinimum = selectedCount < minCount;
    const isAtMaximum = maxCount !== undefined && selectedCount >= maxCount;
    const countConstraint =
      minCount > 0 && maxCount !== undefined
        ? t('optionEditor.checkboxCountRange', { min: minCount, max: maxCount })
        : minCount > 0
          ? t('optionEditor.checkboxCountMinimum', { min: minCount })
          : maxCount !== undefined
            ? t('optionEditor.checkboxCountMaximum', { max: maxCount })
            : null;

    return (
      <div
        className={clsx(
          'group/option space-y-2',
          depth > 0 && 'ml-4 pl-3 border-l-2 border-border',
          isOptionIncompatible && 'opacity-60',
        )}
      >
        <OptionLabelWithIncompatible
          label={optionLabel}
          icon={optionDef.icon}
          basePath={basePath}
          incompatibleReason={incompatibleReason}
          description={optionDescription}
          translations={translations}
          inactiveHint={inactiveHint}
        />
        <div className="grid grid-cols-[repeat(auto-fill,minmax(11.5rem,1fr))] gap-1.5">
          {optionDef.cases.map((caseItem) => {
            const caseLabel = isMxuOption
              ? t(caseItem.label || caseItem.name)
              : resolveI18nText(caseItem.label, langKey) || caseItem.name;
            const isChecked = selectedCases.includes(caseItem.name);
            const isCaseDisabled = effectiveDisabled || (!isChecked && isAtMaximum);
            return (
              <button
                key={caseItem.name}
                type="button"
                onClick={() => {
                  if (isCaseDisabled) return;
                  const newCases = isChecked
                    ? selectedCases.filter((n) => n !== caseItem.name)
                    : [...selectedCases, caseItem.name];
                  commitOptionValue({
                    type: 'checkbox',
                    caseNames: newCases,
                  });
                }}
                disabled={isCaseDisabled}
                className={clsx(
                  'min-w-0 rounded-lg border px-2.5 py-2 text-left text-xs transition-colors',
                  isChecked
                    ? 'mp-btn-selected'
                    : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover',
                  isCaseDisabled && 'opacity-60 cursor-not-allowed',
                )}
                data-mp-tooltip={
                  !isChecked && isAtMaximum
                    ? `${caseLabel} — ${t('optionEditor.checkboxMaximumReached', { max: maxCount })}`
                    : caseLabel
                }
                aria-describedby={countConstraint ? minimumId : undefined}
                aria-invalid={isBelowMinimum || undefined}
                aria-pressed={isChecked}
              >
                <span className="flex items-center gap-1.5 min-w-0">
                  {caseItem.icon && (
                    <AsyncIcon
                      icon={caseItem.icon}
                      basePath={basePath}
                      className="w-4 h-4 object-contain flex-shrink-0"
                    />
                  )}
                  <RichLabel text={caseLabel} className="min-w-0 flex-1 truncate" />
                  {isChecked && <Check className="h-3.5 w-3.5 shrink-0 text-accent" aria-hidden="true" />}
                </span>
              </button>
            );
          })}
        </div>
        {countConstraint && (
          <div
            id={minimumId}
            role={isBelowMinimum ? 'alert' : 'status'}
            className={clsx(
              'flex items-center gap-1 text-xs',
              isBelowMinimum ? 'text-error' : 'text-text-muted',
            )}
          >
            {isBelowMinimum && <AlertCircle className="w-3 h-3 flex-shrink-0" />}
            <span>
              {isBelowMinimum
                ? t('optionEditor.checkboxMinimumRequired', {
                    min: minCount,
                    count: selectedCount,
                  })
                : t('optionEditor.checkboxSelectedCount', {
                    count: selectedCount,
                    constraint: countConstraint,
                  })}
            </span>
          </div>
        )}
      </div>
    );
  }

  // Input / Hotkey 类型
  if (optionDef.type === 'input' || optionDef.type === 'hotkey') {
    const fields = optionDef.type === 'input' ? optionDef.inputs : optionDef.hotkeys;
    const inputValues =
      effectiveValue?.type === 'input' || effectiveValue?.type === 'hotkey'
        ? effectiveValue.values
        : {};
    // 只有一个字段时，选项名就是字段名，不再重复显示字段标签
    const inline = optionDef.type === 'input' && fields.length === 1;
    const labelContent = (
      <OptionLabelWithIncompatible
        label={optionLabel}
        icon={optionDef.icon}
        basePath={basePath}
        incompatibleReason={incompatibleReason}
        description={optionDescription}
        translations={translations}
        inactiveHint={inactiveHint}
      />
    );

    const minFilled = optionDef.type === 'input' ? getInputMinFilled(optionDef) : 0;
    const filledCount =
      optionDef.type === 'input' ? countFilledInputs(optionDef, inputValues) : 0;
    const isBelowMinFilled = minFilled > 0 && filledCount < minFilled;
    const minFilledErrorText =
      isBelowMinFilled && optionDef.type === 'input'
        ? (isMxuOption
            ? optionDef.min_filled_msg
              ? t(optionDef.min_filled_msg)
              : t('optionEditor.inputMinimumFilled', { min: minFilled })
            : resolveI18nText(optionDef.min_filled_msg, langKey) ||
              t('optionEditor.inputMinimumFilled', { min: minFilled }))
        : null;

    return (
      <div
        className={clsx(
          'space-y-3',
          depth > 0 && 'ml-4 pl-3 border-l-2 border-border',
          isOptionIncompatible && 'opacity-60',
        )}
      >
        {!inline && <div className="max-w-[60%]">{labelContent}</div>}
        {fields.map((input) => {
          const rawVal = inputValues[input.name] ?? input.default ?? '';
          const rawInputValue = typeof rawVal === 'string' ? rawVal : normalizeInputFieldValue(rawVal);
          const isSensitiveSpecialField =
            (optionKey === '__MXU_WEBHOOK_OPTION__' && input.name === 'url') ||
            (optionKey === '__MXU_LAUNCH_OPTION__' && input.name === 'args');
          const isFieldLocked =
            isDesktopSealedSecretValue(rawInputValue) ||
            (isSensitiveSpecialField &&
              isSpecialTaskLocked(lockedSecrets, instanceId, taskId, optionKey)) ||
            (input.password === true &&
              (globalScope
                ? isGlobalPasswordOptionLocked(lockedSecrets, optionKey, input.name)
                : isPasswordOptionLocked(lockedSecrets, instanceId, taskId, optionKey, input.name)));
          const isDegradedSensitiveField =
            (isSensitiveSpecialField || input.password === true) && hasLockedSecrets(lockedSecrets);
          const fieldDisabled = effectiveDisabled || isFieldLocked || isDegradedSensitiveField;
          const inputValue = isSealedSecretValue(rawInputValue) ? '' : rawInputValue;
          const displayInput =
            isFieldLocked || isDegradedSensitiveField
              ? {
                  ...input,
                  default: undefined,
                  placeholder: isMxuOption ? 'config.lockedSecretPlaceholder' : t('config.lockedSecretPlaceholder'),
                }
              : input;
          const isHotkey = optionDef.type === 'hotkey';
          const special = inline ? FIELD_CONTROLS.find(({ fits }) => fits({ key: optionKey, field: input, global: globalScope })) : undefined;
          if (special) {
            return (
              <Suspense key={input.name} fallback={<div className="min-w-0">{labelContent}</div>}>
                <special.Control
                  field={input}
                  label={labelContent}
                  ariaLabel={stripInlineRichText(optionLabel)}
                  value={inputValue}
                  error={resolveI18nText(input.pattern_msg, langKey)}
                  disabled={fieldDisabled}
                  params={() => nodeParams(
                    globalScope ? undefined : instance?.selectedTasks.find((item) => item.id === taskId),
                    projectInterface,
                    Object.keys(optionDef.pipeline_override ?? {})[0],
                    currentControllerName,
                    currentResourceName,
                  )}
                  onChange={(next) => {
                    if (!fieldDisabled) {
                      commitOptionValue({ type: 'input', values: { ...inputValues, [input.name]: next } });
                    }
                  }}
                />
              </Suspense>
            );
          }

          return (
            <InputField
              key={input.password ? [instanceId, taskId, optionKey, input.name].join(':') : input.name}
              input={displayInput}
              defaultDirectory={screenshotDirectories.get(optionKey)}
              labelContent={inline ? labelContent : undefined}
              value={inputValue}
              isHotkey={isHotkey}
              forceError={isBelowMinFilled}
              minimumId={isBelowMinFilled ? minimumId : undefined}
              fieldName={stripInlineRichText(inline || !input.label ? optionLabel : isMxuOption ? t(input.label) : resolveI18nText(input.label, langKey) || optionLabel)}
              locked={isFieldLocked || isDegradedSensitiveField}
              onChange={(newVal) => {
                if (fieldDisabled) return;
                commitOptionValue({
                  type: isHotkey ? 'hotkey' : 'input',
                  values: { ...inputValues, [input.name]: newVal },
                });
              }}
              langKey={langKey}
              resolveI18nText={resolveI18nText}
              basePath={basePath}
              disabled={fieldDisabled}
              isMxuOption={isMxuOption}
              t={t}
            />
          );
        })}
        {minFilledErrorText && (
          <div role="alert" id={minimumId} className="flex items-center gap-1 text-xs text-error">
            <AlertCircle className="w-3 h-3 flex-shrink-0" />
            <span>{minFilledErrorText}</span>
          </div>
        )}
      </div>
    );
  }

  // Select 类型 (默认)
  const selectedCaseName =
    effectiveValue?.type === 'select'
      ? effectiveValue.caseName
      : optionDef.default_case || optionDef.cases[0]?.name;

  const giftMenu = optionKey.startsWith('NpcVisit_Strategy_');
  const beside = CHOICE_CONTROLS.find(({ fits }) => fits({ key: optionKey, selected: selectedCaseName }));
  const SelectComponent = giftMenu ? NeighborGiftSelect : OptionSelectDropdown;
  const annotateRoute = i18n.language !== 'zh-CN' && optionKey === 'TreeChopping_Route';
  // 选中项自带的说明（cases[].description）显示在下拉框下面；标了 caution 的是风险提醒，用红字
  const selectedCaseNote = selectedCase?.description
    ? isMxuOption
      ? t(selectedCase.description)
      : resolveI18nText(selectedCase.description, langKey)
    : '';

  return (
    <div
      className={clsx(
        'space-y-3',
        depth > 0 && 'ml-4 pl-3 border-l-2 border-border',
        isOptionIncompatible && 'opacity-60',
      )}
    >
      <div className="group/option flex items-center gap-3">
        <div className="min-w-0 flex-1 max-w-[60%]">
          <OptionLabelWithIncompatible
            label={optionLabel}
            icon={optionDef.icon}
            basePath={basePath}
            incompatibleReason={incompatibleReason}
            description={optionDescription}
            translations={translations}
            inactiveHint={inactiveHint}
          />
        </div>
        {nestedOptionKeys.length > 0 && (
          <OptionCollapseArrow
            collapsed={isCollapsed}
            onToggle={handleToggleCollapsed}
            disabled={effectiveDisabled}
          />
        )}
        {beside && (
          <beside.Control key={`${optionKey}-${selectedCaseName}`} optionKey={optionKey} selected={selectedCaseName} disabled={effectiveDisabled} />
        )}
        <SelectComponent
          // 折叠箭头或旁边的按钮存在时，由它们将整组控件贴右。
          className={clsx('w-[40%] max-w-xs flex-shrink-0', !beside && nestedOptionKeys.length === 0 && 'ml-auto')}
          ariaLabel={stripInlineRichText(optionLabel)}
          value={selectedCaseName}
          disabled={effectiveDisabled}
          basePath={basePath}
          options={optionDef.cases.map((caseItem) => {
            const label = isMxuOption
              ? t(caseItem.label || caseItem.name)
              : resolveI18nText(caseItem.label, langKey) || caseItem.name;
            return {
              value: caseItem.name,
              label: annotateRoute && caseItem.name === 'orchard_select'
                ? `${label} · ${t('common.gameLanguageRequired')}`
                : label,
              icon: caseItem.icon,
            };
          })}
          onChange={(next) => {
            if (effectiveDisabled) return;
            commitOptionValue({
              type: 'select',
              caseName: next,
            });
          }}
        />
      </div>
      {optionKey === 'TreeChopping_Route' && selectedCaseName === 'orchard_select' && (
        <GameLanguageNotice evidence="required" />
      )}
      {selectedCaseNote && (
        <p role="note" data-option-case-note={selectedCaseName} data-caution={selectedCase?.caution ? 'yes' : undefined}
          className={selectedCase?.caution
            ? 'flex items-start gap-1.5 text-caption font-medium text-red-700 dark:text-error'
            : 'text-caption text-text-muted'}>
          {selectedCase?.caution && <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
          <RichLabel text={selectedCaseNote} />
        </p>
      )}
      {/* 渲染嵌套选项（可折叠，复用任务标题的 grid 展开动画） */}
      {nestedOptionKeys.length > 0 && (
        <div
          className="grid transition-[grid-template-rows] duration-150 ease-out"
          style={{ gridTemplateRows: isCollapsed ? '0fr' : '1fr' }}
        >
          <div className={clsx('min-h-0', isCollapsed ? 'overflow-hidden' : 'overflow-visible')}>
            <div className="space-y-3">
              {nestedOptionKeys.map((nestedKey) => (
                <OptionEditor
                  key={nestedKey}
                  instanceId={instanceId}
                  taskId={taskId}
                  optionKey={nestedKey}
                  value={allOptionValues[nestedKey]}
                  depth={depth + 1}
                  disabled={effectiveDisabled}
                  globalScope={globalScope}
                  controllerIncompatible={isOptionIncompatible}
                  parentIncompatibilityReason={incompatibleReasonType}
                  inactiveHint={inactiveHint}
                />
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

interface OptionSelectDropdownProps {
  value: string;
  options: { value: string; label: string; icon?: string }[];
  disabled?: boolean;
  className?: string;
  ariaLabel?: string;
  basePath: string;
  onChange: (value: string) => void;
}

function OptionSelectDropdown({
  value,
  options,
  disabled = false,
  className,
  ariaLabel,
  basePath,
  onChange,
}: OptionSelectDropdownProps) {
  const selectOptions = useMemo(
    () =>
      options.map((opt) => ({
        value: opt.value,
        label: stripInlineRichText(opt.label),
        renderLabel: <RichLabel text={opt.label} />,
        leading: opt.icon ? (
          <AsyncIcon
            icon={opt.icon}
            basePath={basePath}
            className="w-4 h-4 object-contain flex-shrink-0"
          />
        ) : undefined,
      })),
    [options, basePath],
  );

  const Dropdown = options.length > 4 ? SearchableSelect : SelectDropdown;
  return (
    <Dropdown
      value={value}
      options={selectOptions}
      disabled={disabled}
      className={className}
      ariaLabel={ariaLabel}
      minMenuWidth={220}
      onChange={onChange}
    />
  );
}

/** Switch 网格组件的单个项 */
interface SwitchGridItemData {
  optionKey: string;
  /** UI 展示名称，可能含行内 Markdown（图标等）；原生 title 等纯文本场景需先 stripInlineRichText */
  label: string;
  description?: string;
  isChecked: boolean;
  controllerIncompatible?: boolean;
}

interface SwitchGridProps {
  instanceId: string;
  taskId: string;
  items: SwitchGridItemData[];
  disabled?: boolean;
}

/** Switch 网格组件：用于显示多个无子选项的 switch */
export function SwitchGrid({ instanceId, taskId, items, disabled = false }: SwitchGridProps) {
  const { setTaskOptionValue, basePath, interfaceTranslations, language } = useAppStore(
    useShallow((state) => ({
      setTaskOptionValue: state.setTaskOptionValue,
      basePath: state.basePath,
      interfaceTranslations: state.interfaceTranslations,
      language: state.language,
    })),
  );
  const { t } = useTranslation();

  const handleToggle = (optionKey: string, currentValue: boolean, itemDisabled: boolean) => {
    if (disabled || itemDisabled) return;
    setTaskOptionValue(instanceId, taskId, optionKey, {
      type: 'switch',
      value: !currentValue,
    });
  };

  return (
    <div className="grid grid-cols-[repeat(auto-fill,minmax(11.5rem,1fr))] gap-1.5">
      {items.map((item) => {
        const itemDisabled = disabled || !!item.controllerIncompatible;
        return (
          <div key={item.optionKey} className={clsx('group/option flex items-center gap-1 px-2.5 py-2 text-xs rounded-lg border transition-colors min-w-0',
            item.isChecked ? 'mp-btn-selected' : 'bg-bg-secondary text-text-secondary border-border',
            !itemDisabled && 'mp-hover-overlay',
            itemDisabled && 'opacity-60')}>
            <Tooltip content={item.controllerIncompatible ? t('optionEditor.incompatibleController') : undefined}>
            <button
              type="button"
              onClick={() => handleToggle(item.optionKey, item.isChecked, itemDisabled)}
              disabled={itemDisabled}
              className={clsx('min-w-0 flex-1 truncate text-left rounded-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/50',
                itemDisabled && 'cursor-not-allowed')}
              data-mp-tooltip="" aria-label={stripInlineRichText(item.label)}
              role="switch"
              aria-checked={item.isChecked}
            >
              <RichLabel text={item.label} />
            </button>
            </Tooltip>
            <OptionDescription description={item.description} basePath={basePath}
              translations={interfaceTranslations[getInterfaceLangKey(language)]}
              label={i18n.t('taskRuntime.helpTipSuffix', { label: stripInlineRichText(item.label) })} />
            {item.isChecked && <Check className="h-3.5 w-3.5 shrink-0 text-accent" aria-hidden="true" />}
          </div>
        );
      })}
    </div>
  );
}
