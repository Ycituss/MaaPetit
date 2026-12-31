import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState,
  type KeyboardEvent, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import { Check, ChevronDown } from 'lucide-react';
import clsx from 'clsx';
import { matchesPinyinQuery } from '@/utils/pinyinSearch';
import { SearchInput } from './SearchInput';
import { useDropdownPosition, type SelectDropdownOption } from './SelectDropdown';

interface SearchableSelectProps {
  options: (Pick<SelectDropdownOption, 'value' | 'label' | 'leading' | 'renderLabel'> & {
    menuLabel?: ReactNode;
    startsGroup?: boolean;
  })[];
  value: string;
  onChange: (value: string) => void;
  disabled?: boolean;
  className?: string;
  ariaLabel?: string;
  minMenuWidth?: number;
  maxMenuHeight?: number;
  compactLabel?: string;
}

/** 带搜索功能的 ComboBox 组件（用于选项数量较多时） */
export function SearchableSelect({
  value,
  options,
  disabled = false,
  className,
  ariaLabel,
  minMenuWidth = 220,
  maxMenuHeight = 260,
  compactLabel,
  onChange,
}: SearchableSelectProps) {
  const { t } = useTranslation();
  const triggerId = useId();
  const listboxId = useId();
  const [open, setOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const activeOptionRef = useRef<HTMLButtonElement | null>(null);

  const selectedOption = options.find((opt) => opt.value === value);

  // 按纯文本与拼音匹配，渲染内容不参与筛选。
  const filteredOptions = useMemo(() => {
    if (!searchQuery.trim()) return options;
    return options.filter((opt) =>
      matchesPinyinQuery(searchQuery, opt.label, opt.value),
    );
  }, [options, searchQuery]);

  const [requestedIndex, setRequestedIndex] = useState(0);
  const activeIndex = open ? Math.min(requestedIndex, filteredOptions.length - 1) : -1;
  const activeOption = filteredOptions[activeIndex];

  const closeDropdown = useCallback(() => {
    setOpen(false);
  }, []);

  const closeAndFocusTrigger = useCallback(() => {
    setOpen(false);
    triggerRef.current?.focus({ preventScroll: true });
  }, []);

  const { position: dropdownPos, hasWallpaper, portalZClass, portalDialog } = useDropdownPosition({
    open,
    triggerRef,
    menuRef,
    onClose: closeDropdown,
    minWidth: minMenuWidth,
    maxMenuHeight,
    preferredHeight: maxMenuHeight > 260 ? Math.min(maxMenuHeight, 60 + options.length * 34) : 200,
  });

  const openDropdown = () => {
    // Keep the filtered list stable throughout the previous exit animation.
    setSearchQuery('');
    const idx = options.findIndex((opt) => opt.value === value);
    setRequestedIndex(Math.max(0, idx));
    setOpen(true);
  };

  // 当控件禁用或选项清空时立即关闭菜单
  useEffect(() => {
    if (open && (disabled || options.length === 0)) {
      closeDropdown();
    }
  }, [open, disabled, options.length, closeDropdown]);

  // 搜索初始化在打开动作中进行，避免父组件重渲染时清空输入。
  useEffect(() => {
    if (open && !disabled) {
      const timeout = setTimeout(() => {
        inputRef.current?.focus({ preventScroll: true });
      }, 0);
      return () => clearTimeout(timeout);
    }
  }, [open, disabled]);

  // 用户编辑搜索词时从首项开始，重新打开时则由 openDropdown 定位到已选项。
  const handleSearchChange = (query: string) => {
    setSearchQuery(query);
    setRequestedIndex(0);
  };

  const handleTriggerKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return;
    if (event.key === ' ' || event.key === 'Enter') {
      event.preventDefault();
      if (open) closeDropdown();
      else openDropdown();
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      if (!open) openDropdown();
    } else if (event.key === 'Escape') {
      if (open) {
        event.preventDefault();
        event.stopPropagation();
        closeAndFocusTrigger();
      }
    }
  };

  const handleInputKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    // 尊重中文/日文等 IME 组字状态，避免候选上屏时误触发提交或关闭
    if (event.nativeEvent.isComposing || event.keyCode === 229) {
      return;
    }
    if (event.key === 'Tab') {
      closeAndFocusTrigger();
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      closeAndFocusTrigger();
      return;
    }
    if (filteredOptions.length === 0) return;

    if (event.key === 'ArrowDown') {
      event.preventDefault();
      setRequestedIndex(Math.min(filteredOptions.length - 1, activeIndex + 1));
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      setRequestedIndex(Math.max(0, activeIndex - 1));
    } else if (event.key === 'Home') {
      event.preventDefault();
      setRequestedIndex(0);
    } else if (event.key === 'End') {
      event.preventDefault();
      setRequestedIndex(filteredOptions.length - 1);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      if (activeOption) {
        onChange(activeOption.value);
        closeAndFocusTrigger();
      }
    }
  };

  // 菜单定位后才挂载；搜索也可能在同一索引换成另一项。
  useLayoutEffect(() => {
    activeOptionRef.current?.scrollIntoView({ block: 'nearest' });
  }, [dropdownPos, activeIndex, activeOption?.value, searchQuery]);

  const isDisabled = disabled || options.length === 0;
  const activeOptionId = activeOption ? `${listboxId}-option-${activeIndex}` : undefined;
  const selectedPlainLabel = compactLabel ?? selectedOption?.label ?? '';
  const triggerAriaLabel = ariaLabel
    ? selectedPlainLabel
      ? `${ariaLabel}: ${selectedPlainLabel}`
      : ariaLabel
    : undefined;

  const menuNode =
    !isDisabled && dropdownPos ? (
      <div
        ref={menuRef}
        inert={!open}
        aria-hidden={!open}
        data-mp-select-menu="true"
        className={clsx(
          'mxu-overlay-surface fixed overflow-hidden rounded-panel border border-border-strong bg-bg-elevated shadow-[var(--mp-shadow-popover)] flex flex-col',
          portalZClass,
        )}
        style={{
          top: dropdownPos.top,
          bottom: dropdownPos.bottom,
          left: dropdownPos.left,
          width: dropdownPos.width,
          maxHeight: dropdownPos.maxHeight,
          transformOrigin: dropdownPos.bottom != null ? 'bottom' : 'top',
        }}
      >
        {/* 搜索输入框 */}
        <div className="p-1.5 border-b border-border flex-shrink-0">
          <SearchInput
            ref={inputRef}
            type="text"
            value={searchQuery}
            onChange={handleSearchChange}
            onKeyDown={handleInputKeyDown}
            placeholder={t('optionEditor.searchPlaceholder')}
            aria-label={ariaLabel ? `${ariaLabel} - ${t('optionEditor.searchPlaceholder')}` : t('optionEditor.searchPlaceholder')}
            aria-controls={listboxId}
            aria-activedescendant={activeOptionId}
          />
        </div>

        {/* 选项列表 */}
        <div
          id={listboxId}
          className="overflow-y-auto outline-none flex-1 min-h-0 p-1 space-y-0.5"
          role="listbox"
          aria-label={ariaLabel}
          aria-labelledby={ariaLabel ? undefined : triggerId}
        >
          {filteredOptions.length === 0 ? (
            <div className="px-3 py-2 text-reading text-text-muted text-center">
              {t('optionEditor.noMatchingOptions')}
            </div>
          ) : (
            filteredOptions.map((opt, index) => {
              const isSelected = opt.value === value;
              const isActive = index === activeIndex;
              const optionId = `${listboxId}-option-${index}`;
              return (
                <button
                  key={`${opt.value}-${index}`}
                  ref={isActive ? activeOptionRef : undefined}
                  id={optionId}
                  type="button"
                  data-index={index}
                  style={{ animationDelay: Math.min(5, dropdownPos.bottom != null ? filteredOptions.length - index - 1 : index) * 22 + 'ms' }}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => {
                    onChange(opt.value);
                    closeAndFocusTrigger();
                  }}
                  onMouseMove={() => {
                    // 与普通下拉框一致，打开或滚动时静止的鼠标不应改变键盘高亮。
                    if (!isActive) setRequestedIndex(index);
                  }}
                  className={clsx(
                    'w-full px-2.5 py-1.5 rounded-md text-left text-reading flex items-center justify-between gap-2 transition-colors',
                    opt.startsGroup && index > 0 && !searchQuery.trim() && 'relative mt-2 before:absolute before:inset-x-2 before:-top-1 before:h-px before:bg-border',
                    isSelected
                      ? 'mp-btn-selected'
                      : isActive
                        ? 'bg-bg-hover text-text-primary'
                        : 'text-text-primary',
                  )}
                  role="option"
                  aria-selected={isSelected}
                  aria-label={opt.menuLabel ? opt.label : undefined}
                  data-mp-tooltip={opt.label}
                >
                  <span className="flex items-center gap-2 min-w-0 flex-1">
                    {opt.leading}
                    {opt.menuLabel ?? (
                      <span className="min-w-0 flex-1 truncate">{opt.renderLabel ?? opt.label}</span>
                    )}
                  </span>
                  {(isSelected || opt.menuLabel) && (
                    <Check className={clsx('w-3.5 h-3.5 text-accent shrink-0', !isSelected && 'invisible')} />
                  )}
                </button>
              );
            })
          )}
        </div>
      </div>
    ) : null;

  return (
    <div className={clsx('relative', className)}>
      <button
        type="button"
        id={triggerId}
        ref={triggerRef}
        disabled={isDisabled}
        className={clsx(
          compactLabel != null
            ? 'flex h-full w-full min-w-0 items-center rounded-lg px-0.5 py-2'
            : 'mp-select-trigger w-full min-w-0 flex items-center justify-between gap-2 text-left transition-colors',
          isDisabled ? 'cursor-not-allowed opacity-55' : 'cursor-pointer',
        )}
        onClick={() => {
          if (isDisabled) return;
          if (open) closeDropdown();
          else openDropdown();
        }}
        onKeyDown={handleTriggerKeyDown}
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listboxId}
        aria-label={triggerAriaLabel}
        data-mp-tooltip={selectedPlainLabel || undefined}
      >
        {compactLabel != null ? (
          <span className="min-w-0 flex-1 line-clamp-2 break-all text-balance text-center">{compactLabel}</span>
        ) : (
          <span className="flex items-center gap-2 min-w-0 flex-1">
            {selectedOption?.leading}
            <span className="min-w-0 flex-1 truncate">
              {selectedOption?.renderLabel ?? selectedOption?.label ?? value}
            </span>
          </span>
        )}
        <ChevronDown
          className={clsx(
            'flex-shrink-0 transition-transform duration-150',
            compactLabel == null ? 'size-3.5 text-text-secondary' : 'size-3 mr-0.5',
            open && 'rotate-180',
          )}
        />
      </button>

      {menuNode &&
        createPortal(
          hasWallpaper ? <div className="has-background-image">{menuNode}</div> : menuNode,
          portalDialog ?? document.body,
        )}
    </div>
  );
}
