import { DirectoryButton } from './DirectoryButton';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Archive,
  ChevronDown,
  FileInput,
  FileOutput,
  History,
  Loader2,
  type LucideIcon,
} from 'lucide-react';
import { ConfirmDialog } from '@/components/ui/ConfirmDialog';
import { SelectDropdown } from '@/components/ui/SelectDropdown';
import { apiGet, apiPost } from '@/utils/hostClient';
import { backupLabel, importConfiguration } from '@/stores/configFile';
import { flushSaveConfigAsync } from '@/stores/appStore';

const catalog = () => apiGet<string[]>('/config/backups');
const backup = () => apiPost<string>('/config/backups');
const snapshot = (backup: string | null) =>
  apiPost<unknown>('/config/export', { backup });

type Source = { kind: 'restore'; name: string } | { kind: 'import'; file: File };

function TransferButton({
  label,
  icon: Icon,
  onClick,
}: {
  label: string;
  icon: LucideIcon;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      className="mp-btn mp-btn-sm mp-btn-ghost"
      aria-label={label}
      data-mp-tooltip=""
      onClick={onClick}
    >
      <Icon className="size-4" aria-hidden="true" />
      <span className="hidden @[36rem]:inline">{label}</span>
    </button>
  );
}

export function ConfigTransfer() {
  const { t } = useTranslation();
  const input = useRef<HTMLInputElement>(null);
  const [copies, setCopies] = useState<string[]>([]);
  const [source, setSource] = useState<Source | null>(null);
  const [status, setStatus] = useState<'idle' | 'busy' | 'done' | { error: string }>('idle');
  const busy = status === 'busy';
  /** The first look at the backups. What is done here waits for it, for it ends with a newer one */
  const opened = useRef<Promise<void>>(undefined);

  useEffect(() => {
    let active = true;
    opened.current = catalog().then(
      (names) => {
        if (active) setCopies(names);
      },
      (error) => {
        if (active) setStatus({ error: String(error) });
      },
    );
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (status !== 'done') return;
    const timer = setTimeout(() => setStatus('idle'), 2500);
    return () => clearTimeout(timer);
  }, [status]);

  async function perform(action: () => Promise<unknown>) {
    setStatus('busy');
    try {
      await opened.current;
      await flushSaveConfigAsync();
      await action();
      setCopies(await catalog());
      setStatus('done');
    } catch (error) {
      setStatus({ error: error instanceof Error ? error.message : String(error) });
    }
  }

  function restore() {
    if (!source) return;
    setSource(null);
    void perform(async () => {
      const config =
        source.kind === 'restore'
          ? await snapshot(source.name)
          : JSON.parse(await source.file.text());
      await backup();
      await importConfiguration(config);
    });
  }

  async function download() {
    const data = JSON.stringify(await snapshot(null), null, 2);
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([data], { type: 'application/json' }));
    link.download = 'Obsyc.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  // The catalog is newest first. Distinguish backups made in the same second.
  const labels = copies.map(backupLabel);
  const options = copies.map((name, index) => ({
    value: name,
    label: labels[index],
    description:
      labels[index] === labels[index - 1] || labels[index] === labels[index + 1] ? name : undefined,
  }));
  const confirmText = source?.kind === 'import' ? t('transfer.import') : t('transfer.restore');

  return (
    <>
      <fieldset disabled={busy} aria-busy={busy} className="mp-card @container min-w-0">
        <legend className="sr-only">{t('transfer.title')}</legend>
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2">
          <div className="mp-set-row-label">
            {t('transfer.title')}
            {busy && <Loader2 className="size-4 animate-spin text-text-muted" aria-hidden="true" />}
            <output className="text-xs font-normal text-success">
              {status === 'done' && t('transfer.done')}
            </output>
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-1">
            <DirectoryButton kind="config" />
            <TransferButton
              label={t('transfer.backup')}
              icon={Archive}
              onClick={() => void perform(backup)}
            />
            {copies.length > 0 && (
              <SelectDropdown
                value=""
                options={options}
                disabled={busy}
                ariaLabel={t('transfer.restore')}
                minMenuWidth={228}
                triggerClassName="px-2 text-reading font-medium tabular-nums"
                compactTrigger={{
                  content: (
                    <>
                      <History className="size-4" aria-hidden="true" />
                      <span className="hidden @[36rem]:inline">{t('transfer.restore')}</span>
                      <ChevronDown className="size-3.5" aria-hidden="true" />
                    </>
                  ),
                  tooltip: t('transfer.restore'),
                }}
                onChange={(name) => setSource({ kind: 'restore', name })}
              />
            )}
            <input
              ref={input}
              hidden
              type="file"
              accept=".json,application/json"
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = '';
                if (file) setSource({ kind: 'import', file });
              }}
            />
            <TransferButton
              label={t('transfer.import')}
              icon={FileInput}
              onClick={() => input.current?.click()}
            />
            <TransferButton
              label={t('transfer.export')}
              icon={FileOutput}
              onClick={() => void perform(download)}
            />
          </div>
        </div>
        {typeof status === 'object' && (
          <p role="alert" className="break-words px-4 pb-3 text-sm text-error">
            {status.error}
          </p>
        )}
      </fieldset>
      <ConfirmDialog
        open={source !== null}
        title={confirmText}
        message={t('transfer.confirm')}
        confirmText={confirmText}
        cancelText={t('common.cancel')}
        confirmOnEnter={false}
        destructive
        onCancel={() => setSource(null)}
        onConfirm={restore}
      >
        <p className="break-all text-sm text-text-primary">
          {source?.kind === 'import' ? source.file.name : source?.name}
        </p>
      </ConfirmDialog>
    </>
  );
}
