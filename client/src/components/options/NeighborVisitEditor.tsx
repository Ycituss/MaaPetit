import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { X } from 'lucide-react';
import { SearchableSelect } from '@/components/ui/SearchableSelect';
import type { OptionDefinition, OptionValue } from '@/types/interface';

type Props = {
  options: Record<string, OptionDefinition>;
  values: Record<string, OptionValue>;
  put: (key: string, value: OptionValue) => void;
  text: (key: string) => string;
  disabled: boolean;
  basePath: string;
  single: ReactNode;
};
type Person = { level?: string; avatar?: string };

function actionStyle(active: boolean, disabled: boolean) {
  const base = 'min-w-0 rounded-lg text-xs transition-colors duration-150 focus-within:ring-2 focus-within:ring-accent/50 ';
  if (disabled) return base + 'bg-bg-tertiary text-text-muted opacity-40 cursor-not-allowed';
  return base + (active
    ? 'bg-cta-bg text-cta-text font-semibold shadow-sm hover:brightness-105'
    : 'bg-bg-tertiary text-text-muted hover:text-text-primary hover:bg-bg-hover');
}

function Toggle({ title, active, disabled, change }: {
  title: string; active: boolean; disabled: boolean; change: (on: boolean) => void;
}) {
  return <button type="button" role="switch" aria-checked={active} disabled={disabled}
    onClick={() => change(!active)} className={actionStyle(active, disabled) + ' px-0.5 py-2'}>
    {title}
  </button>;
}

type GiftSelectProps = {
  options: { value: string; label: string }[];
  value: string;
  className?: string;
  ariaLabel?: string;
  compactLabel?: string;
  onChange: (value: string) => void;
  disabled?: boolean;
};

// Use one menu for the table, individual visits and bulk gifts. Keep the original
// labels for searching and accessibility, including the price if one is known.
export function NeighborGiftSelect({ options, ...props }: GiftSelectProps) {
  return (
    <SearchableSelect
      {...props}
      minMenuWidth={248}
      maxMenuHeight={460}
      options={options.map(({ value, label }) => {
        const item = value.startsWith('building_') || value.startsWith('love_');
        const price = item ? / · (\d+)$/.exec(label) : null;
        return {
          value,
          label,
          startsGroup: value === 'love' || value === 'custom',
          menuLabel: (
            <>
              <span className={'min-w-0 flex-1 truncate ' + (item ? 'pl-3' : 'font-semibold')}>
                {price ? label.slice(0, price.index) : label}
              </span>
              {price && <span className="text-xs tabular-nums text-text-secondary">{price[1]}</span>}
            </>
          ),
        };
      })}
    />
  );
}

function Gift({ id, name, options, values, put, text, disabled }: Props & { id: string; name: string }) {
  const { t } = useTranslation();
  const send = 'NpcVisit_Send_' + id;
  const pick = 'NpcVisit_Pick_' + id;
  const manual = 'NpcVisit_Name_' + id;
  const enabled = values[send], selected = values[pick], input = values[manual];
  const active = enabled?.type === 'switch' && enabled.value;
  const value = selected?.type === 'select' ? selected.caseName : 'budget';
  const custom = input?.type === 'input' ? input.values.gift_name || '' : '';
  const menu = options[pick];
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState('');
  if (!menu || (menu.type && menu.type !== 'select')) return null;

  const gift = text('$option.NpcVisit_Mode.gift');
  const choices = menu.cases.map(c => ({ value: c.name, label: text(c.label || c.name) }));
  const label = !active ? gift : value === 'custom' && custom ? custom
    : choices.find(c => c.value === value)?.label.replace(/ · \d+$/, '') || gift;
  const clearLabel = name + ' · ' + text('$option.common.off') + ' ' + gift;

  // Browsing and cancelling must never enable a default gift.
  function apply(next: string) {
    if (disabled) return;
    put(pick, { type: 'select', caseName: next });
    if (!active) put(send, { type: 'switch', value: true });
  }

  return (
    <div className={actionStyle(active, disabled) + ' flex items-stretch'}>
      <NeighborGiftSelect
        className="min-w-0 flex-1"
        ariaLabel={name + ' · ' + text('$option.NpcVisit_Strategy.label')}
        compactLabel={label}
        value={active ? value : ''}
        options={choices}
        disabled={disabled}
        onChange={next => {
          if (next !== 'custom') return apply(next);
          setDraft(custom);
          dialog.current?.showModal();
        }}
      />
      {active && (
        <button
          type="button"
          className="relative grid w-6 shrink-0 place-items-center rounded-r-lg hover:bg-black/10"
          aria-label={clearLabel}
          data-mp-tooltip={clearLabel}
          disabled={disabled}
          onClick={() => put(send, { type: 'switch', value: false })}
        >
          <span aria-hidden className="absolute left-0 h-4 border-l border-current opacity-25" />
          <X size={14} aria-hidden />
        </button>
      )}
      <dialog ref={dialog} className="m-auto rounded-xl border border-border bg-bg-elevated p-5 text-text-primary shadow-xl backdrop:bg-black/40">
        <form className="space-y-4 text-reading font-normal" onSubmit={e => {
          e.preventDefault();
          if (!draft.trim() || disabled) return;
          put(manual, { type: 'input', values: { gift_name: draft.trim() } });
          apply('custom');
          dialog.current?.close();
        }}>
          <label className="block">{name} · {text('$option.NpcVisit_Item.label')}
            <input autoFocus maxLength={100} value={draft} onChange={e => setDraft(e.target.value)}
              className="mp-input mt-2 block w-64 max-w-full" />
          </label>
          <div className="flex justify-end gap-2">
            <button type="button" className="mp-btn" onClick={() => dialog.current?.close()}>
              {t('neighborVisit.cancel')}
            </button>
            <button type="submit" className="mp-btn mp-btn-primary" disabled={!draft.trim() || disabled}>
              {t('neighborVisit.confirm')}
            </button>
          </div>
        </form>
      </dialog>
    </div>
  );
}

export function NeighborVisitEditor(props: Props) {
  const { t } = useTranslation();
  const {options, values, put, text, disabled, basePath, single} = props;
  const mode = values.NpcVisit_EditMatrix;
  const matrix = mode?.type === 'switch' && mode.value;
  const nicknames = values.NpcVisit_Nicknames;
  const expected = nicknames?.type === 'input' ? nicknames.values : {};
  const levels = values.NpcVisit_Levels;
  const edits = levels?.type === 'input' ? levels.values : {};
  const [people, setPeople] = useState<Record<string, Person>>({});
  useEffect(() => {
    if (!matrix || !basePath || !('__TAURI_INTERNALS__' in window)) return;
    let live = true;
    void (async () => {
      const { readTextFile, exists } = await import('@tauri-apps/plugin-fs');
      const read = async (file: string) => {
        const path = basePath + '/config/' + file + '.json';
        return (await exists(path)) ? JSON.parse(await readTextFile(path)) : {};
      };
      const uid = (await read('account_state')).current_uid || 'default';
      const data = await read('neighbor_visits');
      if (live) setPeople(data[uid]?.people || {});
    })().catch(() => { if (live) setPeople({}); });
    return () => { live = false; };
  }, [basePath, matrix]);

  // The visit runner reads this same ordered array, not JSON object key order.
  const targets = options.NpcVisit_Target;
  const rows = targets && (!targets.type || targets.type === 'select')
    ? targets.cases.flatMap(c => {
        const key = 'NpcVisit_Row_' + c.name;
        if (options[key]?.type !== 'checkbox') return [];
        const visit = c.pipeline_override?.Obsyc_NpcVisit as
          { custom_action_param?: { target_mode?: string } } | undefined;
        return [{ key, id: c.name, targetName: visit?.custom_action_param?.target_mode ?? c.name }];
      })
    : [];
  const target = values.NpcVisit_Target;
  const selectedId = target?.type === 'select' ? target.caseName : 'yunguo';
  const addressFields = (id: string) => {
    const row = options['NpcVisit_Row_' + id];
    if (!options.NpcVisit_Nicknames || !row) return null;
    const name = text(row.label || id);
    const playerLabel = text('$option.NpcVisit_Nicknames.label');
    const residentLabel = text('$option.NpcVisit_Call.label');
    const key = 'NpcVisit_Call_' + id;
    const menu = options[key], choice = values[key];
    const field = 'h-8 min-w-0 w-full rounded-md bg-bg-tertiary px-2 text-sm text-text-primary focus:ring-2 focus:ring-accent/50';
    return <div className="grid grid-cols-2 gap-2 text-xs text-text-secondary">
      <label className="min-w-0 space-y-1">
        <span className="block">{playerLabel}</span>
        <input aria-label={name + ' · ' + playerLabel} disabled={disabled} className={field}
          placeholder={text('$option.NpcVisit_Call.unset')}
          value={expected[id] ?? ''} onChange={e => put('NpcVisit_Nicknames', {
            type: 'input', values: {...expected, [id]: e.target.value},
          })}/>
      </label>
      {menu?.type === 'select' && <label className="min-w-0 space-y-1">
        <span className="block">{residentLabel}</span>
        <select aria-label={name + ' · ' + residentLabel} disabled={disabled} className={field}
          value={choice?.type === 'select' ? choice.caseName : 'unset'}
          onChange={e => put(key, {type: 'select', caseName: e.target.value})}>
          {menu.cases.map(c => <option key={c.name} value={c.name}>{text(c.label || c.name)}</option>)}
        </select>
      </label>}
    </div>;
  };
  return <div className="space-y-3">
    <div className="grid grid-cols-2 gap-1 rounded-xl bg-bg-tertiary p-1">
      {[true,false].map(flag => <button type="button" key={String(flag)} aria-pressed={matrix===flag}
        disabled={disabled} className={'rounded-lg py-2 text-sm font-medium ' +
          (matrix===flag ? 'bg-bg-primary text-accent shadow-sm' : 'text-text-secondary')}
        onClick={()=>{
          put('NpcVisit_EditMatrix',{type:'switch',value:flag});
          if (!flag && target?.type==='select' && !rows.some(row => row.id === target.caseName))
            put('NpcVisit_Target',{type:'select',caseName:'yunguo'});
        }}>{flag ? text('$option.NpcVisit_Table') : t('neighborVisit.single')}</button>)}
    </div>
    <p className="text-xs leading-relaxed text-text-secondary">
      {t('neighborVisit.independent')}
    </p>
    {options.NpcVisit_Nicknames &&
      <p className="text-xs leading-relaxed text-text-muted">{t('neighborVisit.nicknameHint')}</p>}
    {!matrix ? <>{single}{addressFields(selectedId)}</> : <>
      <p className="text-xs text-text-muted">{text('$option.NpcVisit_EditMatrix.description')}</p>
      {rows.map(({key, id, targetName}) => {
        const row=options[key], state=values[key];
        if(row.type!=='checkbox') return null;
        const name=text(row.label || id);
        const selected=state?.type==='checkbox'?state.caseNames:[];
        const special=row.cases.find(c=>c.name==='special');
        const toggle=(task:string, enabled:boolean)=>put(key,{type:'checkbox',caseNames:
          enabled?[...selected,task]:selected.filter(k=>k!==task)});
        const abilityName = special?.label ? text(special.label) : t('neighborVisit.noActivity');
        // The ledger uses the in-game target, independent of the UI language.
        const person = people[id] ?? people[targetName];
        return <section key={key} aria-label={name} className="space-y-2 rounded-xl border border-border bg-bg-secondary p-2.5">
          <div className="flex items-center gap-2 text-sm">
            {person?.avatar && <img className="size-7 rounded-full" alt="" src={'data:image/jpeg;base64,'+person.avatar}/>}
            <strong className="font-semibold">{name}</strong>
            <label className="ml-auto flex items-center gap-1.5 text-xs text-text-secondary">{t('neighborVisit.bond')}
              <input aria-label={name+' '+t('neighborVisit.bond')} className="w-10 rounded-md bg-bg-tertiary py-1 text-center"
                disabled={disabled} inputMode="numeric" maxLength={2} placeholder={person?.level || '—'}
                value={edits[id] || ''} onChange={e=>{
                  if(!/^[0-9]{0,2}$/.test(e.target.value)) return;
                  put('NpcVisit_EditLevels',{type:'switch',value:true});
                  put('NpcVisit_Levels',{type:'input',values:{...edits,[id]:e.target.value}});
                }}/>
            </label>
          </div>
          {addressFields(id)}
          <div className="grid grid-cols-[minmax(0,1fr)_minmax(min(55%,9.75rem),2.1fr)_minmax(4.75rem,1.4fr)] gap-1.5">
            <Toggle title={text('$option.NpcVisit_Mode.chat')} active={selected.includes('chat')}
              change={v=>toggle('chat',v)} disabled={disabled}/>
            <Gift {...props} id={id} name={name}/>
            <div className="grid" title={text('$option.NpcVisit_Special.label') + ' · ' + abilityName}>
              <Toggle title={abilityName} active={!!special && selected.includes('special')}
                change={v=>toggle('special',v)} disabled={disabled || !special}/>
            </div>
          </div>
        </section>;
      })}
    </>}
  </div>;
}
