import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  FLOW_TAB_ACTIVE_ARM_DELAY_MS,
  FLOW_TAB_HOVER_ARM_DELAY_MS,
  FLOW_TAB_HOVER_REVEAL_MS,
  FlowTabCloseController,
  getFlowTabCloseVisualState,
  type FlowTabCloseContext,
  type FlowTabCloseSnapshot,
} from '../src/features/tasks/flowTabCloseState';

const css = readFileSync(new URL('../src/obsyc.css', import.meta.url), 'utf8');
const workspace = readFileSync(
  new URL('../src/features/tasks/TasksPage.tsx', import.meta.url),
  'utf8',
);
const tabRail = readFileSync(
  new URL('../src/components/ui/TabRail.tsx', import.meta.url),
  'utf8',
);

describe('closable desktop flow tab layout and scoping contract', () => {
  it('locks the approved timing constants (350ms hover / 300ms active guard / 200ms hover arm)', () => {
    expect(FLOW_TAB_HOVER_REVEAL_MS).toBe(350);
    expect(FLOW_TAB_ACTIVE_ARM_DELAY_MS).toBe(300);
    expect(FLOW_TAB_HOVER_ARM_DELAY_MS).toBe(200);
  });

  it('keeps closable tab width stable at 18px inline padding and shifts label -6px when close is visible', () => {
    expect(css).toMatch(/\.mp-rail-tab-closable\s*\{[^}]*position:\s*relative;[^}]*padding:\s*0 18px;/s);
    expect(css).toMatch(
      /\.mp-rail-tab-closable\s*>\s*\.mp-rail-tab-label\s*\{[^}]*transform:\s*translateX\(0\);[^}]*transition:\s*transform 200ms var\(--mp-ease\);/s,
    );
    expect(css).toMatch(
      /\.mp-rail-tab-closable:is\(\.is-close-visible,\s*:has\(>\s*\.mp-rail-tab-close:focus-visible\)\)\s*>\s*\.mp-rail-tab-label\s*\{[^}]*transform:\s*translateX\(-6px\);/s,
    );
  });

  it('separates close button visibility from pointer arming and preserves keyboard focus-visible access', () => {
    expect(css).toMatch(
      /\.mp-rail-tab-closable\s*>\s*\.mp-rail-tab-close\s*\{[^}]*position:\s*absolute;[^}]*right:\s*6px;[^}]*opacity:\s*0;[^}]*pointer-events:\s*none;/s,
    );
    expect(css).toMatch(
      /\.mp-rail-tab-closable:is\(\.is-close-visible,\s*:has\(>\s*\.mp-rail-tab-close:focus-visible\)\)\s*>\s*\.mp-rail-tab-close\s*\{[^}]*opacity:\s*1;/s,
    );
    expect(css).toMatch(
      /\.mp-rail-tab-closable\.is-close-armed\s*>\s*\.mp-rail-tab-close,\s*\.mp-rail-tab-closable\s*>\s*\.mp-rail-tab-close:focus-visible\s*\{[^}]*pointer-events:\s*auto;/s,
    );
    expect(css).not.toMatch(/\.mp-rail-tab-closable:is\(:hover,\s*:focus-within\)/);
    expect(css).toMatch(/@media\s*\(prefers-reduced-motion:\s*reduce\)/);
  });

  it('wires the editable TabRail, canCloseFlowTab, closing-tab guards, mobile reset, and 14px close icon', () => {
    expect(workspace).toContain('mode="editable"');
    expect(workspace).not.toContain('mp-workflow-tabs');
    expect(workspace).toContain('if (isMobile) return new Set<string>();');
    expect(workspace).toContain('const isClosing = closingTabSet.has(inst.id);');
    expect(workspace).toContain('const canClose = canCloseFlowTab({');
    expect(workspace).not.toContain("addEventListener('wheel'");
    expect(tabRail).toContain('className="relative mp-rail-scroll mp-has-selection-indicator"');
    expect(tabRail).toContain("'relative z-[1] group mp-rail-tab max-w-[168px]'");
    expect(tabRail).toContain("hasCloseLayout && 'mp-rail-tab-closable'");
    expect(tabRail).toContain("close?.isCloseVisible && 'is-close-visible'");
    expect(tabRail).toContain("close?.isCloseArmed && 'is-close-armed'");
    expect(tabRail).toContain('<X className="w-3.5 h-3.5" strokeWidth={2} />');
  });
});

describe('FlowTabCloseController hover-intent and anti-misclick timing', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  function setupController(initial: { activeId: string | null; closable: string[] }) {
    let ctx: FlowTabCloseContext = {
      activeId: initial.activeId,
      closableIds: new Set(initial.closable),
    };
    let latest: FlowTabCloseSnapshot;
    const controller = new FlowTabCloseController(
      () => ctx,
      (snap) => {
        latest = snap;
      },
    );
    latest = controller.getSnapshot();

    const getVisual = (id: string) =>
      getFlowTabCloseVisualState(latest, {
        id,
        isActive: ctx.activeId === id,
        isClosable: ctx.closableIds.has(id),
      });

    const setCtx = (next: { activeId?: string | null; closable?: string[] }) => {
      const prevActive = ctx.activeId;
      const nextActive = next.activeId !== undefined ? next.activeId : ctx.activeId;
      ctx = {
        activeId: nextActive,
        closableIds: next.closable ? new Set(next.closable) : ctx.closableIds,
      };
      if (prevActive !== nextActive) {
        controller.handleActiveChange(prevActive, nextActive);
      }
      controller.syncContext();
    };

    return { controller, getVisual, setCtx };
  }

  it('keeps initial active tab immediately visible and armed, and never reveals an inactive tab left before 350ms', () => {
    const { controller, getVisual } = setupController({ activeId: 'a', closable: ['a', 'b', 'c'] });

    expect(getVisual('a')).toEqual({ isVisible: true, isArmed: true });
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });

    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(349);
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });

    controller.handlePointerLeave('b');
    vi.advanceTimersByTime(1000);
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });
    controller.dispose();
  });

  it('reveals inactive tab at 350ms, arms it at +200ms, and cancels arming if pointer leaves early', () => {
    const { controller, getVisual } = setupController({ activeId: 'a', closable: ['a', 'b'] });

    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(350);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });

    controller.handlePointerLeave('b');
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });
    vi.advanceTimersByTime(300);
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });

    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(350);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });
    vi.advanceTimersByTime(199);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });
    vi.advanceTimersByTime(1);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: true });
    expect(getVisual('a')).toEqual({ isVisible: true, isArmed: true });
    controller.dispose();
  });

  it('only reveals the final hovered tab during rapid A -> B -> C pointer sweeps', () => {
    const { controller, getVisual } = setupController({ activeId: 'a', closable: ['a', 'b', 'c', 'd'] });

    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(120);
    controller.handlePointerLeave('b');
    controller.handlePointerEnter('c');
    vi.advanceTimersByTime(120);
    controller.handlePointerLeave('c');
    controller.handlePointerEnter('d');

    vi.advanceTimersByTime(349);
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });
    expect(getVisual('c')).toEqual({ isVisible: false, isArmed: false });
    expect(getVisual('d')).toEqual({ isVisible: false, isArmed: false });

    vi.advanceTimersByTime(1);
    expect(getVisual('d')).toEqual({ isVisible: true, isArmed: false });

    vi.advanceTimersByTime(200);
    expect(getVisual('d')).toEqual({ isVisible: true, isArmed: true });
    controller.dispose();
  });

  it('keeps newly activated tab locked at 299ms and arms it cleanly at 300ms', () => {
    const { controller, getVisual, setCtx } = setupController({ activeId: 'a', closable: ['a', 'b'] });

    setCtx({ activeId: 'b' });
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });

    vi.advanceTimersByTime(299);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });

    vi.advanceTimersByTime(1);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: true });
    controller.dispose();
  });

  it('handles rapid A -> B -> C activation switches without stale timers prematurely arming C', () => {
    const { controller, getVisual, setCtx } = setupController({ activeId: 'a', closable: ['a', 'b', 'c'] });

    setCtx({ activeId: 'b' });
    vi.advanceTimersByTime(200);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });

    // Switch to C before B's guard expires -> C gets a fresh full 300ms guard
    setCtx({ activeId: 'c' });
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });
    expect(getVisual('c')).toEqual({ isVisible: true, isArmed: false });

    // At +100ms (where B's old 300ms timer would have fired), C must still be locked
    vi.advanceTimersByTime(100);
    expect(getVisual('c')).toEqual({ isVisible: true, isArmed: false });

    vi.advanceTimersByTime(199);
    expect(getVisual('c')).toEqual({ isVisible: true, isArmed: false });

    vi.advanceTimersByTime(1);
    expect(getVisual('c')).toEqual({ isVisible: true, isArmed: true });
    controller.dispose();
  });

  it('guards newly activated tabs from pending hover timers and keeps double-click rename safe', () => {
    const { controller, getVisual, setCtx } = setupController({ activeId: 'a', closable: ['a', 'b'] });

    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(450);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });

    // Activate B -> old hover arm timer (100ms remaining) must NOT prematurely arm B
    setCtx({ activeId: 'b' });
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });
    expect(getVisual('a')).toEqual({ isVisible: false, isArmed: false });

    vi.advanceTimersByTime(250);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });

    // Double-click enters edit mode (B removed from closable)
    setCtx({ closable: ['a'] });
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });

    // Exiting edit mode restores B as active and armed
    vi.advanceTimersByTime(300);
    setCtx({ closable: ['a', 'b'] });
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: true });
    controller.dispose();
  });

  it('preserves active tab state when an armed inactive tab starts closing and is removed', () => {
    const { controller, getVisual, setCtx } = setupController({ activeId: 'c', closable: ['a', 'b', 'c'] });

    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(550);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: true });
    expect(getVisual('c')).toEqual({ isVisible: true, isArmed: true });

    // B enters closingTabIds (removed from closableIds) while C stays active
    setCtx({ closable: ['a', 'c'] });
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });
    expect(getVisual('c')).toEqual({ isVisible: true, isArmed: true });

    // B is removed after 120ms close animation; C remains active and armed
    vi.advanceTimersByTime(120);
    setCtx({ activeId: 'c', closable: ['a', 'c'] });
    expect(getVisual('c')).toEqual({ isVisible: true, isArmed: true });
    controller.dispose();
  });

  it('cancels pending hover reveal on pointerdown, revokes state when non-closable, and resets cleanly on dispose', () => {
    const { controller, getVisual, setCtx } = setupController({ activeId: 'a', closable: ['a', 'b'] });

    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(200);
    controller.handlePointerDown('b');
    vi.advanceTimersByTime(500);
    expect(getVisual('b')).toEqual({ isVisible: false, isArmed: false });

    // Start both hover reveal and activation guard, then dispose -> snapshot resets & timers never fire
    controller.handlePointerEnter('b');
    vi.advanceTimersByTime(350);
    expect(getVisual('b')).toEqual({ isVisible: true, isArmed: false });
    controller.dispose();
    expect(controller.getSnapshot()).toEqual({
      hoverRevealId: null,
      hoverArmedId: null,
      activeGuardId: null,
    });
    vi.advanceTimersByTime(1000);
    expect(controller.getSnapshot()).toEqual({
      hoverRevealId: null,
      hoverArmedId: null,
      activeGuardId: null,
    });

    // Only one open flow left -> active tab A loses close button
    setCtx({ closable: [] });
    expect(getVisual('a')).toEqual({ isVisible: false, isArmed: false });
  });
});
