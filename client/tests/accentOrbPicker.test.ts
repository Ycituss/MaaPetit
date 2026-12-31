import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const appearance = readFileSync(
  new URL('../src/features/settings/basic/AppearanceSection.tsx', import.meta.url),
  'utf8',
);
const orb = readFileSync(
  new URL('../src/features/settings/basic/AccentOrb.tsx', import.meta.url),
  'utf8',
);
const grid = readFileSync(
  new URL('../src/features/settings/basic/AccentOrbGrid.tsx', import.meta.url),
  'utf8',
);
const css = readFileSync(new URL('../src/obsyc.css', import.meta.url), 'utf8');

describe('accent orb picker', () => {
  it('shows every accent at once instead of behind a dropdown', () => {
    // A menu hides the one thing a colour picker exists to show.
    expect(appearance).toContain('<AccentOrbGrid');
    expect(appearance).not.toContain('SelectDropdown');
    expect(appearance).not.toContain('ADD_ACCENT_VALUE');
    expect(appearance).toContain('className="mp-accent-panel"');
  });

  it('paints each orb the way t3 code paints its theme circles', () => {
    // Two offset radial gradients, blurred and over-scaled, then cropped by the parent.
    expect(orb).toContain('radial-gradient(circle at');
    expect(orb).toContain('in oklab');
    expect(orb).toContain("filter: 'blur(3px)'");
    expect(orb).toContain("transform: 'scale(1.1)'");
    // The offset between the two centres is what reads as light falling from one side.
    expect(orb).toContain("accentCenter: '72% 22%'");
    expect(orb).toContain("secondaryCenter: '18% 82%'");
    // Dark mode mirrors the light so the highlight stays near the viewer.
    expect(orb).toContain("accentCenter: '28% 78%'");
    expect(orb).toContain("secondaryCenter: '82% 18%'");
  });

  it('crops the blurred spill so the orb keeps a clean edge', () => {
    expect(css).toMatch(/\.mp-accent-orb-orb\s*\{[^}]*overflow:\s*hidden;[^}]*border-radius:\s*50%;/s);
    expect(css).toMatch(/\.mp-accent-orb-paint\s*\{[^}]*position:\s*absolute;[^}]*inset:\s*0;/s);
  });

  it('mixes colour in oklab rather than sRGB', () => {
    // Mixing a saturated accent towards transparent in sRGB passes through grey.
    const start = orb.indexOf('export function accentOrbBackground');
    const paintFn = orb.slice(start, orb.indexOf('/**', start));
    expect(paintFn).toContain('color-mix(in oklab,');
    expect(paintFn).not.toMatch(/rgba?\(/);
  });

  it('gives only the 露卡果实 presets the speckle texture', () => {
    // The texture is data-driven, so the eight original accents keep their plain gradient.
    expect(orb).toContain("const textured = accent.texture === 'luka'");
    expect(orb).toContain('export function lukaOrbLayerStyle');
    // Four dot grids at co-prime periods; one grid tiles into a visible weave.
    expect(orb).toMatch(/11px 11px/);
    expect(orb).toMatch(/17px 17px/);
    expect(orb).toMatch(/23px 23px/);
    expect(orb).toMatch(/29px 29px/);
    // The plain painter must not carry any glitter layer.
    const plain = orb.slice(orb.indexOf('export function accentOrbLayerStyle'));
    expect(plain.slice(0, plain.indexOf('}'))).not.toContain('rgb(255 255 255 / 0.9)');
  });

  it('marks the selection with an inset ring, not a shadow or a scale', () => {
    expect(css).toMatch(
      /\.mp-accent-orb\.is-selected \.mp-accent-orb-orb\s*\{[^}]*inset 0 0 0 2px var\(--color-accent\)/s,
    );
    // A blurred outer shadow would grey the orb's own colour.
    const selected = css.slice(
      css.indexOf('.mp-accent-orb.is-selected .mp-accent-orb-orb {'),
      css.indexOf('.mp-accent-orb-add'),
    );
    expect(selected).not.toMatch(/box-shadow:[^;]*\b\d+px\s+\d+px\s+\d+px/);
    expect(css).not.toMatch(/\.mp-accent-orb\.is-selected[^{]*\{[^}]*transform:\s*scale/s);
  });

  it('animates only a hover scale, with no rotation', () => {
    // t3's orbs are static; the only motion is the hover lift.
    expect(css).toMatch(/\.mp-accent-orb:hover\s*\{[^}]*transform:\s*scale\(1\.06\)/s);
    expect(css).not.toContain('@keyframes mp-orb');
    expect(css).not.toContain('rotateX');
    expect(css).not.toContain('conic-gradient');
  });

  it('keeps edit and delete outside the radio button', () => {
    // A role="radio" containing other buttons is invalid and breaks the roving tab stop.
    const radio = orb.slice(orb.indexOf('role="radio"'), orb.indexOf('</button>'));
    expect(radio).not.toContain('mp-accent-orb-action');
    expect(orb).toContain('mp-accent-orb-actions');
  });

  it('moves the focus ring with the arrow keys and keeps one tab stop', () => {
    expect(grid).toContain('role="radiogroup"');
    expect(orb).toContain('aria-checked={selected}');
    expect(grid).toContain("case 'ArrowRight':");
    expect(grid).toContain('columnCount()');
    // The roving tab stop follows a stable accent name, not a list position that can go stale.
    expect(grid).toContain("const [activeName, setActiveName] = useState<string | null>(null)");
    expect(grid).toContain('const tabStopName = activeStillPresent');
    expect(grid).toContain('tabIndex: String(accent.name) === tabStopName ? 0 : -1');
    // dnd-kit's keyboard sensor would steal the arrow keys from the radiogroup.
    expect(grid).not.toContain('KeyboardSensor');
  });

  it('keeps add outside the radio group as a normal tabbable button', () => {
    const add = orb.slice(orb.indexOf('export function AddAccentOrb'));
    expect(add).not.toContain('role="radio"');
    expect(add).not.toContain('aria-checked');
    expect(add).not.toContain('tabIndex');
    expect(grid.indexOf('<AddAccentOrb')).toBeGreaterThan(grid.indexOf('</DndContext>'));
  });

  it('reorders custom accents through the store action the grid was given', () => {
    expect(appearance).toContain('onReorder={reorderCustomAccents}');
    expect(grid).toContain('onReorder(oldIndex, newIndex)');
    expect(grid).toContain('<SortableContext items={customIds}');
  });

  it('drops the hover lift when the app or the system turns motion off', () => {
    expect(css).toMatch(
      /html:not\(\[data-mp-motion='off'\]\) \.mp-accent-orb:hover\s*\{[^}]*transform:\s*scale/s,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{[^}]*\.mp-accent-orb,[\s\S]*?transition:\s*none !important;/s,
    );
  });
});
