import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const picker = readFileSync(
  new URL('../src/features/settings/basic/ThemeModePicker.tsx', import.meta.url),
  'utf8',
);
const appearance = readFileSync(
  new URL('../src/features/settings/basic/AppearanceSection.tsx', import.meta.url),
  'utf8',
);
const css = readFileSync(new URL('../src/obsyc.css', import.meta.url), 'utf8');

/**
 * `ThemeMode` is the resolved pair ('light' | 'dark'); the picker needs the tri-state
 * `theme` of the settings. Importing the wrong one type-checks every value except 'system'
 * and only fails in `tsc`, which the test runner never invokes.
 */
describe('theme mode picker types', () => {
  it('uses the tri-state theme of the settings, not the resolved ThemeMode', () => {
    expect(picker).toContain("type Theme = AppSettings['theme'];");
    expect(picker).not.toContain("import type { ThemeMode } from '@/themes';");
    expect(picker).toContain('value: Theme;');
    expect(picker).toContain('onChange: (mode: Theme) => void;');
  });
});

describe('theme mode picker', () => {
  it('replaces the segmented text control with preview orbs', () => {
    // Three text labels carried no preview for the most visual setting on the page.
    expect(appearance).toContain('<ThemeModePicker');
    expect(appearance).not.toContain('<Segmented');
    expect(appearance).not.toContain('theme${value.charAt');
  });

  it('gives every mode its own button, including system', () => {
    // Following the system must be a visible option, not a second press on whichever mode
    // happens to be active.
    expect(picker).toContain("{ mode: 'light' as const");
    expect(picker).toContain("{ mode: 'dark' as const");
    expect(picker).toContain("{ mode: 'system' as const");
    // A plain select: no toggle-back-to-system trick.
    expect(picker).toContain('onClick={() => onChange(mode)}');
    expect(picker).not.toContain("value === mode ? 'system'");
  });

  it('marks exactly one mode as selected and the live appearances as active', () => {
    expect(picker).toContain('const selected = value === mode');
    expect(picker).toContain("const live = mode === 'system' ? selected : selected || value === 'system'");
    // aria-checked follows the real selection, so a screen reader hears one checked radio.
    expect(picker).toContain('aria-checked={selected}');
    expect(picker).toContain("data-selected={selected ? 'true' : 'false'}");
  });

  it('is a radiogroup so the orbs stay keyboard reachable', () => {
    expect(picker).toContain('role="radiogroup"');
    expect(picker).toContain('role="radio"');
  });

  it('shows every orb its own mode icon, not only the live ones', () => {
    // The badge identifies which mode an orb stands for. Gating it on `live` meant picking
    // dark mode removed the sun badge from the light orb, so the row lost its labels.
    const badgeBlock = picker.slice(picker.indexOf('mp-theme-mode-badge'));
    expect(badgeBlock).toContain('<Icon');
    // No conditional wrapper around the badge.
    expect(picker).not.toMatch(/\{live && \(\s*<span[^>]*mp-theme-mode-badge/);
  });

  it('keeps the light orb light while a dark theme is active', () => {
    // `var(--color-bg-primary)` follows the current theme, so under a dark theme the light
    // preview turned dark and the two orbs became indistinguishable.
    expect(css).toMatch(/\.mp-theme-mode\[data-preview='light'\] \.mp-theme-mode-orb\s*\{[^}]*background-color:\s*#fbfbfc/s);
    expect(css).not.toMatch(/data-preview='light'\][^{]*\{[^}]*background-color:\s*var\(--color-bg-primary\)/s);
    // The badge also needs a fixed surface: a theme-tinted one vanishes on the dark orb.
    expect(css).toMatch(/\.mp-theme-mode-badge\s*\{[^}]*background:\s*#1b1e26/s);
    expect(css).not.toMatch(/\.mp-theme-mode-badge\s*\{[^}]*background:\s*var\(--color-bg-panel/s);
  });

  it('previews the system orb with the appearance the OS actually reports', () => {
    // A split light/dark graphic described an abstraction; the orb now shows the result of
    // choosing "system", which is whatever appearance is currently in effect.
    expect(picker).toContain('systemAppearance');
    expect(picker).toContain("const preview = mode === 'system' ? systemAppearance : mode");
    expect(picker).toContain('data-preview={preview}');
    // The half-and-half graphic is gone.
    expect(css).not.toContain('linear-gradient(to right, transparent 50%, #15171c 50%)');
    expect(css).not.toMatch(/data-mode='system'\] \.mp-theme-mode-orb/);
    // Both preview values share the same painting rules as the concrete modes. The light
    // orb needs a fixed light surface, not the theme's own background.
    expect(css).toMatch(/\.mp-theme-mode\[data-preview='light'\] \.mp-theme-mode-orb\s*\{[^}]*background-color:\s*#fbfbfc/s);
    expect(css).toMatch(/\.mp-theme-mode\[data-preview='dark'\] \.mp-theme-mode-orb\s*\{[^}]*background-color:\s*#15171c/s);
  });

  it('keeps the system orb on the OS appearance even when another theme is picked', () => {
    // Passing the theme in effect meant picking "dark" on a light OS made the system orb
    // dark too, which misrepresents what following the system would give you. The source is
    // the un-forced system appearance, not the window appearance we pushed to the OS.
    expect(appearance).toContain('const osAppearance = useSystemAppearance();');
    expect(appearance).toContain('systemAppearance={osAppearance}');
    // The accent orbs still follow the theme in effect, so the two must not share a value.
    expect(appearance).toContain("const resolvedMode = theme === 'system' ? osAppearance : theme");
  });

  it('colours every badge by the picked mode, not by each orb brightness', () => {
    // One badge colour per row keeps the three orbs reading as a single control. Colouring
    // each badge by its own orb made the row look like a jumble.
    expect(picker).toContain("data-mode={value === 'system' ? systemAppearance : value}");
    // Light mode: light plate, dark glyph. Dark mode: the reverse, driven by the group.
    expect(css).toMatch(/\.mp-theme-mode-badge\s*\{[^}]*background:\s*#f2f4f8;[^}]*color:\s*#1b1e26;/s);
    expect(css).toMatch(/\.mp-theme-modes\[data-mode='dark'\] \.mp-theme-mode-badge\s*\{[^}]*background:\s*#1b1e26;[^}]*color:\s*#f2f4f8;/s);
    // The per-orb variant must be gone, or the two rules fight.
    expect(css).not.toMatch(/data-preview='dark'\] \.mp-theme-mode-badge/);
  });

  it('follows the OS while the dialog is open', () => {
    // Reading the system appearance once would leave the preview stale after a system theme
    // change, so the hook subscribes to both the media query and the release push.
    expect(appearance).toContain('useSystemAppearance()');
    expect(appearance).not.toContain("useMediaQuery('(prefers-color-scheme: dark)')");
    const nativeAppearance = readFileSync(
      new URL('../src/utils/nativeAppearance.ts', import.meta.url),
      'utf8',
    );
    expect(nativeAppearance).toContain("media?.addEventListener('change', sync)");
    // A release does not always emit a change event, so it also pushes to subscribers.
    expect(nativeAppearance).toContain('subscribeSystemAppearance(sync)');
  });

  it('sits directly under the theme row with no accent label between them', () => {
    // The accent row had its own heading, which read as a separate section.
    const card = appearance.slice(
      appearance.indexOf('className="mp-card"'),
      appearance.indexOf('mp-accent-panel'),
    );
    expect(card).not.toContain("t('settings.accentColor')");
    // The grid follows the theme row immediately, with no label row in between.
    const between = appearance.slice(
      appearance.indexOf('<ThemeModePicker'),
      appearance.indexOf('className="mp-accent-panel"'),
    );
    expect(between).not.toContain('mp-set-row-label');
    expect(between).not.toContain('mp-set-row-right');
  });

  it('distinguishes the selected orb from the ones that are merely live', () => {
    // Under system, light and dark are live but only system is selected; the outer ring
    // marks the real selection without adding a blurred shadow.
    expect(css).toMatch(/\.mp-theme-mode\[data-selected='true'\]\s*\{[^}]*0 0 0 3px var\(--color-accent\)/s);
    expect(css).toMatch(/\.mp-theme-mode\[data-active='true'\] \.mp-theme-mode-orb\s*\{[^}]*inset 0 0 0 2px var\(--color-accent\)/s);
  });

  it('drops the hover lift when motion is off', () => {
    expect(css).toMatch(
      /html:not\(\[data-mp-motion='off'\]\) \.mp-theme-mode:hover\s*\{[^}]*transform:\s*scale/s,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{\s*\.mp-theme-mode\s*\{[^}]*transition:\s*none !important;/s,
    );
  });
});
