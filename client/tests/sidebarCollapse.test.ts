import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { PAGES } from '@/components/shell/pages';
import { GAME_ICONS } from '@/assets/gameIcons';

const css = readFileSync(new URL('../src/obsyc.css', import.meta.url), 'utf8');
const indexCss = readFileSync(new URL('../src/index.css', import.meta.url), 'utf8');
const shell = readFileSync(
  new URL('../src/components/shell/ShellContext.tsx', import.meta.url),
  'utf8',
);
const sidebar = readFileSync(
  new URL('../src/components/shell/DesktopSidebar.tsx', import.meta.url),
  'utf8',
);
const appShell = readFileSync(
  new URL('../src/components/shell/DesktopAppShell.tsx', import.meta.url),
  'utf8',
);
const connectPopover = readFileSync(
  new URL('../src/components/shell/ConnectPopover.tsx', import.meta.url),
  'utf8',
);
const controlMotion = readFileSync(
  new URL('../src/utils/controlMotion.ts', import.meta.url),
  'utf8',
);

const SRC_DIR = fileURLToPath(new URL('../src/', import.meta.url));

function listSourceFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return listSourceFiles(path);
    return /\.tsx?$/.test(entry.name) ? [path] : [];
  });
}

const LOCALE_FILES = ['zh-CN', 'en-US', 'zh-TW', 'ja-JP', 'ko-KR'] as const;

describe('Galactic Bazaar navigation', () => {
  it('places the local minigames icon immediately below assist and opens its own page', () => {
    const pages = Object.keys(PAGES);
    const index = pages.indexOf('assist');
    expect(pages.slice(index, index + 3)).toEqual(['assist', 'minigames', 'album']);
    expect(PAGES.minigames.icon).toBe(GAME_ICONS.minigames);
    expect(readFileSync(join(SRC_DIR, 'features/assist/ResidentAssistModal.tsx'), 'utf8')).not.toContain('StoryAuctionPanel');
    expect(readFileSync(join(SRC_DIR, 'features/mini-games/MiniGamesPage.tsx'), 'utf8')).toContain('<StoryAuctionPanel');
  });
});

describe('desktop navigation collapse', () => {
  it('defines the collapsed width and keeps no seam handle outside the rail', () => {
    expect(css).toMatch(/--mp-sidebar-collapsed-width:\s*56px;/);
    // The toggle is an ordinary rail row now; the absolutely positioned seam chip is gone.
    for (const removed of [
      '.mp-sidebar-toggle-zone',
      '.mp-sidebar-toggle',
      '--mp-rail-surface',
      'data-pinned',
    ]) {
      expect(css).not.toContain(removed);
    }
    expect(indexCss).not.toContain('--mp-rail-surface');
    expect(sidebar).not.toContain('mp-sidebar-toggle');
  });

  it('animates the rail width and cross-fades the two states instead of snapping', () => {
    expect(css).toMatch(/--mp-rail-duration:\s*240ms;/);
    expect(css).toMatch(/\.mp-nav-rail\s*\{[^}]*transition:\s*width var\(--mp-rail-duration\) var\(--mp-ease\);/s);
    // Expanded-only content fades out first, collapsed-only markers fade in after the rail settles.
    expect(css).toMatch(
      /\.mp-nav-fade\s*\{[^}]*transition:\s*opacity 160ms var\(--mp-ease\) 90ms,\s*max-width var\(--mp-rail-duration\) var\(--mp-ease\);/s,
    );
    expect(css).toMatch(
      /\.mp-nav-shell\[data-nav-collapsed='true'\] \.mp-nav-fade\s*\{[^}]*max-width:\s*0;[^}]*opacity:\s*0;[^}]*transition:\s*opacity 100ms var\(--mp-ease\) 0ms,/s,
    );
    expect(css).toMatch(
      /\.mp-nav-shell\[data-nav-collapsed='true'\] \.mp-nav-fade-collapsed\s*\{[^}]*opacity:\s*1;[^}]*transition:\s*opacity 120ms var\(--mp-ease\) 110ms;/s,
    );
    // The toggle swaps a single direction glyph instead of cross-fading two stacked ones.
    expect(css).not.toContain('.mp-nav-swap');
    expect(sidebar).toContain('const ToggleIcon = collapsed ? PanelLeftOpen : PanelLeftClose');
    expect(sidebar).toContain('<ToggleIcon className={RAIL_GLYPH}');
  });

  it('drops the collapse motion when the app switch or the system preference turns it off', () => {
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{\s*:is\(\.mp-nav-rail,[\s\S]*?transition:\s*none !important;/s,
    );
    expect(css).toMatch(
      /html\[data-mp-motion='off'\]\s*:is\(\.mp-nav-rail,[\s\S]*?transition:\s*none !important;/s,
    );
    expect(css).toMatch(
      /:is\(\.mp-nav-rail,[\s\S]*?\.mp-nav-conn\)\s*\{\s*transition:\s*none !important;/s,
    );
  });

  it('scopes the shared collapse rhythm to one shell wrapper', () => {
    expect(appShell).toContain('sidebarCollapsed,');
    expect(appShell).toContain('mp-nav-shell h-full min-w-0 flex min-h-0');
    expect(appShell).toContain("data-nav-collapsed={sidebarCollapsed ? 'true' : 'false'}");
    expect(sidebar).toContain('mp-nav-rail relative shrink-0');
  });

  it('does not change the seam handle or sidebar geometry by window width', () => {
    expect(css).not.toContain('[data-narrow');
    expect(css).not.toContain('[data-overlay');
  });

  it('uses the breakpoint only for automatic collapse and lets manual toggles override it', () => {
    expect(shell).toContain("export const NAV_AUTO_COLLAPSE_QUERY = '(max-width: 1079px)';");
    expect(shell).toContain('const autoCollapsed = useMediaQuery(NAV_AUTO_COLLAPSE_QUERY);');
    expect(shell).toContain('const [sidebarCollapsed, setSidebarCollapsed] = useState(autoCollapsed);');
    expect(shell).toMatch(
      /useEffect\(\(\) => \{\s*setSidebarCollapsed\(autoCollapsed\);\s*\}, \[autoCollapsed\]\);/,
    );
    expect(shell).toMatch(
      /const toggleSidebarCollapsed = useCallback\(\s*\(\) => setSidebarCollapsed\(\(prev\) => !prev\),\s*\[\],\s*\);/,
    );
    for (const removed of [
      'narrowNav',
      'sidebarExpandedOverlay',
      'setSidebarExpandedOverlay',
      'setManualCollapsed',
      'NARROW_NAV_QUERY',
    ]) {
      expect(shell).not.toContain(removed);
    }
  });

  it('no longer ships the mobile drawer state or the hamburger trigger', () => {
    for (const removed of ['mobileDrawerOpen', 'setMobileDrawerOpen', 'toggleMobileDrawer']) {
      expect(shell).not.toContain(removed);
    }
    expect(sidebar).not.toContain('createPortal');
    expect(sidebar).not.toContain('mobile-nav-drawer');
    expect(sidebar).not.toContain('mobile-sidebar-autoflow-entry');

    const triggerPath = join(SRC_DIR, 'components/shell/MobileNavTrigger.tsx');
    expect(existsSync(triggerPath)).toBe(false);

    const offenders = listSourceFiles(SRC_DIR)
      .filter((file) => readFileSync(file, 'utf8').includes('MobileNavTrigger'))
      .map((file) => relative(SRC_DIR, file));
    expect(offenders).toEqual([]);
  });

  it('keeps one inline sidebar with no narrow-window overlay panel', () => {
    expect(sidebar).toContain('id="desktop-sidebar"');
    expect(sidebar).toContain("data-collapsed={collapsed ? 'true' : 'false'}");
    expect(sidebar).toContain("? 'w-[var(--mp-sidebar-collapsed-width)]'");
    expect(sidebar).toContain(": 'w-[var(--mp-sidebar-width)]'");
    expect(sidebar).toContain('const collapsed = sidebarCollapsed;');
    for (const removed of [
      'data-narrow',
      'data-overlay',
      'useModalFocusTrap',
      'fixed inset-0 z-0 bg-black/25',
      'absolute inset-y-0 left-0 z-10 w-[var(--mp-sidebar-width)]',
      'role={overlayOpen ?',
    ]) {
      expect(sidebar).not.toContain(removed);
    }
  });

  it('keeps the icon-only sidebar toggle accessible in both rail modes', () => {
    expect(sidebar).toMatch(/navigateRootPage,\s*sidebarCollapsed,\s*toggleSidebarCollapsed,/);
    expect(sidebar).toContain('data-testid="sidebar-collapse-toggle"');
    expect(sidebar).toContain("t('redesign.nav.expandSidebar', '展开侧边栏')");
    expect(sidebar).toContain("t('redesign.nav.collapseSidebar', '收起侧边栏')");
    expect(sidebar).toContain('aria-expanded={!collapsed}');
    expect(sidebar).toContain('aria-controls="desktop-sidebar"');
    expect(sidebar).toContain('onClick={toggleSidebarCollapsed}');
    // Same row contract as the settings entry, so it inherits the rail surface and padding.
    const toggleButton = sidebar.slice(sidebar.indexOf('data-testid="sidebar-collapse-toggle"'));
    expect(toggleButton).toContain('RAIL_ROW');
    expect(toggleButton.split('</button>')[0]).not.toContain('RAIL_LABEL');
    // No pin timer or duration probe: the row moves with the rail instead of being chased.
    expect(sidebar).not.toContain('railTransitionMs');
    expect(sidebar).not.toContain('pinTimerRef');
  });

  it('opts the toggle out of the shared click ripple and press scale', () => {
    // The ripple is a fixed-position snapshot taken at click time; the handle moves with the
    // rail, so the wave would be left behind at the old seam position.
    expect(sidebar).toContain('data-mp-no-press');
    expect(controlMotion).toContain("el.closest('[data-mp-no-press]')");
    expect(controlMotion).toMatch(
      /if \(!el\.matches\('button'\) \|\| el\.closest\('\[data-mp-no-press\]'\) \|\|/,
    );
  });

  it('asks the navigation indicator to visit entries in their rendered order', () => {
    expect(sidebar).toMatch(
      /<SelectionIndicator\s+containerRef={asideRef}\s+activeKey={currentPage}\s+variant="nav"\s+traverseOrdered\s+\/>/s,
    );
  });

  it('renders every entry through the one shared rail row instead of per-state utility swaps', () => {
    expect(sidebar).toContain("const RAIL_ROW = 'mp-nav-row';");
    expect(sidebar).toContain("const RAIL_ICON = 'w-[18px] h-[18px] shrink-0';");
    expect(sidebar).toContain("const RAIL_GLYPH = 'w-[17px] h-[17px] shrink-0';");
    expect(sidebar).toContain("const RAIL_LABEL = 'mp-nav-fade flex-1 min-w-0 truncate';");
    expect(sidebar).toContain('content={collapsed ? label : undefined}');
    expect(sidebar).toContain('<span className={RAIL_LABEL}>{label}</span>');
    expect(sidebar).toContain("<span className={RAIL_LABEL}>{t('settings.title', '设置')}</span>");
    expect(sidebar).toContain("<NavGroupHeading label={t('redesign.nav.planning', '规划')} />");
    // Expanded and collapsed states now share one row layout, so the label never enters/leaves the DOM.
    expect(sidebar).not.toContain("'sr-only' : 'flex-1 min-w-0 truncate'");
    expect(sidebar).not.toContain("collapsed ? RAIL_ROW");
    expect(sidebar).not.toContain("'w-4 h-4 shrink-0'");
    expect(css).toMatch(/\.mp-nav-row\s*\{[^}]*height:\s*2rem;[^}]*padding-inline:\s*7px;[^}]*gap:\s*8px;/s);
    expect(css).toMatch(
      /\.mp-nav-shell\[data-nav-collapsed='true'\] \.mp-nav-row\s*\{[^}]*padding-inline:\s*7px 0;[^}]*gap:\s*0;/s,
    );
    // The pinned 自动流 entry keeps its taller expanded row and interpolates down to 32px.
    expect(sidebar).toContain('mp-nav-row mp-nav-row-primary');
    expect(css).toMatch(/\.mp-nav-row-primary\s*\{[^}]*height:\s*2\.125rem;/s);
    // 入口与右侧页头同高居中，底色不压过页头的分隔线。
    expect(sidebar).toContain('className="mp-nav-primary"');
    expect(css).toMatch(/\.mp-nav-primary\s*\{[^}]*align-items:\s*center;[^}]*height:\s*var\(--mp-header-height, 56px\);/s);
    expect(css).toMatch(
      /\.mp-nav-shell\[data-nav-collapsed='true'\] \.mp-nav-row-primary\s*\{[^}]*height:\s*2rem;/s,
    );
    // Both running-states stay mounted and cross-fade rather than swapping JSX branches.
    expect(sidebar).toContain(
      'mp-nav-fade-collapsed absolute right-1 top-1 w-1.5 h-1.5 rounded-full bg-accent task-running-indicator',
    );
    expect(sidebar).toContain('mp-nav-fade mp-nav-fade-badge');
    expect(css).toMatch(/\.mp-nav-fade-badge\s*\{\s*--mp-nav-fade-open:\s*96px;/s);
  });

  it('turns collapsed group headings into a centered hairline instead of removing them', () => {
    expect(sidebar).toContain('function NavGroupHeading({ label }: { label: string })');
    expect(sidebar).toContain('className="mp-nav-fade absolute inset-y-0 left-2 right-0 flex items-center');
    expect(sidebar).toContain('mp-nav-fade-collapsed absolute inset-0 flex items-center justify-center');
    expect(sidebar).toContain('<span className="mp-nav-group-rule" />');
    expect(sidebar).not.toContain('{!collapsed && (');
    expect(css).toMatch(
      /\.mp-nav-group-rule\s*\{[^}]*width:\s*20px;[^}]*height:\s*1px;[^}]*background:\s*var\(--color-border-strong\);/s,
    );
  });

  it('needs no surface token because the toggle sits on the rail itself', () => {
    // The row paints nothing: it inherits the rail's chrome fill, so no surface variable,
    // border, shadow or reveal animation has to be kept in sync with three rail modes.
    expect(css).not.toContain('--mp-rail-surface');
    expect(indexCss).not.toContain('--mp-rail-surface');
    expect(css).not.toContain('--mxu-bg-chrome, var(--color-bg-chrome)');
    const toggleButton = sidebar.slice(sidebar.indexOf('data-testid="sidebar-collapse-toggle"'));
    const toggleClassNames = toggleButton.slice(0, toggleButton.indexOf('>'));
    // Only the shared hover tint is allowed; no static fill or border of its own.
    expect(toggleClassNames).not.toMatch(/(?<!hover:)bg-bg-/);
    expect(toggleClassNames).not.toMatch(/\bborder(-|['"\s])/);
  });

  it('keeps the desktop connection control readable inside the Direction B status card', () => {
    expect(sidebar).toContain('id="connection-panel"');
    expect(sidebar).toContain('data-connect-trigger="true"');
    expect(sidebar).toContain('onClick={(event) => toggleConnectPopover(event.currentTarget)}');
    expect(sidebar).toContain('connectionPill.className');
    expect(sidebar).toContain('connectionPill.dotClassName');
    expect(sidebar).toContain("'mp-nav-conn'");
    expect(sidebar).toContain('mp-conn-card');
    expect(sidebar).toContain('<Gamepad2');
    expect(sidebar).toContain('{connectionPill.label}');
    expect(sidebar).toContain('aria-label={connectionPill.label}');
  });

  it('removes the docs shortcut and footer divider while keeping standard nav spacing', () => {
    expect(sidebar).not.toContain('data-testid="sidebar-docs-entry"');
    expect(sidebar).not.toContain('openDocsPage');
    expect(sidebar).not.toContain('border-t border-border-chrome');
    expect(sidebar).toContain('px-3 pt-1 pb-3 flex flex-col gap-1.5');
  });

  it('uses the current connection state as the connection tooltip text when collapsed', () => {
    expect(sidebar).toContain('content={collapsed ? connectionPill.label : undefined}');
    expect(sidebar).toContain('aria-label={connectionPill.label}');
    expect(sidebar).not.toContain('deviceLabel');
    expect(sidebar).not.toContain('connectionTitle');
    expect(sidebar).not.toContain("t('controller.idleStandbyHint')");
  });

  it('lets the selection highlight sweep over the connection card without hiding its contents', () => {
    expect(sidebar).toContain('<div className="shrink-0 px-3 pt-1 pb-3 flex flex-col gap-1.5">');
    expect(sidebar).toContain('mp-conn-card relative z-[1]');
    // The selectable settings row stays above the indicator, just like the nav items.
    const settingsButton = sidebar.slice(sidebar.indexOf('data-selection-key="settings"'));
    expect(settingsButton).toContain("'relative z-[1]'");
    // Filter would create a stacking context and bring the status surface back over the indicator.
    expect(css).not.toMatch(/\.mp-nav-conn\s*\{[^}]*filter/s);
    expect(css).not.toMatch(/\.mp-nav-conn:hover\s*\{[^}]*filter:/s);
  });

  it('uses a nav-shaped rounded rectangle and brighter connected state for the connection row', () => {
    expect(sidebar).toContain('rounded-md flex items-center text-reading');
    expect(sidebar).toContain('mp-nav-row');
    expect(css).toMatch(/\.mp-conn-pill-ok\s*\{[^}]*--mp-conn-surface:\s*color-mix\(in srgb, #34d399 18%/s);
    expect(css).toMatch(/\.mp-conn-pill-ok\s*\{[^}]*--mp-conn-ink:\s*#059669;/s);
    expect(css).toMatch(/\.mp-conn-dot-ok\s*\{[^}]*background-color:\s*#10b981;/s);
    expect(css).not.toContain('.mp-nav-seam');
    expect(css).not.toContain('.mp-conn-pill {');
  });

  it('colors only the status dot until the connection row is focused or open', () => {
    expect(css).toMatch(/\.mp-nav-conn\s*\{[^}]*color:\s*var\(--color-text-secondary\);/s);
    expect(css).toMatch(
      /\.mp-nav-conn:is\(:focus-visible, \[aria-expanded='true'\]\)\s*\{[^}]*background:\s*var\(--mp-conn-surface/s,
    );
    expect(css).toMatch(
      /\.mp-nav-conn:is\(:focus-visible, \[aria-expanded='true'\]\)\s*\{[^}]*color:\s*var\(--mp-conn-ink/s,
    );
    expect(css).toMatch(/\.mp-nav-conn:hover\s*\{[^}]*background:\s*var\(--color-bg-hover\)/s);
    expect(css).not.toMatch(/\.mp-conn-pill-ok\s*\{[^}]*background:/s);
    expect(css).not.toContain('.mp-conn-pill-ok.open');
    expect(sidebar).not.toContain("connectPopoverOpen && 'open'");
    expect(sidebar).toContain('aria-expanded={connectPopoverOpen}');
  });

  it('repositions the open connection popover when the sidebar width changes', () => {
    expect(connectPopover).toMatch(/connectAnchorRef,[\s\S]*sidebarCollapsed,/);
    expect(connectPopover).toMatch(/setConnectionSlotEl,\s*sidebarCollapsed,\s*\]\);/);
  });

  it('drops the hamburger label from every shipped dictionary', () => {
    for (const locale of LOCALE_FILES) {
      const source = readFileSync(
        new URL(`../src/i18n/locales/${locale}.ts`, import.meta.url),
        'utf8',
      );
      expect(source, locale).not.toContain('openMenu');
    }
  });
});
