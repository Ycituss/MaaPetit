param(
    [ValidateSet('Check', 'Runtime', 'Build', 'Package')]
    [string]$Action = 'Package',
    [string]$ClientCache = '',
    [string]$SaveClientCache = '',
    [string]$PnpmStore = '',
    [ValidateSet('Auto', 'Required', 'Skip')]
    [string]$InstallerMode = 'Auto'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot

function Invoke-BuildStep {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Build step failed with exit code ${LASTEXITCODE}: $Program"
    }
}

Push-Location -LiteralPath $projectRoot
try {
    Invoke-BuildStep 'uv' @('run', '--no-project', 'python', 'scripts/release.py', 'check')
    if ($Action -eq 'Check') { return }
    if ($Action -eq 'Runtime') {
        Invoke-BuildStep 'uv' @('run', '--no-project', 'python', 'scripts/release.py', 'prepare', '--output', '.build/runtime', '--clean')
        return
    }
    if ($Action -eq 'Package' -and $ClientCache) {
        $cacheCheck = @'
import sys
from pathlib import Path
sys.path.insert(0, 'scripts')
import release
try:
    release.validate_client_cache(Path(sys.argv[1]))
except (OSError, ValueError) as err:
    print(f'Client cache skipped: {err}')
    sys.exit(1)
'@
        & uv run --no-project python -c $cacheCheck $ClientCache
        if ($LASTEXITCODE -eq 0) {
            Invoke-BuildStep 'uv' @('run', '--no-project', 'python', 'scripts/release.py', 'package', '--client-cache', $ClientCache, '--installer', $InstallerMode.ToLowerInvariant())
            return
        }
        Write-Host "Prebuilt client cache unavailable; building desktop client from source."
    }

    # Verify toolchains declared in .node-version, rust-toolchain.toml, and client/package.json.
    $expectedNode = 'v' + (Get-Content -LiteralPath '.node-version' -Raw).Trim()
    $actualNode = "$(cmd /c 'node --version 2>nul')".Trim()
    if ($LASTEXITCODE -ne 0 -or -not $actualNode) {
        throw "Node.js $expectedNode is required (declared in .node-version)."
    }
    if ($actualNode -ne $expectedNode) {
        if ($Action -eq 'Package') {
            throw "Release builds require Node.js $expectedNode (found $actualNode)."
        }
        Write-Warning "Node.js $actualNode differs from pinned $expectedNode (.node-version); continuing local build."
    }

    # rustup reads rust-toolchain.toml and pnpm reads client/package.json `packageManager`.
    Invoke-BuildStep 'cargo' @('--version')
    if (-not (Get-Command 'pnpm' -ErrorAction SilentlyContinue)) {
        throw "pnpm is required (declared in client/package.json packageManager). Install pnpm or run 'corepack enable pnpm'."
    }
    Push-Location -LiteralPath (Join-Path $projectRoot 'client')
    try {
        $pnpmInstallArgs = @('install', '--frozen-lockfile')
        if ($PnpmStore) {
            $resolvedPnpmStore = if ([System.IO.Path]::IsPathRooted($PnpmStore)) {
                $PnpmStore
            } else {
                Join-Path $projectRoot $PnpmStore
            }
            $pnpmInstallArgs += @('--store-dir', $resolvedPnpmStore)
        }
        Invoke-BuildStep 'pnpm' $pnpmInstallArgs
        Invoke-BuildStep 'pnpm' @('build:app')
        Invoke-BuildStep 'cargo' @('build', '--manifest-path', 'src-tauri/Cargo.toml', '--release', '--locked', '-p', 'obsyc-daemon')
    } finally {
        Pop-Location
    }
    if ($Action -eq 'Package') {
        $packageArgs = @('run', '--no-project', 'python', 'scripts/release.py', 'package', '--installer', $InstallerMode.ToLowerInvariant())
        if ($SaveClientCache) {
            $packageArgs += @('--save-client-cache', $SaveClientCache)
        }
        Invoke-BuildStep 'uv' $packageArgs
    }
} finally {
    Pop-Location
}
