#!/bin/bash
set -eu
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
app=$1 version=$2 digest=$3 dmg=$4 parent=$5
kill -0 "$parent" || exit 1
stage=$(mktemp -d "$(dirname "$app")/.Obsyc.XXXXXXXX")
mounted=no
detach() {
    local attempt
    for attempt in 1 2 3; do
        if hdiutil detach "$stage/image"; then mounted=no; return 0; fi
        sleep 1
    done
    hdiutil detach -force "$stage/image" || return 1
    mounted=no
}
cleanup() {
    if [[ $mounted == yes ]]; then detach || return 1; fi
    if [[ ! -e "$stage/previous.app" ]]; then rm -rf "$stage"; fi
}
trap cleanup EXIT
cd "$stage"
actual=$(shasum -a 256 < "$dmg")
[[ ${actual%% *} == "$digest" ]] || { echo "DMG checksum mismatch" >&2; exit 1; }
mkdir image
hdiutil attach -readonly -nobrowse -mountpoint "$stage/image" "$dmg" </dev/null
mounted=yes
ditto image/Obsyc.app next.app
detach
codesign --verify --deep --strict next.app
[[ $(plutil -extract CFBundleIdentifier raw next.app/Contents/Info.plist) == org.obsyc.desktop ]]
[[ $(plutil -extract version raw next.app/Contents/Resources/runtime/interface.json) == "$version" ]]
[[ -x next.app/Contents/MacOS/Obsyc ]]
# Never arm an installer orphaned during verification or staging.
kill -0 "$parent" || exit 1
alert() {
    osascript -e 'on run argv' -e 'display alert "Obsyc update failed" message (item 1 of argv)' -e 'end run' "$1" || true
}
(
    trap '' HUP
    trap cleanup EXIT
    for ((i=0; i<300; i++)); do
        kill -0 "$parent" 2>/dev/null || break
        sleep 0.1
    done
    if kill -0 "$parent" 2>/dev/null; then exit 1; fi
    if ps -axo comm= | grep -Fxq "$app/Contents/MacOS/Obsyc"; then exit 1; fi
    if ! mv "$app" previous.app; then
        open -n "$app" || true
        alert "Cannot move the old app. Check App Management permissions."
        exit 1
    fi
    if mv next.app "$app"; then
        if open -n "$app"; then rm -rf previous.app; exit 0; fi
        if ! mv "$app" next.app; then
            alert "Cannot remove the failed update. Backup: $stage/previous.app"
            exit 1
        fi
    fi
    if ! mv previous.app "$app"; then
        alert "Restore the backup manually from $stage/previous.app"
        exit 1
    fi
    open -n "$app" || true
    alert "Previous version restored."
) </dev/null >/dev/null 2>&1 &
trap - EXIT
