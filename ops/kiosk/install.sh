#!/bin/sh
# Run as the Raspberry Pi desktop user. The next desktop login starts Bridge.
set -eu
umask 077
cd "$(dirname "$0")"

if [ "$(id -u)" -eq 0 ]; then
    echo "Run as the display user without sudo." >&2
    exit 1
fi
for binary in chromium curl systemctl; do
    command -v "$binary" >/dev/null || { echo "Missing $binary." >&2; exit 1; }
done
systemctl --user show-environment >/dev/null

launcher="$HOME/.local/lib/antibes-kiosk/start-bridge.sh"
service="$HOME/.config/systemd/user/antibes-kiosk.service"
desktop="$HOME/.config/autostart/antibes-kiosk.desktop"

# Check every destination before installing anything. Leave local edits intact.
for target in "$launcher" "$service" "$desktop"; do
    if [ ! -L "$target" ]; then
        [ -e "$target" ] || continue
        if [ -f "$target" ] && cmp -s "${target##*/}" "$target"; then
            continue
        fi
    fi
    echo "Review the existing $target before installing." >&2
    exit 1
done

mkdir -p "${launcher%/*}" "${service%/*}" "${desktop%/*}"
install -m 0700 start-bridge.sh "$launcher"
install -m 0600 antibes-kiosk.service "$service"
systemctl --user daemon-reload
install -m 0600 antibes-kiosk.desktop "$desktop"
echo "Installed for the next desktop login. To start now, run systemctl --user start antibes-kiosk.service"
