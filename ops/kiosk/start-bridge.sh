#!/bin/sh
# Started by the logged-in user's antibes-kiosk.service.
set -eu

url=https://app.antibesln.com/bridge/enhanced/
profile="$HOME/.local/share/antibes-kiosk"

# A successful HTTP response may still be a sign-in or intermediary page.
# Ignore curlrc so it cannot turn on redirects or disable TLS verification.
bridge_ready() {
    response=$(curl --disable --silent --fail --connect-timeout 5 --max-time 10 \
        --max-filesize 262144 --write-out '\n%{http_code}' "$url") || return 1
    case "$response" in
        *'<title>Bridge Enhanced</title>'*'/static/main/js/bridge_enhanced.js'*'
200') return 0 ;;
        *) return 1 ;;
    esac
}

echo "Waiting for Bridge Enhanced."
until bridge_ready; do
    sleep 15
done

# Isolate the kiosk from normal Chromium windows and persist device pairing.
echo "Opening Bridge Enhanced in Chromium."
exec chromium --ozone-platform=wayland --kiosk --class=antibes-kiosk \
    --no-first-run --no-default-browser-check --hide-crash-restore-bubble \
    --disable-background-mode --user-data-dir="$profile" "$url"
