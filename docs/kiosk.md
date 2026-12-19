# Bridge kiosk on pi500 and pi-display

Both displays use Raspberry Pi OS Bookworm with LightDM desktop auto-login,
labwc and Chromium. At desktop login,
[the autostart entry](../ops/kiosk/antibes-kiosk.desktop) starts
[the user service](../ops/kiosk/antibes-kiosk.service). A plain SSH login
alone leaves the kiosk stopped.

[The launcher](../ops/kiosk/start-bridge.sh) checks
[Bridge Enhanced](https://app.antibesln.com/bridge/enhanced/) over HTTPS.
It waits for HTTP 200, the Bridge title and the dashboard script in the page.
Each request has a ten-second limit. After a failed check the next attempt
comes 15 seconds later, so the displays can start before the router, tunnel
or web server. The desktop may be visible while waiting.

Chromium opens full screen with the Wayland app ID `antibes-kiosk` and a
separate, persistent profile in `~/.local/share/antibes-kiosk/`. If Chromium
closes or crashes, systemd retries after ten seconds. A hung tab or an
unavailable data provider can leave the browser running. Use the restart command
below to reload the kiosk if needed. Ordinary **Shut Down** remains available.
After a restart or restored power the Pi must boot into its desktop before
the kiosk can start.

## Pair each display once

The normal Chromium profile retains its windows, pairings and photo shuffle.
The kiosk starts with its own display identity and shuffle. On each new
kiosk, hold the center for three seconds. On the phone, open
[Bridge Remote](https://app.antibesln.com/bridge/enhanced/remote/control/),
choose **Add display** if already paired and enter the code. Name each kiosk
so it is easy to select the correct one. Confirm an arrow tap changes the
visible screen before removing any obsolete pairing. See
[Bridge remote instructions](bridge_enhanced.md#share-bridge-displays-with-multiple-remotes)
for adding other phones. Keep the kiosk profile private and in place on
future updates.

## Operate one display

Run these commands as the desktop user on the chosen Pi, locally or over
SSH. Use `systemctl --user` without sudo.

```sh
systemctl --user status antibes-kiosk.service --no-pager
journalctl --user -b -u antibes-kiosk.service -n 30 --no-pager
systemctl --user show antibes-kiosk.service -p MainPID -p NRestarts -p Result
```

| Goal | Command |
| --- | --- |
| Use the regular desktop until the next login | `systemctl --user stop antibes-kiosk.service` |
| Resume the kiosk | `systemctl --user start antibes-kiosk.service` |
| Relaunch the kiosk | `systemctl --user restart antibes-kiosk.service` |

An active service may still be waiting for Bridge. The [Fleet](fleet.md)
reader checks the service’s main process to distinguish the waiting launcher
from Chromium. The running state alone cannot confirm that a page rendered
or that a monitor has power. Check the journal for
`Opening Bridge Enhanced in Chromium.` and verify that the dashboard fills
the screen. If it keeps waiting, check the public URL from that Pi and
inspect the web server and tunnel. If Chromium keeps exiting, confirm
`systemctl --user show-environment | grep '^WAYLAND_DISPLAY='` identifies the
current labwc display. Keep the service tied to desktop login. It has no
boot-time enable step.

On these labwc 0.8.1 desktops, the Wayland window list can show only
`activated` for a window created full screen. Check the actual screen or
the compositor’s configured window size before diagnosing a failed launch.
Use the `antibes-kiosk` app ID to distinguish the supervised window from
a pre-existing Bridge tab in regular Chromium.

## Install or restore

From a reviewed Mac checkout, run
`python -m unittest discover -s tests -p test_kiosk.py` to exercise the
launcher and installer offline. Transfer only the four tracked files from
`ops/kiosk/` to a fresh private staging directory on each Pi using its
verified SSH connection. No application checkout or credentials are needed
on the displays. Run from the staged directory as the desktop user.

```sh
sh install.sh
desktop-file-validate "$HOME/.config/autostart/antibes-kiosk.desktop"
systemd-analyze --user verify "$HOME/.config/systemd/user/antibes-kiosk.service"
systemctl --user start antibes-kiosk.service
```

[The installer](../ops/kiosk/install.sh) checks for Chromium, curl, the user
systemd manager and conflicting files. It leaves a running kiosk alone.
If a managed file has changed, compare it and save the previous version
before installing the update. Restart the kiosk explicitly after an update.

Desktop auto-login and disabled screen blanking are existing settings on
both Pis. On these Bookworm images, `raspi-config nonint get_blanking`
prints `1` when blanking is disabled. A replacement display also needs a
labwc desktop session with XDG autostart and a working user systemd manager.
Verify the kiosk again after the next planned restart. No reboot is needed
for installation.

## Disable or roll back

To disable automatic startup, stop the kiosk and move its desktop entry
out of the autostart folder. To remove or replace the managed files while
keeping a backup, run the following as the display user.

```sh
set -e
backup=$(mktemp -d "$HOME/antibes-kiosk-backup.XXXXXX")
systemctl --user stop antibes-kiosk.service
mv "$HOME/.config/autostart/antibes-kiosk.desktop" "$backup/"
mv "$HOME/.config/systemd/user/antibes-kiosk.service" "$backup/"
mv "$HOME/.local/lib/antibes-kiosk/start-bridge.sh" "$backup/"
systemctl --user daemon-reload
printf 'Saved kiosk files in %s\n' "$backup"
```

To return to an earlier version, copy its matching `install.sh` into the
backup directory, run it there as the display user and start the service.
The profile remains in place, so existing kiosk pairings can survive reinstalls.
