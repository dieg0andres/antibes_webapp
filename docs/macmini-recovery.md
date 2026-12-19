# Mac mini recovery

The Mac mini runs the **only Cloudflare connector** for Antibes. It forwards
`app.antibesln.com` to Nginx on P1. P1 can start the app independently,
but the public site and the Bridge displays still depend on this Mac.
See [Fleet recovery](recovery.md) for the other machines.

## After a power outage

On macOS 15.6, we verified automatic power recovery is on, FileVault is
off and macOS reports automatic login for Diego Galindo (`diegogalindo`).
The Mac should return to that administrator desktop after power is restored
if it was running when power failed. Choosing Shut Down still leaves it off.
These checks confirmed the settings. A cold boot has yet to be tested.

The system [LaunchDaemon](https://developers.cloudflare.com/tunnel/features/locally-managed-tunnels/as-a-service/macos/)
`com.cloudflare.cloudflared` starts the connector when macOS boots, even at
the login window. It restarts after an unsuccessful exit. A clean exit can
leave it stopped. Once the network, tunnel and P1 recover, the displays
retry [Bridge Enhanced](https://app.antibesln.com/bridge/enhanced/).

## Desktop login and security

[Turning off FileVault](https://support.apple.com/guide/security/volume-encryption-with-filevault-sec4c6dc1b6e/1/web/1)
removes password protection for the disk key at startup. The separate automatic login setting
gives anyone who can restart this Mac access to Diego Galindo's administrator
desktop. Apple [warns against automatic administrator login](https://support.apple.com/guide/mac-help/a-login-window-start-mac-mchlp1158/mac).
The tunnel itself requires only that macOS finish booting.

If these settings need to be restored, use the Mac mini directly or its
existing Screen Sharing session. Enter passwords only in macOS prompts.
Keep passwords and recovery keys out of scripts and chat.

1. Open **Apple menu → System Settings → Privacy & Security → FileVault**.
   [Turn off FileVault](https://support.apple.com/guide/mac-help/turn-off-filevault-on-mac-mchlp2560/mac),
   authorize the change and confirm **Turn Off Encryption** if prompted.
   Wait until the pane says FileVault is off.
2. Open **System Settings → Users & Groups → Automatically log in as**.
   Select **Diego Galindo** and enter the account password. If unavailable,
   check [Apple's restrictions](https://support.apple.com/en-us/102316).
   Leave the lock-screen password policy in place.
3. Reopen both panes. Verify FileVault is off and the selected account is
   Diego Galindo. At the next planned restart, check that the desktop opens
   without credential entry and that Bridge returns.

To undo, set **Automatically log in as** to **Off**, then turn FileVault on
and secure the recovery method. Verify both panes again. Expect the
FileVault prompt on the next cold boot.

## Read-only checks on the Mac mini

Use a local terminal or a verified SSH connection over Tailscale. Cloudflare
SSH to this Mac depends on the same connector. Expect `autorestart 1`,
`sleep 0`, `FileVault is Off.` and `Automatic login user: diegogalindo`.
Check that the job is running with a numeric PID. The final two commands
should print `true` and `false`, respectively.

```sh
/usr/bin/pmset -g custom | /usr/bin/awk '$1 == "sleep" || $1 == "autorestart"'
/usr/bin/fdesetup status
/usr/sbin/sysadminctl -autologin status
/bin/launchctl print system/com.cloudflare.cloudflared |
  /usr/bin/awk '$1=="state" || $1=="pid" {print $1,$3}'
plist=/Library/LaunchDaemons/com.cloudflare.cloudflared.plist
/usr/bin/plutil -extract RunAtLoad raw -o - "$plist"
/usr/bin/plutil -extract KeepAlive.SuccessfulExit raw -o - "$plist"
```

Fleet checks the process. Verify the connector's readiness and public
application separately. Expect HTTP 200 and the Bridge Enhanced title.

```sh
/usr/bin/curl --disable --noproxy '*' --max-time 5 -fsS -o /dev/null -w 'HTTP %{http_code}\n' \
  http://127.0.0.1:20241/ready
/usr/bin/curl --disable --max-time 10 -fsS https://app.antibesln.com/bridge/enhanced/ |
  /usr/bin/grep -F '<title>Bridge Enhanced</title>'
```

The [metrics port](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/monitor-tunnels/metrics/)
can change after startup. If the first check cannot connect, confirm the
assigned loopback port in the startup log locally. A ready connector can
still have an unreachable origin. If the title check fails, check Nginx,
Gunicorn and the [trusted proxy address](private_access.md) on P1.

## Recovery and rollback

If the macOS job is loaded but stopped, an authorized administrator can
start it with `sudo launchctl kickstart system/com.cloudflare.cloudflared`.
Repeat both checks. If the process is running but unready, verify network
connectivity and Cloudflare connector status before considering a restart.
Keep independent access open during maintenance.

The tunnel, DNS and system plist were left in place. The Mac-side
monitoring change only updates the [Fleet reader](fleet.md). To
roll back that change, restore the previous verified reader at
`~/.local/share/antibes-fleet/read.py` as the same owner with mode 0600.
The pre-monitoring copy is `read.py.before-services-766e34e1` in the same
directory. Replace the active file atomically and reconnect the collector
for the change to take effect. Leave the forced SSH command and tunnel
running.

Keep one system job. The shared tunnel also handles Home Assistant and
SSH. Its Mac SSH route uses `localhost:22` and its P1 management route
requires a local CA file. A [replica](https://developers.cloudflare.com/tunnel/configuration/)
could receive any of those routes on the wrong machine. Do not copy the
shared configuration to P1 or add a second job at login.

The system plist and unfiltered launcher output can contain tunnel
credentials. Keep raw process arguments, plists, logs and the
[account certificate](https://developers.cloudflare.com/tunnel/features/locally-managed-tunnels/tunnel-permissions/)
out of tickets, terminal transcripts and source control.
