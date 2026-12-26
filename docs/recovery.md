# Fleet startup and recovery

A restart or return of power should bring the three Pis back into service.
Choosing Shut Down leaves a machine off while power remains connected.
No job intercepts shutdown. A stopped operating system cannot run a script.
The services below also handle process exits while the machines are on.

| Machine | Startup and recovery | How to check |
| --- | --- | --- |
| pi5_1 (P1) | Systemd runs Gunicorn, Nginx and the independent Fleet collector at boot | `ops/verify-webapp --assets` and `systemctl status` on P1 |
| Mac mini | macOS power recovery and one system Cloudflare connector | [Mac settings, login and tunnel](macmini-recovery.md) |
| pi500 and pi-display | Desktop auto-login, XDG autostart, user service and dedicated full-screen Chromium | [Kiosk checks and phone pairing](kiosk.md) |

**One tunnel serves the site.** Both displays use
[Bridge Enhanced](https://app.antibesln.com/bridge/enhanced/). The Mac mini,
router, internet, P1, data disk and Nginx all need to be available.
The Mac has power recovery enabled, FileVault off and automatic login
configured for Diego Galindo. Its Cloudflare system daemon starts
independently of desktop login. Re-enabling FileVault can require someone
to unlock the Mac after a power outage. See the Mac guide for the access
implications and how to reverse these settings.

## P1 operations

Run as `diegogalindo` from `/home/diegogalindo/my_stuff/01_Projects/antibes_webapp`.
Use the established P1 terminal or verified SSH. If Cloudflare is down,
use the existing Tailscale connection and pinned host key. Avoid changing
host verification or network settings during diagnosis.

```bash
systemctl is-enabled antibes-webapp nginx antibes-fleet
systemctl is-active antibes-webapp nginx antibes-fleet
systemctl show antibes-webapp -p MainPID -p ActiveState -p SubState -p NRestarts
findmnt --mountpoint /mnt/data
ss -ltnp 'sport = :8000'
ops/verify-webapp --assets
```

The [Gunicorn service](../ops/systemd/antibes-webapp.service) uses the
project's virtual environment, working directory and [Gunicorn configuration](../gunicorn_conf.py).
Django loads the existing private `.env` itself. The unit waits for network
startup and the disk mount, verifies a nonempty database and runs the
foreground master with three workers. Its PID file is in a private temporary
directory. Check `MainPID` through systemd. The master restarts ten seconds
after an exit. A systemd stop or normal shutdown suppresses automatic restart.
On a manual restart, systemd signals the master first and allows workers to
finish. Do not use HUP for a code release because the app is preloaded.

Nginx has a [restart policy](../ops/systemd/nginx-recovery.conf) that retries
failures after 15 seconds, including an early bind failure before the LAN
address is ready. Its proxy configuration and the trusted Mac source address
are described in [private access](private_access.md). Fleet samples service
states independently. See [Fleet](fleet.md) for the monitoring limits.

Check background jobs separately when troubleshooting a working site.
[My Todoist reminders](web_push.md) use `antibes-reminders.service` and
[Fleet alerts](fleet.md#notifications-and-incidents) use `antibes-fleet-alerts.service`.
Check `systemctl list-timers --all` for [attachment cleanup](mytodoist.md#pictures-and-files-in-a-task)
and [SQLite backups](database_backup.md). MyFinance reads SQLite directly
and needs no spreadsheet refresh job.

| Symptom | Check first |
| --- | --- |
| Both displays are waiting | Open Bridge from a phone. Verify power and networking, then the Mac's boot state and tunnel. |
| Nginx answers but the app fails | Check `systemctl status antibes-webapp`, database mount and Gunicorn logs. The Nginx health URL alone cannot confirm Django. |
| Disk missing or database check failing | Restore the correct volume before starting the service. Never create a replacement SQLite database on the boot disk. A failed mount dependency can require a manual service start when the disk returns. |
| App works but readings are old | Check `antibes-fleet`, Tailscale and the fixed desktop readers. |
| Only one display is stuck | Check that display's desktop login, kiosk process and network. A browser process can be running with a stalled page. |

For diagnosis, inspect recent logs locally with
`sudo -n journalctl -u antibes-webapp -n 50 --no-pager` or follow them with
`sudo -n journalctl -fu antibes-webapp`. Redact private details. To restart
the app with explicit permission follow [restart-raspberry](../.agents/skills/restart-raspberry/SKILL.md).
Use [deploy-raspberry](../.agents/skills/deploy-raspberry/SKILL.md) for releases.
An ordinary release leaves installed OS files untouched.

### Automatic deployment time

P1 uses the same startup path for manual and skill-driven web releases.
Gunicorn captures the Git commit at master startup. Its first worker checks
the release in the background so the site can serve requests even if the
tunnel is down. No additional unit, timer or Git hook is required.

The checker requires a clean checkout, the same systemd master and Git
commit throughout, current migrations, collected My Todoist files and
Bridge JavaScript, and a successful `ops/verify-webapp --assets` check.
After success it atomically replaces `.mytodoist-deployment.json` with
the commit, app file version and completion time. A Git pull alone, a
health check, a worker recycle or a restart of the same verified release
does not move the time. The first verified deployment with this feature
upgrades the older record that lacked a commit.

To confirm the time on P1, use the following read-only check.

```bash
source .venv/bin/activate
unset SQLITE_PATH
python manage.py check_mytodoist_deployment --wait 30
```

If a check fails, the worker retries after 5 seconds and then 15 seconds.
Changing the master or checkout cancels the check. A failed deployment
leaves the previous record intact. Inspect the web service journal and
resolve the failed prerequisite before retrying the release.

## Installing or restoring the P1 service

These steps apply to a separately approved first installation or repair.
Compare any existing units and back them up before replacing files. Validate
the application directory, Python runtime, disk, listener and current site
first. Never install a second supervisor for the same process.

```bash
source .venv/bin/activate
mountpoint /mnt/data
test -s /mnt/data/sqlite/db.sqlite3
gunicorn --check-config -c gunicorn_conf.py config.wsgi:application
systemd-analyze verify ops/systemd/antibes-webapp.service
sudo -n nginx -t
sudo -n install -m 0644 ops/systemd/antibes-webapp.service /etc/systemd/system/
sudo -n install -D -m 0644 ops/systemd/nginx-recovery.conf /etc/systemd/system/nginx.service.d/antibes-recovery.conf
sudo -n systemctl daemon-reload
sudo -n systemd-analyze verify antibes-webapp.service nginx.service
sudo -n systemctl enable antibes-webapp.service
```

Check each result before continuing. Enabling sets the boot policy. It
does not start another listener. For a one-time conversion from the former
`webapp` tmux session, locate the exact foreground process, its parent,
working directory, stable pane ID and listening port. Finish preparing the
release before sending Ctrl+C to that verified pane only. Wait up to
30 seconds for the original master and workers to exit, the prompt to return
and the socket to clear. Preserve the old shell. Stop on ambiguity or timeout.
On a replacement host without an existing listener, skip that handoff.

```bash
sudo -n systemctl start antibes-webapp.service
ops/verify-webapp --assets
```

If startup fails, inspect the journal, unit and mount. An authorized rollback
must first stop and disable the new supervisor, confirm no remaining listener
or restart job, then restore the previous verified configuration. Never leave
two supervisors running. A unit rollback does not undo code or data changes.
To undo only the Nginx restart policy, move its drop-in to a backup outside
the unit directory, reload systemd and verify the effective `Restart` setting.

## Validation

Run the full checks from the Mac checkout using test fixtures only.

```bash
./tools/check
```

The command activates the checkout's Python environment, clears inherited
`SQLITE_PATH` and stops on the first failing step. It checks the web verification
script's syntax locally without contacting P1.

JavaScript suites belong directly in `tests/` with names such as
`tests/bridge_remote.test.mjs`. Use lowercase words and digits separated by
single underscores. Discovery includes tracked and new non-ignored files in
this checkout. It reports invalid paths, misplaced Node tests and an empty
suite list before running Node.

For focused troubleshooting, run the relevant commands individually.

```bash
source .venv/bin/activate
unset SQLITE_PATH
python tools/check_js_tests.py --run
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test
python -m unittest discover -s tests -p test_kiosk.py
bash -n ops/verify-webapp
```

For a planned reboot exercise, arrange Mac access in advance. Verify P1 and
its disk first, the Mac tunnel and actual login state next, then one display
at a time. Confirm the public site, an asset, current Fleet readings and
phone control. A simulated process exit cannot prove cold-boot behavior.
Do not cut power to running storage as a test.
