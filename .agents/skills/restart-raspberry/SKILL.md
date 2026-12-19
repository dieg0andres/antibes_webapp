---
name: restart-raspberry
description: Start or restart the existing Antibes Gunicorn service on Raspberry Pi 5 (P1) through systemd, then verify the running process and public website. Use only for an authorized application restart or recovery.
---

# Restart the existing application on P1

Use this procedure for a requested application start or restart. For a code
release use [deploy-raspberry](../deploy-raspberry/SKILL.md). A review or edit
of this skill alone never authorizes a restart. Leave the OS, Git checkout,
database, static files, Nginx, tunnel and other services alone.

## Inspect before acting

Connect with the existing passwordless SSH login
`ssh diegogalindo@pi5_1.antibesln.com` or the established P1 terminal.
If the tunnel is unavailable, use the existing verified Tailscale SSH route
with the same host key. Never bypass key checks or change authentication.
Report unexpected credentials or a failed connection before proceeding.

Run on P1 as the application user. Keep the working directory and environment
in the same shell for Python commands.

```bash
cd /home/diegogalindo/my_stuff/01_Projects/antibes_webapp
systemctl show antibes-webapp -p LoadState -p ActiveState -p SubState -p User \
  -p MainPID -p WorkingDirectory -p ExecStart -p NRestarts -p UnitFileState
systemctl is-active nginx
ps -C gunicorn -o pid,ppid,args
ss -ltnp 'sport = :8000'
mountpoint /mnt/data
test -s /mnt/data/sqlite/db.sqlite3
source .venv/bin/activate
command -v python
command -v gunicorn
gunicorn --check-config -c gunicorn_conf.py config.wsgi:application
```

Check each result. A stopped service can have no Gunicorn processes or listener.
The unit should be loaded and enabled, run as `diegogalindo`, use this
directory and its `.venv/bin/gunicorn` with `-c gunicorn_conf.py config.wsgi:application`.
Compare with the [tracked unit](../../../ops/systemd/antibes-webapp.service).
Match any listener to that master and its workers. A missing unit, unexpected
listener, different supervisor, missing disk, invalid configuration or broken
environment needs diagnosis. Do not create a competing process, install
dependencies, edit the checkout, or terminate an unrelated process.
See [recovery](../../../docs/recovery.md) for the one-time installation.

Check the public site with bounded requests before restarting if possible.
Expect the Unlock Antibes form at the root and Bridge Enhanced at
`/bridge/enhanced/`. An existing outage can be the reason for recovery.
If the local app is healthy but the site is unreachable, check the Mac mini
connector separately and explain the distinction.

## Restart and verify

After confirming scope and identity, issue one command. A restart also
starts an inactive unit.

```bash
sudo -n systemctl restart antibes-webapp.service
```

Check the exit status. Systemd owns the foreground master, signals it for a
graceful shutdown, and launches the configured virtual environment. A shell
activation does not change systemd's environment. Do not launch Gunicorn
manually or reboot P1.

Run the [bounded check](../../../ops/verify-webapp) immediately after startup.

```bash
ops/verify-webapp
systemctl show antibes-webapp -p ActiveState -p SubState -p MainPID -p NRestarts
```

Require a stable master with workers and expected content at
[Antibes](https://app.antibesln.com/) and [Bridge](https://app.antibesln.com/bridge/enhanced/).
The check retries for about 30 seconds. An active unit alone cannot verify
the website. If verification fails, inspect `sudo -n journalctl -u antibes-webapp
-n 50 --no-pager` locally and check Nginx and the Mac tunnel. Redact private
data and credentials before reporting errors. If SSH drops, inspect state
after reconnection before deciding whether to retry.

Report the requested operation, service status, master change and workers,
public checks, and any unresolved issue. Stop at failed prerequisites and
state what changed and whether the application is available.
