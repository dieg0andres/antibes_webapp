---
name: deploy-raspberry
description: Deploy approved Antibes master from the MacBook Pro through GitHub to Raspberry Pi 5 (P1). Assess database impact, handle separately approved changes, restart Gunicorn through systemd and verify the site and assets.
---

# Deploy Antibes to P1

A release requires an explicit request to publish and deploy. Follow
[AGENTS.md](../../../AGENTS.md) for local worktrees, integration and tests.
For a restart of existing code use [restart-raspberry](../restart-raspberry/SKILL.md).

## 1. Confirm scope

Determine database impact yourself. Never ask the user to classify a release
or confirm that no migration is needed. A deployment request alone does not
authorize database changes. Coordinate with other agents to avoid overlapping
merges, releases or restarts.

Check the approved diff for operational changes. A Git pull alone never
installs systemd files, kiosk launchers, SSH readers or private configuration.
Plan any such work separately with the user. Leave Nginx, desktops and the
Mac tunnel running during normal deployments.

Decide Fleet's scope from the full diff between P1 and the tested commit.
Gunicorn and the [Fleet collector](../../../docs/fleet.md#production-collector-on-p1)
share a virtual environment but run as independent systemd services.

- For web-only changes to Bridge, mytodoist or the Fleet dashboard, restart
  Gunicorn only. Leave the collector running.
- If the release changes collector code or a dependency the collector uses,
  plan to restart both services. Confirm the Fleet restart is explicitly
  authorized before publishing. Honor approval already given for this scope.
- For a roster-only change, skip the web release and follow step 6 for the
  authorized Fleet restart. Handle installed reader updates separately as
  described in the Fleet guide.

## 2. Check both repositories and the running site

Run on the MacBook Pro from the main checkout after approved integration.

```bash
cd /Users/diegogalindo/my_stuff/01_Projects/antibes_webapp
git status --short --branch
git remote get-url github
git ls-files --error-unmatch requirements.txt fleet_agent/requirements.txt
git rev-parse HEAD
```

Require a passing [`./tools/check`](../../../tools/check) on the exact release
commit before publishing. Reuse a successful integration run for that same
commit. Otherwise run `./tools/check` now. If the commit changes, verify the
new commit again. See [validation](../../../docs/recovery.md#validation) for
individual checks.

Record the verified commit. Both machines must be on clean `master` with
the `github` remote pointing to `dieg0andres/antibes_webapp` over HTTPS or
SSH. Inspect staged, unstaged and untracked files. Stop on a mismatch,
divergence, unrelated changes or failed tests. Never auto-stash, discard
changes, switch branches, force-push or silently change remotes.

Use the existing passwordless SSH connection
`ssh diegogalindo@pi5_1.antibesln.com` or the established P1 terminal.
If needed use a verified Tailscale route with the existing host key. Do
not bypass verification or change authentication. On P1 run the following.

```bash
cd /home/diegogalindo/my_stuff/01_Projects/antibes_webapp
git status --short --branch
git remote get-url github
git rev-parse HEAD
systemctl show antibes-webapp -p LoadState -p UnitFileState -p User -p WorkingDirectory \
  -p ExecStart -p ActiveState -p MainPID -p NRestarts
ps -C gunicorn -o pid,ppid,args
ss -ltnp 'sport = :8000'
mountpoint /mnt/data
test -s /mnt/data/sqlite/db.sqlite3
systemctl is-active nginx
ps -C nginx -o user,args
```

Record the starting commit. Verify a single systemd-managed master and
its workers, expected application user, virtual environment, working
directory and `gunicorn_conf.py`. Compare with the [tracked unit](../../../ops/systemd/antibes-webapp.service).
If another supervisor still owns the port, never start a second instance.
See [one-time conversion](../../../docs/recovery.md) for that specific case.
Confirm the Nginx workers run as `www-data` and serve `/static/` from the
checkout's `staticfiles/`. Establish the actual expected content
of the root, Bridge and a representative JavaScript file using bounded HTTPS
requests. Run `ops/verify-webapp --assets` if already installed. Resolve an
unavailable baseline or uncertain target with the user before a release.

### Assess database impact before publishing

On the Mac, review the full diff from P1's starting commit to the tested
commit. Inspect models, migration operations and dependencies, custom SQL,
data conversions, imports and backfills. Resolve missing or conflicting
migrations on the Mac and retest. Never generate migrations on P1.

On P1, verify the project's `.env` selects the expected mounted database,
then inspect the current checkout's migration history.

```bash
source .venv/bin/activate
unset SQLITE_PATH
python manage.py showmigrations --list
```

Compare that history with the release's migrations, including replacements.
The Mac dry run detects model changes missing migration files. Only P1's
history tells you which migrations it has applied. Count one-time data work
separately from ordinary application writes.

- **No database work** — continue without asking for database approval.
- **Database work required** — explain the specific migrations or data
  operations, affected records, potential loss, downtime and recovery plan.
  Include any need to pause writers. Wait for explicit approval before
  publishing. Do not ask again for the same release and approved scope.
- **Inconclusive or failed checks** — investigate and stop if unresolved.
  Report the blocker. Approval cannot substitute for a successful assessment.

## 3. Publish and update

On the Mac confirm the same clean, tested commit on master, then publish and verify the remote hash.

```bash
git push github master
git ls-remote github refs/heads/master
```

The remote hash must equal the tested commit. Before a pull, reconfirm the
production branch, commit, clean tree, correct remote and published hash.
If the update is incompatible with running code, follow the approved
maintenance plan. Pause affected writers through systemd before the pull
and record which services to resume. Fleet writes independently of Gunicorn.

On P1 in the verified production directory use the repository's configured
pull behavior.

```bash
git pull github master
git rev-parse HEAD
git status --short --branch
```

Check each command and stop on failure. Verify the clean checkout matches
the intended commit and has `requirements.txt`, `fleet_agent/requirements.txt`,
`manage.py`, `.venv/bin/activate`, `gunicorn_conf.py` and `ops/verify-webapp`.
Do not resolve unexpected conflicts during a deployment.

## 4. Prepare the new release

Keep the existing process running while preparing compatible updates.
Use one shell in the P1 checkout. In each new shell activate the environment
and unset inherited `SQLITE_PATH` so Django and the backup use P1's `.env`.

```bash
cd /home/diegogalindo/my_stuff/01_Projects/antibes_webapp
source .venv/bin/activate
unset SQLITE_PATH
command -v python
command -v gunicorn
```

Both executables must belong to this checkout's virtual environment. Check
each step for a successful exit before continuing.

```bash
python -m pip install -r requirements.txt -r fleet_agent/requirements.txt
python manage.py migrate --plan
```

### Match the actual plan to the assessment

Read the plan even when the command succeeds. If it differs from the
assessment, stop before any database write or restart. Resolve unrelated
pending migrations separately. If the release needs additional work,
explain it and wait for approval of the changed scope. Rerun the plan
after resolving any discrepancy and proceed only when the full plan matches.

With an empty plan and no one-time data changes, go directly to **Finish
preparation** without asking, taking a manual backup or writing to SQLite.

### Apply only explicitly approved database work

1. Confirm the exact commit, database, approved operations and writer state.
   Immediately before the change, take a
   [manual SQLite backup](../../../docs/database_backup.md#manual-backups).
   Run `.venv/bin/python -B tools/backup_database.py manual` and require a
   successful exit and a verified snapshot path. Record the path. Stop on
   failure, even if a daily backup exists.
2. Run `python manage.py migrate --noinput` only for a nonempty plan whose
   entire contents are approved. Perform any approved one-time data work in
   the agreed order. Skip the migration command for data-only changes.
3. Verify the intended schema and data effects, SQLite integrity and foreign
   keys. On failure stop, report any partial changes and the backup path,
   and leave recovery to a separately approved decision.

### Finish preparation for every release

Note new static paths in the full release diff. Compare
`find "$PWD/staticfiles" -type d` before and after collection to catch
directories added by packages. Keep the new paths for the public checks.

```bash
python manage.py migrate --check &&
python manage.py collectstatic --noinput &&
bash .agents/skills/deploy-raspberry/scripts/check_static_access &&
gunicorn --check-config -c gunicorn_conf.py config.wsgi:application
```

Run the [read-only access check](scripts/check_static_access) from the P1
checkout even on retries. It lists paths as the deploy user and tests
directory traversal and file reads as `www-data` using absolute paths.
With a `0077` umask, a new directory can be `0700` even when its files are
`0644`. Nginx then returns HTTP 403 while older assets still work.

If access fails, hold the restart. Use `namei -l` to locate the first
blocked parent and compare `getfacl` with a working sibling. For a new
owner-only directory under `staticfiles/` that needs the same traversal
access as its sibling, match P1's existing ACL with
`setfacl -m u:www-data:--x -- "$dir"`, where `dir` is that exact directory.
Check each blocked parent separately. Never follow symlinks, apply recursive
permission changes, change the umask or touch source or private paths.
Investigate other failures separately. Rerun the access and Gunicorn
configuration checks and require both to pass before restarting.

Stop before restarting if any migration remains pending or any check fails.
Do not upgrade pip, recreate the environment, clear static files or make
unrequested version changes. Config validation exits without starting a
listener. If any step fails, report partial changes and check the old
service. Never assume the previous release is intact after a pull.

## 5. Restart Gunicorn and verify the website

Reconfirm the intended supervisor and expected listener. If maintenance
stopped the web app, confirm the port is free. Systemd starts
the foreground master with its own configured executable and working
directory. It handles graceful shutdown. Do not run a second copy manually.

```bash
sudo -n systemctl restart antibes-webapp.service
ops/verify-webapp --assets
systemctl show antibes-webapp -p ActiveState -p SubState -p MainPID -p NRestarts
```

Check exit status after each step. The [verification script](../../../ops/verify-webapp)
checks for a stable master with workers, the Unlock Antibes page, Bridge
Enhanced and representative JavaScript during the first 30 seconds.
Verify release-specific content separately, including access restrictions,
changed assets and any affected database features.

Use a bounded HTTPS GET under `https://app.antibesln.com/static/` for
at least one asset beneath each new or repaired static directory.
Require HTTP 200, the expected content type and bytes matching the collected
file. A Bridge JavaScript check alone misses failures in other folders.
Resolve failures before reporting the release as successful.

P1 automatically verifies the new web commit in the background and records
the successful deployment. Confirm the result on P1 from the release
checkout with its environment active. This command only reads the record.

```bash
python manage.py check_mytodoist_deployment --wait 30
```

Confirm the printed commit and Houston time. A new Git commit counts even
when the My Todoist interface files are unchanged. If still pending, inspect
the web service journal for the automatic check and retry the read-only
command after the background retries. Never set the time by hand or restart
just to change it. Report a missing timestamp separately from web health.
Resume any paused services according to the maintenance plan, using step 6
for Fleet.

## 6. Restart or resume Fleet only when authorized

Skip this step for an unaffected collector. If maintenance paused Fleet,
resume it with `sudo -n systemctl start antibes-fleet.service`. Otherwise,
for an explicitly authorized restart, run
`sudo -n systemctl restart antibes-fleet.service`. Never run both commands.

After the command succeeds, record P1's `date +%s` once. From the P1 checkout,
repeat this read-only check every five seconds for up to 120 seconds.

```bash
source .venv/bin/activate && unset SQLITE_PATH &&
systemctl is-active antibes-fleet.service &&
python manage.py shell -v 0 -c '
from fleet.configuration import configuration
from fleet.models import Machine
local = configuration()["local"]
stamp = Machine.objects.filter(pk=local).values_list("latest_at", flat=True).first()
print(int(stamp.timestamp()) if stamp else "pending")
'
```

Pass only when the unit is active and P1's local sample timestamp is greater
than the recorded time. Keep polling for `pending` or a timestamp at or before
that time. Ignore other machines' readings. On command failure or timeout,
report Fleet verification as failed separately from website status. Do not
launch another collector or repeat the restart.

## Failure and handoff

Stop at a failed prerequisite or deployment step. If the connection drops,
reconnect and inspect the checkout, migration history, data changes,
dependencies, static files and services before taking action again.
Do not blindly retry or roll back. Check
`sudo -n journalctl -u antibes-webapp -n 50 --no-pager` locally as needed.
Keep credentials, cookies and private log data out of reports.

Report the Mac, GitHub and P1 commits, database assessment, any verified
backup path and changes applied, dependency and static collection results,
Nginx access checks and any ACL changes, restart, app and asset checks,
operational updates and remaining work.
Report whether Fleet was left running, restarted or resumed, the local
sample verification result when applicable, and any services still paused.
Distinguish process availability from public website availability.
A healthy Nginx endpoint alone cannot verify Django.
