# Antibes WebApp

## Local development

- Develop and test the Django application on the MacBook Pro. Never edit application source code directly on the production Raspberry Pi.
- From the repository root, run `source .venv/bin/activate` before running Django commands.
- Run the tests relevant to your changes locally before deployment.
- Register every new application table in Django Administration when you
  create it. Register its model in the owning app's `admin.py` in the same
  change as the table. Use appropriate model permissions, keep sensitive
  fields private and make system-managed records read-only. Test that
  authorized staff can find the table and unauthorized staff cannot view it.
- Put JavaScript suites directly in `tests/` as `<feature_name>.test.mjs`, for
  example `tests/bridge_remote.test.mjs`. Use lowercase letters and digits with
  single underscores between words. Run `python tools/check_js_tests.py` to
  validate names or add `--run` to run all JavaScript suites. New suites are
  discovered automatically.

## Parallel development

Each agent edits in its own Git worktree. Handle the Git steps for the user.
Keep the main Mac checkout on `master` for reviews, integration and releases.

1. **Start.** Run `./tools/task` in the main checkout to see current work.
   Choose a unique name for a new task. For example, `./tools/task bridge-weather`
   creates `codex/bridge-weather` in `.worktrees/bridge-weather` from committed
   local `master`. Resume your own task in its existing folder.
2. **Work.** Enter the task folder (e.g. `cd .worktrees/bridge-weather`) and check
   `git status --short --branch`. Edit, test and commit only there. Use an unused
   loopback port for previews and leave other agents' servers alone. Each task has
   a blank SQLite database. Clear any inherited `SQLITE_PATH` before running Django
   so it uses the task's `.env`. Use fixtures for private data. Treat the shared
   `.venv` as read-only and use a separate environment for dependency changes.
3. **Hand off.** Test the change, commit only the task's files locally, and report
   the branch, commit, tests and any remaining work. Leave the worktree available
   for review. Never reuse another agent's worktree or make a separate release clone.

## Integration

One agent at a time handles approved merges and releases from the main Mac
checkout. Leave all other tasks in their own worktrees.

- Check the main and selected task folders for uncommitted work. Run
  `git fetch github master` and compare `master` with `github/master`.
  Fast-forward if behind. Report divergence before resolving it.
- Review the approved branch and check for conflicts before merging. For example,
  `git merge-tree --write-tree master codex/bridge-weather` checks the merge
  without changing the checkout. Show conflicting edits before resolving them.
- Merge only the approved task. Run [`./tools/check`](tools/check) on the
  merged commit and record the passing commit hash. It activates `.venv`,
  clears inherited `SQLITE_PATH`, validates and runs every JavaScript suite,
  checks Django and migrations, runs the Django and offline kiosk tests, and
  checks the syntax of `ops/verify-webapp`. Resolve failures on the Mac and
  rerun the checks before cleanup or release.
- After verifying the merge, remove the finished worktree with `git worktree remove`
  and its merged branch with `git branch -d`. Preserve any needed local data first.
  Never force cleanup or force-push. Publish only on the user's explicit request.

## Production

Raspberry Pi 5 (P1) serves [app.antibesln.com](https://app.antibesln.com/).
Systemd owns Gunicorn through [antibes-webapp.service](ops/systemd/antibes-webapp.service).
Use the installed unit and `gunicorn_conf.py`. Never start a second copy in a
shell or tmux. Nginx and the Fleet collector are separate services.
See [production recovery](docs/recovery.md), [display startup](docs/kiosk.md),
[Mac mini and Cloudflare](docs/macmini-recovery.md) and [Fleet services](docs/fleet.md).
The Mac's development tmux sessions remain independent.

For a release, push `master` from the MacBook Pro to GitHub, then pull the same
commit on P1. Both checkouts use the `github` remote.
Pulling Git changes does not install systemd units, display files or fixed SSH
readers. Review those files and their target hosts separately for operations
changes. Preserve private configuration, existing SSH restrictions and secrets.

## Deployment and restart

Deploy or restart the application only when the user explicitly requests it.
Follow the appropriate skill for the full procedure.

- **Deploy new code** using [deploy-raspberry](.agents/skills/deploy-raspberry/SKILL.md).
  Codex determines database impact from the full release diff and P1's migration
  state. If no database work is needed, proceed without a database question.
  Investigate inconclusive checks before continuing.
- **Only when migrations or one-time data changes are needed**, explain their
  impact and obtain explicit approval for that work. A deployment request alone
  does not authorize database changes. Honor approval already given for the same
  release and scope. Immediately before the change, take a verified
  [manual SQLite backup](docs/database_backup.md#manual-backups) outside the
  eight daily backups. Apply only the approved changes and verify the result.
- **Restart the existing application** using [restart-raspberry](.agents/skills/restart-raspberry/SKILL.md).
  Use the code already on P1. Do not pull changes or reboot the Pi.

After either operation, verify that Gunicorn stays running and the website
returns the expected application content. After a deployment, also verify a
representative CSS or JavaScript file. Run `ops/verify-webapp` on P1, with
`--assets` for deployments. A successful Nginx health check alone is insufficient.
