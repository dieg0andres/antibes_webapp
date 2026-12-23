# MyFinance statement worker

An upload leaves a job in SQLite. You can close the browser and return to the
review later. One background process reads statements for all accounts and
prepares drafts. Only your explicit approval in MyFinance writes purchases
to the ledger.

## Processing and recovery

The web app and the worker share the checkout, private configuration, SQLite
database and `data_store/finance_imports/`. Gunicorn returns after accepting
the upload. The worker checks SQLite every three seconds when idle and claims
one job at a time. A private file lock prevents a second worker in the same
directory. The lock is released automatically on exit. Leave the lock file in
place, including during a restart.

The worker performs the two paid Astra reads outside a SQLite write
transaction. For PDFs it sends the original document. For credit card and
checking CSVs it sends the table cells and record numbers, then checks both
answers against those cells. It also checks any checking account summary
and running balances. It stores verified entries before asking for categories. A
review waiting for an account choice can wait indefinitely without holding
up other work. Original PDFs and CSVs expire after seven days without review activity.
The worker checks for expired files on startup and hourly. Draft rows survive
expiry. Completion and discard remove the private original.

If the process exits, systemd starts it again after 20 seconds. A job still
in the queue can run normally. After 15 minutes without progress a read in
flight becomes a failed attempt on a subsequent poll. Only **Retry with
Astra** starts another paid read, if the original is still available.
An interrupted categorization opens the review with completed suggestions.
An in-flight request can still incur a charge even if processing is stopped.

## Prepare for an approved release

The [systemd unit](../ops/systemd/antibes-finance-imports.service) is a
separate installation on P1. A Git pull or Gunicorn restart alone leaves
the worker unchanged. Use the [deployment procedure](../.agents/skills/deploy-raspberry/SKILL.md)
for the web application, migration approval, verified backup and checks.
Include the worker and its restart in the release plan. For later updates,
wait for the queue and active work to drain before stopping the existing
worker, especially before an incompatible schema change. Check in-flight
work before stopping the web app or taking the final backup.

Run from the production checkout as the web app user after release approval.
Check that the external drive is mounted and that the private environment
selects the same SQLite file as Gunicorn. Enable MyFinance AI and configure
the shared key as described in [MyFinance](myfinance.md). Check the active
proxy upload limits against the 8 MiB PDF limit. Ensure the private import
directory is a real directory owned by the service user with mode 0700.
Create it if absent. Keep it outside all public aliases. The service needs
the existing Django cache directory, and the SQLite backups directory must
exist for the read-only mount.

```sh
source .venv/bin/activate
unset SQLITE_PATH
test -d data_store/finance_imports || mkdir -p -m 0700 data_store/finance_imports
test -d tmp/django_cache
test -d /mnt/data/sqlite/backups
python manage.py migrate --check
python manage.py process_finance_imports --preflight /mnt/data/sqlite/db.sqlite3
systemd-analyze verify ops/systemd/antibes-finance-imports.service
```

Stop on a failed check. Preflight verifies the SQLite path and access to
the import table, validates the key file locally, and creates and removes
an empty temporary file in private storage. It makes no paid requests.
The unit repeats these checks at startup. Its filesystem permissions allow
writes to the SQLite and import directories, with backups kept read-only.

On initial installation, check the queue before starting the worker.
Starting it can process previously submitted paid jobs.

```sh
sudo -n install -m 0644 ops/systemd/antibes-finance-imports.service /etc/systemd/system/
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now antibes-finance-imports.service
```

When the unit changes, repeat the install and daemon reload. On subsequent
releases restart the worker after the app, migrations and configuration
are ready so both processes use the same code.

## Verify service and progress

```sh
systemctl show antibes-finance-imports.service -p ActiveState -p SubState -p MainPID -p NRestarts
python manage.py process_finance_imports --status
```

Repeat after at least 30 seconds and confirm a stable PID and restart count.
Status is an on-demand local check with aggregate counts. It makes no paid
requests, changes no jobs and returns a nonzero exit code for an absent
worker, a stale heartbeat or a stalled queue. Idle polls update the empty
lock file timestamp every 30 seconds. An idle gap over 90 seconds fails
the check. While a read is in progress, database stage updates take over.
Processing without progress for 15 minutes or work waiting over 15 minutes
with no active job fails the check. Reviews awaiting your input stay out
of the counts.

On failure inspect the unit, mount, migration status, private directory
ownership and recent service journal locally. Avoid copying private details
into tickets. A running process can be stalled. Systemd restarts an exited
worker, while a stalled live process needs investigation. For an approved
rollback stop the worker first and coordinate with the web release plan.
Preserve the queue, originals and database. Use `--status` for diagnostics.
The `--once` option actually processes a job and can incur charges.
