# Antibes SQLite backups

P1 takes a full snapshot at **3 AM Houston time** and keeps the **eight most
recent successful dates**. The systemd timer catches up after downtime. A
repeat on the same date checks the existing snapshot and leaves it in place.
Use a manual backup for a newer copy that day.

The database and its copies share the external drive. These snapshots can
recover lost rows or an earlier database version. Drive failure can destroy
both. The snapshot covers the complete SQLite database, including MyFinance
transactions and budgets, My Todoist tasks and reminders, Fleet records and
push subscriptions. My Todoist attachments have a matching archive when needed.
Bridge photos, pairing files, server keys and configuration are separate.
Keep all backups private and out of Git.

| Location on P1 | Retention |
| --- | --- |
| `/mnt/data/sqlite/backups/daily/antibes_YYYY-MM-DD.sqlite3` | Eight daily snapshots |
| `/mnt/data/sqlite/backups/manual/antibes_YYYY-MM-DD_HHMMSS_ffffff.sqlite3` | Until deliberately removed |

## My Todoist attachments

When the snapshot contains task pictures or documents, the backup creates a matching
`.pictures.zip` next to the `.sqlite3` file. The archive includes exactly
the files referenced by the snapshot, from `/mnt/data/mytodoist_images/`.
The script checks the archive contents and checksums before publishing the
database. Images use `.png` or `.jpg` and documents use `.bin`. The SQLite
snapshot holds the document display names. No archive is needed for snapshots
without attachments.
Keep each pair together. Daily archives rotate with their database snapshots.
Manual pairs stay until deliberately removed.

A missing file stops the backup before rotation. If the task or attachment
was removed during the copy, retry the backup. Otherwise check the drive and
recover the missing file from an earlier pair before retrying.

## Manual backups

On P1, run this immediately before a separately approved migration or bulk
data change. Gunicorn and the Fleet collector can stay online during backup.

```sh
cd /home/diegogalindo/my_stuff/01_Projects/antibes_webapp
unset SQLITE_PATH
.venv/bin/python -B tools/backup_database.py manual
```

Check for exit status zero and record the printed path. If backup fails, stop
before the database change. The script reads `SQLITE_PATH` from the project's
private `.env` and requires the external mount and a source file directly in
`/mnt/data/sqlite/`. It opens the source read-only and uses SQLite's online
backup API to include committed changes in the write-ahead log (WAL).

The script checks the standalone copy for expected tables, SQLite integrity
and foreign key violations before publishing it with owner-only access. Only
a verified daily snapshot allows rotation. The script leaves legacy backups
and manual copies alone. Review the required table names when changing the schema.

## Install after release approval

Run from the updated project root on P1. First test the service once.

```sh
sudo install -m 0644 ops/systemd/antibes-backup.service ops/systemd/antibes-backup.timer /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/antibes-backup.service /etc/systemd/system/antibes-backup.timer
sudo systemctl daemon-reload
sudo systemctl start antibes-backup.service
journalctl -u antibes-backup.service -n 20 --no-pager
```

Verify the reported snapshot using the isolated restore check below. Then
enable the schedule and confirm the next run.

```sh
sudo systemctl enable --now antibes-backup.timer
systemctl list-timers --all antibes-backup.timer
```

Check the journal again after the first scheduled run. If a run fails, check
the mount, free space, permissions and source database, then start the service
again. A missed timer can catch up on boot. A failed service needs a retry or
the next scheduled run. An invalid existing daily file blocks replacement.
Preserve it for diagnosis and take a fresh manual copy.

## Isolated restore check

Run from the P1 project root. Substitute the chosen snapshot's exact path.
This opens an independent temporary copy on the drive and removes only that
temporary copy afterward. It never connects to the live database.

```sh
snapshot=/mnt/data/sqlite/backups/daily/antibes_YYYY-MM-DD.sqlite3
.venv/bin/python -B - "$snapshot" <<'PY'
import shutil, sys, tempfile
from pathlib import Path
from tools.backup_database import verify

source = Path(sys.argv[1]).resolve(strict=True)
with tempfile.TemporaryDirectory(dir=source.parent) as scratch:
    restored = Path(scratch) / "restored.sqlite3"
    shutil.copyfile(source, restored)
    pictures = source.with_suffix(".pictures.zip")
    if pictures.is_file():
        shutil.copyfile(pictures, restored.with_suffix(".pictures.zip"))
    verify(restored)
    print("Restored copy passed database and picture checks.")
PY
```

## Recover production data

1. Select a snapshot from before the incident. Check an isolated copy and
   confirm it contains the desired records. Prefer recovering just the missing
   records when practical. A full restore rolls back all applications together.
2. Get explicit approval for the recovery. For a full restore, record which
   units are running. Pause `antibes-backup.timer` and `antibes-task-pictures.timer`
   and wait for any backup or picture cleanup to finish. Stop the web app
   (`antibes-webapp`), collector (`antibes-fleet`) and any active notification
   services (`antibes-reminders` and `antibes-fleet-alerts`) through systemd.
   Confirm all writers have stopped.
3. Take a final manual backup if the database is readable. Preserve the original
   database and its matching `-wal` and `-shm` files together in a private
   recovery directory. Never mix old sidecars with a restored file.
4. Install a **copy** of the verified snapshot at the configured database path
   with the correct owner and permissions. Snapshots are standalone SQLite files.
   Re-enable WAL on the restored database if it was in use. Check integrity and
   compatibility with the deployed migrations before starting any writer.
   When restoring a snapshot with task attachments, also restore the verified
   matching archive to `/mnt/data/mytodoist_images/` with the web app owner,
   directory mode 0700 and file mode 0600. Preserve the previous folder.
   For a partial recovery, restore only the files linked to the recovered rows.
5. Bring back the web app and collector if previously running. Verify private
   access, MyFinance transactions and budgets, tasks and attachments, and fresh
   Fleet samples. Review the restored notification schedules and registrations
   before resuming the previously active senders and timers. Keep the original
   files until recovery has been verified.

## Local tests

From a task worktree on the Mac, run `source .venv/bin/activate`, then
`unset SQLITE_PATH` and `python manage.py test config.test_database_backup`.
Tests use a temporary drive and sample data from Django's migrated test database.
