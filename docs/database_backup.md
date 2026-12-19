# Antibes SQLite backups

P1 takes a full snapshot at **3 AM Houston time** and keeps the **eight most
recent successful dates**. The systemd timer catches up after downtime. A
repeat on the same date checks the existing snapshot and leaves it in place.
Use a manual backup for a newer copy that day.

The database and its copies share the external drive. These snapshots can
recover lost rows or an earlier database version. Drive failure can destroy
both. The snapshot covers the complete SQLite database, including Fleet and
mytodoist. Photos, Bridge pairing files, credentials and configuration live
outside SQLite. Keep all backups private and out of Git.

| Location on P1 | Retention |
| --- | --- |
| `/mnt/data/sqlite/backups/daily/antibes_YYYY-MM-DD.sqlite3` | Eight daily snapshots |
| `/mnt/data/sqlite/backups/manual/antibes_YYYY-MM-DD_HHMMSS_ffffff.sqlite3` | Until deliberately removed |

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
    verify(restored)
    print("Restored copy passed schema, integrity and foreign key checks.")
PY
```

## Recover production data

1. Select a snapshot from before the incident. Check an isolated copy and
   confirm it contains the desired records. Prefer recovering just the missing
   records when practical. A full restore rolls back all applications together.
2. Get explicit approval for the recovery. For a full restore, pause the timer,
   wait for any backup to finish, stop Gunicorn in the verified `webapp` pane,
   stop `antibes-fleet.service` and confirm all database writers have stopped.
3. Take a final manual backup if the database is readable. Preserve the original
   database and its matching `-wal` and `-shm` files together in a private
   recovery directory. Never mix old sidecars with a restored file.
4. Install a **copy** of the verified snapshot at the configured database path
   with the correct owner and permissions. Snapshots are standalone SQLite files.
   Re-enable WAL on the restored database if it was in use. Check integrity and
   compatibility with the deployed migrations before starting any writer.
5. Restart the web app and collector, confirm private access, restored task
   data and fresh Fleet samples, and resume the timer. Keep the original files
   until recovery has been verified.

## Local tests

From a task worktree on the Mac, run `source .venv/bin/activate`, then
`unset SQLITE_PATH` and `python manage.py test config.test_database_backup`.
Tests use a temporary drive and sample data from Django's migrated test database.
