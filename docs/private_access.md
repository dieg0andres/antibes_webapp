# Antibes private pages

One password unlocks the [app directory](https://app.antibesln.com/),
[MyFinance](myfinance.md), [My Todoist](mytodoist.md) and [Fleet](fleet.md).
Direct links return to the requested page after unlocking. The same check
protects financial records, tasks and their attachments, Fleet data and
notification settings. Private data requests without a valid cookie receive
HTTP 403. Fleet machine reports use separate per-device credentials.
Django admin keeps its own login. Bridge, GioTube, Tag 2.0 and public media
keep their existing access.

## App directory

Open **MyFinance**, **My Todoist**, **Fleet**, **Bridge**, **GioTube** or
**Tag 2.0** from the six tiles. The house icon at the top right of
each app returns to the directory.
Bridge has Home on the phone remote only. Its full-screen displays keep
their usual controls.

Expand **Shortcuts** to jump to a specific page or Bridge screen. This
includes **My Todoist Quick Add** for task entry,
**My Todoist Dashboard** for the ten-day view and **Astra** when
MyFinance AI is enabled. Select the star on a tile or shortcut to pin it
to **Favorites** above the apps. Select the star again or use **×** in
Favorites to unpin it.

Press **/** to search by name, keyword or path and **Escape** to clear
the search. Matching shortcuts appear automatically. **Advanced** contains
Django admin, **Show paths** and the technical reference. It opens during
search when only technical results match. You can copy a path even when
it requires a POST or a record ID. Use the app to perform the action or
select the record.

Paths are hidden by default. This browser remembers your pins and path
setting. The palette button changes the directory's theme and accent.

## Django administration

Sign in at `/admin/` with an active Django staff account. Locking the
directory and signing out of Django admin are separate actions.

- **My Todoist** uses Django's model permissions for tasks, projects, labels
  and saved filters. Edits affect the same records as the personal workspace.
  Delete one record at a time after reviewing the confirmation.
- **[MyFinance](myfinance.md)** uses separate Django model permissions for
  categories, subcategories, sources, transactions and monthly budgets.
- **Fleet** lets staff with view access inspect machines and their samples.
  Even superusers cannot add, edit or delete these records in admin.
- **Media** at `/admin/media/` lets superusers search Bridge photos, GioTube
  videos and thumbnails by filename. Photo previews omit embedded metadata.
  Videos open through GioTube's existing media URLs. Admin has no upload,
  rename or delete controls.
- **Database overview** at `/admin/database/` lets superusers inspect SQLite
  tables, row counts, sizes and columns. Sizes include indexes when SQLite
  provides `dbstat`. Row previews show up to 25 records per page and exclude
  password hashes, session keys and session data. New tables show their
  structure until preview columns are selected in
  [admin_database.py](../main/admin_database.py).

## Set or change the password

Generate a fresh hash in a private terminal on the Mac. Use a unique password
from a password manager. The prompt hides your input.

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py shell -c 'from getpass import getpass
from django.contrib.auth.hashers import make_password
password = getpass("New Antibes password: ")
if not password or password != getpass("Confirm password: "):
    raise SystemExit("Passwords must match and cannot be empty.")
print(make_password(password))'
```

Store the full encoded hash in the target installation's private `.env` file.
Keep the single quotes so the scheduled shell scripts preserve dollar signs.

```dotenv
PRIVATE_PASSWORD_HASH='replace with the complete generated hash'
LOCAL_APP_DIRECTORY=False
```

Keep the Pi's `.env` readable and writable only by its owner (mode `0600`).
Use a random production `DJANGO_SECRET_KEY` generated on the Pi. Changing that
key invalidates signed access cookies and existing Bridge remote pairings.
Keep it stable across routine deployments. The settings take effect when
the app starts. Replacing the password hash invalidates all remembered browsers
once every worker has restarted. With an empty or absent hash the protected
routes on the public host return HTTP 503. No new database tables or migrations are needed
for password protection.

After changing the password hash or Django secret, restart the web service
and each installed sender. [My Todoist](web_push.md) uses
`antibes-reminders.service` and [Fleet](fleet.md#notifications-and-incidents)
uses `antibes-fleet-alerts.service`. Each process must load the new settings
to invalidate prior notification registrations. Enable notifications
again on the devices you still use.

## Browser behavior

The host-only, signed cookie lasts up to 400 days. Protected visits renew it.
My Todoist and Fleet count-only badge checks leave the expiry unchanged.
Browsers can discard cookies earlier. **Lock**
clears this browser's cookie and revokes its registered push destinations.
Close any other tabs displaying private data.
If someone has copied a cookie or a device is lost, replace the password hash
to revoke all copies. Six failed attempts within one minute temporarily block
new password checks across browsers. Already unlocked browsers keep working.

## Home Screen icons

Adding the directory at `/` to the Home Screen uses Classic Sail, whether
the directory is locked or unlocked. The directory uses page-level icons
and has no site-wide manifest or service worker.

For a shortcut to an individual app, install it from its own page. Each app
has a separate icon, manifest and launch scope. Quick Add shares the My
Todoist task list and leaves push notifications to the main app.
The install files are public and contain no private records.

| App | Path | Icon |
| --- | --- | --- |
| [MyFinance](myfinance.md#appearance-and-installation) | `/personal_finance/` | Momentum |
| [My Todoist](mytodoist.md#app-icon-and-task-count) | `/mytodoist/` | Midnight M |
| [Quick Add](mytodoist.md#quick-add-page) | `/quick-add/` | White and mint + |
| [Fleet](fleet.md#notifications-and-incidents) | `/fleet/` | Stack |

Run `./tools/build_quick_add_icons` on the Mac to export the Quick Add
icons from `mytodoist/artwork/quick-add.svg`.

To regenerate the directory icons on the Mac, run `./tools/build_antibes_icons`
after updating `main/artwork/classic-sail.png`.

## Local review and release checks

Mac worktrees with `DJANGO_DEBUG=True`, `LOCAL_APP_DIRECTORY=True` and no hash
keep the original loopback-only directory. To test the prompt, put a separate
test hash in the worktree's `.env`. Start the preview on an unused loopback port
with `python manage.py runserver 127.0.0.1:PORT` after activating the environment
and unsetting `SQLITE_PATH`.
Use sample data and stub external integrations during development.

Keep `DJANGO_DEBUG=False` and `LOCAL_APP_DIRECTORY=False` in production.
P1 uses [the Antibes Nginx template](../ops/nginx/antibes.conf.template).
Replace `@TUNNEL_PEER@` with the tunnel connector's verified source IP before
installing. If the connector moves, update that address before switching
traffic. Nginx accepts the forwarded HTTPS scheme only from that peer and
overwrites the upstream header. Gunicorn trusts only Nginx on P1's address.
Check both addresses before changing the proxy or Gunicorn listener.
The [single Cloudflare connector](macmini-recovery.md) runs on the Mac mini.
Keep this trust limited to its verified LAN address. Changing the Gunicorn
supervisor to [systemd](recovery.md) leaves the trust boundary, public host,
authentication and TLS behavior intact. The Nginx recovery drop-in sets only
the process restart policy.

Nginx redirects HTTP reads across the site, including media and static files,
and refuses plain HTTP writes. The Pi's internal IP health check remains
available. Django requires HTTPS and sets Secure on session and CSRF cookies.
HSTS is initially five minutes on this host alone, without preload. Validate
Nginx with `nginx -t` before reloading. Check redirects, secure cookies, assets and
`private, no-store`. On a fresh browser, verify the password screen,
HTTP 403 from `/personal_finance/data/`, a generic 404 on an unknown path,
and normal Bridge and remote access. After one unlock, check the directory,
MyFinance, both My Todoist pages and Fleet, then verify **Lock**.
