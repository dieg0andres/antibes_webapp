# My Todoist Web Push

The [device instructions](mytodoist.md#notifications-when-my-todoist-is-closed)
cover installation and testing. The app and the background sender use the
same Django settings and database. Gunicorn only handles web requests.
The separate sender can run with every browser window closed.

## Local checks

Use a task worktree, sample data and a private virtual environment for new
dependencies. Install the versions in `requirements.txt`, including
`http-ece` for payload encryption and `py-vapid` for server authentication.
Confirm the worktree's `.env` points to its own SQLite file.

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py migrate
python manage.py generate_push_key mytodoist
python manage.py send_reminders --dry-run
./tools/check
```

The dry run only counts pending deliveries. Automated tests use temporary keys,
local encryption and decryption, and simulated push endpoints. A local browser
preview can check the settings and test task links. Opting in contacts the
browser's push provider. The test button, `send_reminders --once` and the
continuous sender can send real alerts to registered devices.

## First release

Follow the repository's release and database backup procedure. A Git pull
alone leaves the scheduler inactive.

1. Include the new packages in the environments used for integration and
   production checks before running Django. Verify dependencies with
   `python -m pip check`. Keep the shared development environment read-only
   during task work.
2. Review the migration plan. With production database approval and a verified
   manual backup, apply `webpush.0001_subscriptions_and_deliveries`. It creates
   `webpush_subscription` and `webpush_delivery`. Existing tasks and reminders
   are unchanged. Protect database backups as they include private endpoints
   and subscription keys.
3. As the service user, run `python manage.py generate_push_key mytodoist`
   once on the target. Keep `secret_store/webpush/mytodoist.pem` readable
   only by its owner, outside Git, static files and media. Back it up securely
   with the installation's other secrets. The command preserves an existing
   key. Use a separate identity for each environment. Without the key, device
   enrollment is disabled and the scheduler refuses to start.
4. The VAPID contact defaults to the HTTPS app directory. Set
   `WEBPUSH_SUBJECT` in the private environment to a valid HTTPS contact URL
   or `mailto:` address if needed. The sender needs outbound HTTPS to the
   supported Apple, Google or Mozilla push endpoints. It follows no redirects.
5. Collect static assets and restart the web service as part of the release.
   Check that `/mytodoist/manifest.webmanifest`, `/mytodoist/sw.js` and the
   icons return their own content over HTTPS even before unlock. Run
   `python manage.py send_reminders --dry-run` on the target.
6. Review and install [antibes-reminders.service](../ops/systemd/antibes-reminders.service)
   in the system unit directory on P1. Reload systemd, enable and start this
   single service, then check its status and journal. Restart it on releases
   that change sender code, credentials, settings or reminder rules. A web
   service restart alone leaves the sender running its previous code.
7. From each opted-in device, confirm a test notification and a scheduled
   reminder with My Todoist closed. The test button bypasses the scheduler.
   Check the task opens when tapped and that a second polling cycle does
   not produce a duplicate. To pause scheduled delivery, stop the reminder
   service. In-app reminders and explicit test messages remain available.

## Daily summaries

Migration `mytodoist.0007_daily_summaries` adds `mytodoist_dailysummary`
with three enabled rows. It leaves tasks, reminders and device registrations
unchanged. After the approved release and migration, restart the existing
`antibes-reminders.service` as well as the web service. The same 20-second
loop dispatches both kinds of notifications. No additional timer or key
is needed.

The private `/mytodoist/daily-summaries/` endpoint reads the shared schedule
and accepts a CSRF-protected POST. A stale revision rejects the entire edit.
The scheduler uses the configured Houston zone (`America/Chicago`), skips
nonexistent spring times and runs a repeated time only on its first occurrence.
The first check in the scheduled minute records the day's decision. A zero
count consumes the slot without a push. Missed minutes are skipped. Each
device can retry a failed send for up to five minutes from the scheduled time,
while the time is still enabled, unchanged and the count stays positive.
Summary pushes expire at the end of that window or at Houston midnight,
whichever comes first. Dry runs preserve the schedule and delivery records.

Daily summaries contain the count, the app name and routing metadata.
Tapping opens Today. Task IDs and task titles appear only in individual
reminder payloads.

## Delivery and privacy

- Only unlocked clients with CSRF protection can register, test or remove
  a destination. No permission prompt runs on page load. The signed device
  cookie allows the shared Antibes lock action to revoke this installation.
  An authenticated status check can restore a missing cookie for a matching
  subscription. It never creates a registration. Registrations expire after
  400 days without renewal. A changed password hash, Django secret or VAPID
  key invalidates old registrations once the services use the new values.
- The scheduler checks every 20 seconds using the same Chicago-time logic
  as the in-app cards. It skips completed, dismissed, pre-enrollment and
  more than one-day-old occurrences. It sends only the latest due occurrence
  of a repeating reminder. Each device has its own delivery record. Temporary
  failures retry with increasing delays, up to eight attempts, while the same
  occurrence is still due. HTTP 404 or 410 removes a stale device. A daily
  cleanup removes expired devices and old receipts.
- An accepted request means the push service received it. A device may be
  offline, suppress the alert, or receive it later. The provider may queue
  individual reminders for up to one hour. A process crash after sending but before recording
  success can cause a retry. A stable notification tag helps combine repeats.
- The app requests the current Today count during a visible push, so a
  delayed reminder does not carry an obsolete badge. The protected
  `?badge=remaining` request returns only a count and leaves the signed
  cookie's expiry unchanged. Loss of network access keeps the last count.
- The installed app checks the badge on ten-second clock boundaries in
  the foreground, reusing the regular reminder poll at :00 and :30.
  These checks include Chicago midnight year-round. An enrolled installation
  with an existing [Periodic Background Sync](https://developer.chrome.com/docs/capabilities/periodic-background-sync)
  grant also requests a 15-minute minimum interval for `mytodoist-badge`.
  The browser may run it much later or skip it. Locking clears the badge.
  Locking or turning off push removes the periodic registration. On iPhone,
  [WebKit requires a visible notification for every push](https://webkit.org/blog/14112/badging-for-home-screen-web-apps/).
  The server never sends a push just to change a badge.
- An encrypted task reminder carries up to 240 characters of the title, a task
  ID, a standard heading and a delivery tag. Receipts omit the title.
  Preserve the confidentiality of endpoints, keys and the Django cache.
  The service worker displays a visible notification for every push and
  does not cache workspace data. See [Apple's Web Push guidance](https://developer.apple.com/documentation/usernotifications/sending-web-push-notifications-in-web-apps-and-browsers).

## Fleet

[Fleet notifications](fleet.md#notifications-and-incidents) use the shared
registration and dispatch code with an independent worker, monitor and
signing identity. Fleet retains delivery receipts for open alerts through
the recovery window so it can restrict recoveries to the original recipients.

## Adding another app later

Keep each app's manifest ID, start URL, icon set, service worker scope,
VAPID key and subscriptions distinct. My Todoist owns only `/mytodoist/`.
Another private app can register its own identifier in `WEBPUSH_APPS`, call
`webpush.devices.manage_device` behind its access checks, and use
`webpush.dispatcher.dispatch` with its own event source and sender.
The source maps an event ID and UTC occurrence time to the current payload.
Keep domain rules and click destinations in that app. Browser permission
can be shared on one origin, so retain explicit app-level opt-in. An app on
a different origin must supply its own install metadata and worker there.
