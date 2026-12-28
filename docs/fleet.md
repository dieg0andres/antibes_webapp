# Fleet

Open **Fleet** in the private Antibes directory. The web page reads a snapshot from SQLite every 30 seconds. A separate collector checks Tailscale and takes a sample every minute, even with the browser closed. It reads the Mac locally, pulls metrics from configured computers over SSH and reads selected Home Assistant sensors over HTTPS. These continue while the web server is stopped. Optional reporters that POST to the server need it running. If the Mac sleeps, Fleet cannot collect during that time.

## Reading the dashboard

- **Connected** comes from the local Tailscale client. **Last report** comes from a machine's measurements. A missing peer or a Tailscale check older than three minutes gives unknown status. Stale measurements disappear from the current numbers after three minutes. The last observation and its history remain visible.
- Select a machine to inspect CPU, memory, the selected filesystem or network traffic. Choose **1h** for minute samples or **24h** for rolling 15-minute buckets. Each dot represents at least one observation. Drag across the chart or use the arrow keys. **More specs** expands inventory collected at startup and refreshed daily. Hardware overrides in the roster fill gaps such as rated clock speeds. Inventory from the device takes precedence.
- **Last 7 days** uses seven complete calendar days in Antibes time, including 23- and 25-hour days. Today's progress appears separately while there are no complete days of history. Weekly totals count only observations. Uptime approximates awake time from distinct minute reports. Missing intervals can mean sleep, power loss, network loss or a stopped collector. The CPU average is weighted by the number of CPU samples.
- **Active time** is optional. Each unlocked sample with less than five minutes of input inactivity counts as one minute on macOS. On a Pi 500 running Wayland, the SSH reader listens for desktop idle and resume notifications with `swayidle`. The first minutes are unknown until a resume or a full idle period occurs. The separate Linux push agent supports `xprintidle`. Leave this off on servers and unattended displays. A source which cannot report idle time yields an unknown value. Long reading sessions may be undercounted. The reader sends a boolean, never keys, app names, URLs or screen contents.
- The traffic arrows show received and sent Mbps on one interface, including local transfers. Daily transfer sums measured bytes. The first sample, interface changes, elapsed times over 90 seconds and decreasing counters produce gaps. A measured interval is attributed to the day of its end. Household internet usage cannot be inferred by adding devices because a transfer can cross two of them. A provider quota is separate.
- Memory uses the system's available memory and binary gigabytes. Storage and transfer use decimal units. Disk usage reflects space unavailable to the current user on the selected filesystem. This includes space shared with other APFS volumes. Attached drives can appear in inventory independently of that meter.
- Raw samples expire after nine days at the collector's daily cleanup. Completed week summaries are cached for up to two minutes. Latest inventory and last-seen metadata remain in the private database. Removing a roster entry hides its history. Give a replacement device a new key.

## Services

In **Now**, scroll below the machine list for **Services**, or select a
machine to see just its services. The summary counts running services out
of all configured checks. Each machine has a separate check time.

| Displayed check | What the collector measures |
| --- | --- |
| Gunicorn, Nginx, Fleet collector | P1 systemd state and main PID for each installed unit |
| Cloudflare tunnel | A system-owned `cloudflared` process launched by macOS on the Mac mini |
| Bridge · Chromium | The main process in the display user's dedicated kiosk unit |

**Waiting for Bridge** means the launcher is waiting for the correct page
before opening Chromium. **Starting** includes automatic restart delays.
**Stopped** means a check confirmed the process was down. **Unknown**
appears on missing, unavailable or expired checks and disconnected machines.
The collector writes only the latest states to the shared file cache. They
expire after three minutes. A stopped collector therefore leads to unknown
states. There is no service history or new database table. A process check
alone cannot verify the rendered page or an end-to-end tunnel connection.
See [recovery](recovery.md) for checks independent of the dashboard.

## Notifications and incidents

Select the bell in Fleet. **Incidents** shows current problems, up to 50
recent closures from the last 90 days and the time of the last monitor check.
The app badge counts open incidents. Tap an incident or a notification to
open the machine and its relevant metric. Pending timers do not count.

On iPhone or iPad, use Safari on the HTTPS site, choose Share → Add to Home
Screen and open Fleet from its icon. On the Mac, use Safari or Chrome.
Choose **Enable notifications** inside Fleet, allow the prompt and choose
**Send test notification**. Enable each receiving device separately. Test
delivery goes straight to this device and does not exercise the monitor.
**Turn off** leaves other installations and My Todoist subscriptions alone.
Locking Antibes revokes this browser's registered push destinations.

**Machines** controls which checks run across the shared Fleet. Offline
alerts default off for laptops. Only machines with a Tailscale node have an
offline check and the local collector host cannot report its own outage.
Service and resource switches appear only for configured sources. Maintenance
pauses a machine for 30 minutes, 1 hour, 4 hours or 24 hours. Use **Resume now**
to end the pause early. Save changes after editing. A stale edit from
another device is rejected.

**Rules** sets shared percentages, delays, recovery alerts and optional
Houston quiet hours. These are the initial settings.

| Check | Opens after | Priority |
| --- | --- | --- |
| Tailscale explicitly reports offline | 5 minutes | Critical |
| Gunicorn, Nginx or Cloudflare tunnel stopped | 2 minutes | Critical |
| Local Fleet collector stops reporting | 5 minutes | Critical |
| Bridge Chromium stopped | 5 minutes | Warning |
| CPU above 90% | 15 minutes | Warning |
| Memory above 95% | 10 minutes | Warning |
| Disk above 90% | First reading | Warning |

- The monitor reads SQLite and cached service checks every 20 seconds.
  Timers use distinct source readings, normally a minute apart. A gap over
  100 seconds restarts a pending sequence. Unknown, starting and waiting
  states do not open or resolve incidents. An open incident stays open
  until a healthy reading arrives or the check is retired.
- For the collector check, configure `collector` in the local host's services.
  The monitor measures elapsed time since the last local sample. If there
  has never been one it starts the timer when monitoring begins. This detects
  missing local reports even after the service cache expires. A stopped
  sampler can have the same symptom as a stopped collector.
- One opening alert is scheduled per incident. A confirmed recovery includes
  the duration and goes only to devices whose opening push the provider
  accepted. Disabling a check or pausing a machine closes its incidents
  without announcing recovery. Editing a threshold restarts the affected
  checks. Closed incidents expire after 90 days. Only roster members appear.
- Quiet hours start disabled. When enabled they suppress warnings and all
  recoveries. A warning still present on the next fresh reading after quiet
  hours can alert. Critical outages still alert during quiet hours.
- Fleet has its own service worker under `/fleet/`, signing key, opt-in and
  delivery receipts. A push can show a machine name and reading on the Lock
  Screen. No dashboard is stored for offline viewing. The badge refreshes
  on visible pushes and foreground dashboard updates. Silent changes may
  wait until Fleet next opens. A provider can delay or drop a notification.
  Pending sends expire after five minutes. An already accepted push can still
  arrive after recovery. A crash during delivery can cause a retry.
- The monitor and collector run on the same host. Loss of that host, its
  database, the monitor itself or outbound internet access can prevent
  notifications. A service process check cannot verify a whole website.

### Running the monitor

Use isolated sample data for local development. The separate `?demo=1`
dashboard stays read-only and does not enroll devices or change settings.
After migrating the worktree database and setting up a test roster, run
these commands from the task root.

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py generate_push_key fleet
python manage.py fleet_alerts --dry-run
python manage.py fleet_alerts
```

The dry run counts pending pushes for existing incidents without evaluating
new readings, sending or writing. The normal command loops. Use `--once`
to evaluate and dispatch once. Without the key it records incidents only.
Do not run two monitors in the same worktree. Enrollment and actual pushes
contact the browser's provider. Automated tests use simulated providers.

For a future release, follow the project deployment and database procedure.
Migration `fleet.0002_alert_settings_and_incidents` adds two tables for alert
preferences and the incident lifecycle, leaving existing samples and devices
untouched. The monitor also uses the shared Web Push tables. Generate a
separate environment-specific Fleet key on the target, keep it private,
and verify the manifest, icons and worker. Review and install
[antibes-fleet-alerts.service](../ops/systemd/antibes-fleet-alerts.service)
separately. Restart this unit when changing monitor code, the roster or
private credentials. Changes saved through Notifications take effect
without a restart. Check the monitor timestamp and test a simulated outage
and recovery with Fleet closed in a controlled test environment.

## Mac development

Work in the task worktree. The local task has its own ignored `.env`, `db.sqlite3`, cache and `secret_store/fleet.json`. The shared Django environment is read-only. Web views do not import psutil. The collector uses the version listed in `fleet_agent/requirements.txt`. If missing, install both requirements files into a separate task environment.

Run these commands from the task root in one terminal, using a free loopback port.

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py migrate
python manage.py runserver 127.0.0.1:8876 --noreload
```

Use a second terminal in the same task for the collector. Omit `--loop` to sample once. Stop either process with Ctrl+C. Only one collector can hold the worktree's collector lock at a time.

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py fleet_collect --loop
```

The preview uses `/fleet/`. Development-only `/fleet/?demo=1` generates examples in memory. Examples never enter the database. The live API at `/fleet/data/` and page use [Antibes private access](private_access.md). The password-free development exception requires DEBUG, the local directory flag, a loopback host and a loopback client. Keep the development server on loopback.

The optional Mac development preview uses two windows in a separate tmux session.
Production P1 uses systemd. Check the preview with `tmux -L antibes-fleet-dev list-windows -t fleet`.
The `web` window serves the site and `collector` records readings. Attach with
`tmux -L antibes-fleet-dev attach -t fleet`. Detach with Ctrl+B followed by D.
A reboot ends the session. From the task root, the following recreates it when absent.

```sh
tmux -L antibes-fleet-dev -f /dev/null new-session -d -s fleet -n web -c "$PWD" 'source .venv/bin/activate && unset SQLITE_PATH && exec python -u manage.py runserver 127.0.0.1:8876 --noreload'
tmux -L antibes-fleet-dev new-window -d -t fleet -n collector -c "$PWD" 'source .venv/bin/activate && unset SQLITE_PATH && exec python -u manage.py fleet_collect --loop --verbosity 2'
```

Before retiring the worktree, stop its two processes and preserve or retire its private roster, database, Home Assistant grant and VPS identity. Git contains none of them. Keep the VPS private key on its original collector.

## Private roster

The file `secret_store/fleet.json` belongs only to the installation that reads it. Keep the folder at mode 0700 and file at 0600. The following uses invented values. Do not replace a working roster with this example.

```json
{
  "local": "workstation",
  "sampling": {"activity": true, "interface": "en0", "mount": "/"},
  "machines": {
    "workstation": {
      "name": "Workstation", "kind": "laptop", "hostname": "desk",
      "node": "example-node-1", "location": "home"
    },
    "service": {
      "name": "Cloud server", "kind": "cloud", "location": "hosted",
      "node": "example-node-2", "specs": {"model": "Virtual server"}
    }
  }
}
```

The machine key is a stable, lower-case slug. It binds samples to the machine. The `node` value is the stable `ID` from [Tailscale status](https://tailscale.com/docs/reference/tailscale-cli). It can be omitted on systems without Tailscale. For the collector itself use the Self ID. Only explicitly listed nodes are displayed. The command below prints names and IDs without dumping the complete status document.

```sh
tailscale status --json | python -c 'import json, sys
s = json.load(sys.stdin)
for peer in [s["Self"], *(s.get("Peer") or {}).values()]:
    print(peer["HostName"], peer["ID"])'
```

Supported icons are `server`, `laptop`, `mini`, `screen`, `home`, `keyboard` and `cloud`. Optional `specs` fields are strings, listed in `fleet/configuration.py`. Omit `interface` to follow the default interface. Omit `activity` to disable input-idle measurement. Restart the collector after changing the roster. A saved provider reading is optional, for example `"quota": {"month":"2026-12","as_of":"2026-12-18","used_gb":40,"limit_gb":8000}`. It is displayed only for that month. There is no provider login or automatic quota sync. A rated clock such as the [Pi 5 specification](https://www.raspberrypi.com/products/raspberry-pi-5/) or [EPYC host base speed](https://www.amd.com/en/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9354p.html) describes the hardware. Guest CPU frequency can vary. Confirm any saved ratings again if hardware changes.

## Pulling measurements over Tailscale

Each machine has one source. For a Mac or Linux desktop with existing SSH access, add an `ssh` object to its machine entry, for example `"ssh": {"user":"reader","host_key":"desk.example","activity":true}`. The host key alias must already have a verified record in the Mac user's SSH known hosts file. Fleet chooses the current private IPv4 address only from the matching online Tailscale node ID. It uses public key authentication with strict host key checking, disables forwarding and ignores custom SSH proxy and command settings.

For these existing logins, Fleet runs [the native reader](../fleet_agent/native.py) with [hardware helpers](../fleet_agent/system.py) in memory using system Python. Only the word `sample` is sent on each poll. Closing the collector closes the SSH sessions. The remote reader also exits after 105 seconds without a request. The SSH account retains its ordinary privileges. Remove the machine's `ssh` block and restart the collector to stop polling.

### Restricted VPS access

The development VPS uses the dedicated `fleet-mac` account and a root-owned [fixed Linux reader](../fleet_agent/restricted_linux.py) on `eth0`. Its key accepts only the development Mac’s Tailscale address, disables forwarding and interactive terminals, and forces `/usr/bin/python3 -IBu /var/lib/fleet-mac/read.py`. The collector configuration uses `"restricted":true` and `"identity":"fleet_vps"` alongside `user` and `host_key`. The private key lives under `secret_store/`. It never travels to the VPS.

To revoke access, stop polling this device, then have the VPS administrator remove only the matching public key line from `/var/lib/fleet-mac/.ssh/authorized_keys`. Confirm termination of the existing session as well. If the Pi later becomes collector, authorize a separate key scoped to the Pi’s address. No Pi access is needed for the Mac preview.

## Production collector on P1

Set the optional `services` list on each relevant entry in P1's private
roster. The allowed identifiers are fixed. No user-defined command runs.
Omit this property on devices without checks. The deployed mapping is below.

| Roster key | Services |
| --- | --- |
| `antibes` | `["gunicorn", "nginx", "collector"]` |
| `mini` | `["cloudflared"]` |
| `pi500`, `display` | `["chromium"]` |

Update the three desktop copies of `~/.local/share/antibes-fleet/read.py`
with the exact concatenation of `fleet_agent/system.py` and
`fleet_agent/native.py`, in that order. Back up the existing matching file,
verify the new checksum and sample using the installed flags, then replace
atomically as the desktop owner with mode 0600 in its 0700 folder. Keep
forced commands, keys and the separate VPS reader unchanged. Only fixed
service identifiers and states leave the desktop for these checks. No
window names, browser URLs or command arguments are reported. Restart
the collector after the approved update so persistent SSH sessions pick
up the new reader. Verify fresh readings without exposing the raw roster.

P1 owns its own private roster and database. Set `local` to its own stable machine key, remove any `ssh` entry on that machine and leave local activity off. Keep the private credentials for each installation separate. Use a fresh Home Assistant grant and a separate identity per SSH reader. An entry such as the following accepts idle status only on a desktop and only if the remote reader supplies it.

```json
{"user":"reader","host_key":"fleet-desktop","identity":"fleet_desktop","restricted":true,"pinned":true,"activity":true}
```

With `pinned` enabled, Fleet uses the verified public server key for that alias in `secret_store/fleet_known_hosts`. The private identity is a file in the same directory. Restrict the public key at the reporting device to P1's Tailscale address and a fixed reader command with forwarding and interactive access disabled. The home reader consists of `fleet_agent/system.py` followed by `fleet_agent/native.py` in one file. It runs under system Python with `-IBu` and accepts `--activity` only at installation time. When updating these readers, account for the installed copies on the individual machines.

The initial database step is separate from the web deployment. Back up the configured SQLite database using SQLite’s online backup operation, including any committed WAL data. Verify the backup and review the migration plan. The initial migration adds only `fleet_machine` and `fleet_sample`, their indexes, and the associated Django metadata. Verify database integrity after migrating. Leave existing production data in place.

The [systemd service](../ops/systemd/antibes-fleet.service) runs the collector independently of Gunicorn. It uses the application environment, waits for the database mount and starts at boot when enabled. Check `systemctl status antibes-fleet` and `journalctl -u antibes-fleet` for source failures. After a collector or roster change restart just that service. The first network rate needs two samples. A new Wayland session needs an idle or resume notification.

To retire a collector, disable and stop its service, remove its exact per-device public key entries and revoke its own Home Assistant grant. Never overwrite another key or move a collector’s private key to a different computer. Stopping the collector leaves the web dashboard and stored history in place.

## Optional push reporting

These setup instructions are for a separately authorized rollout. No remote installation occurs through the dashboard.

1. Apply the additive `fleet.0001_initial` migration on the target installation during a planned release. It creates two Fleet tables. Use the target's own roster with its own `local` machine. Run the collector independently of the Django web workers.
2. For remote POSTs, configure `FLEET_REPORT_HOST` with a single end-to-end private HTTPS hostname under `.ts.net`. The receiver checks the exact HTTPS host. The optional host accepts only `/fleet/report/`. It requires a private listener or proxy preserving that host and the verified HTTPS scheme. Restrict access to reporting devices. The setting does not configure the network, DNS, Tailscale, TLS, proxy or firewall. The normal public website rejects submissions.
3. Generate an independent high-entropy token for each reporter in a password manager, at least 32 random bytes. Store only its SHA-256 hex digest as `token_sha256` on the corresponding machine in the collector roster. Use `python -c 'import getpass,hashlib; print(hashlib.sha256(getpass.getpass("Device token: ").encode()).hexdigest())'` to compute it without recording the token in shell history. Remove or rotate the digest to revoke a reporter. A reporter cannot also own the local or Home Assistant slot.
4. The reporter needs only `fleet_agent/`, Python 3.11 or later and `python -m pip install -r fleet_agent/requirements.txt` in its own environment. Set `FLEET_ENDPOINT` to `https://receiver.example.ts.net/fleet/report/` with the actual private hostname, `FLEET_MACHINE` to the roster key and `FLEET_TOKEN` to the secret via protected service configuration. No Django password or Django secret belongs on the reporter. Only loopback testing permits plain HTTP.
5. From the directory containing `fleet_agent/`, use `python -m fleet_agent --once` for a smoke test and `python -m fleet_agent` for continuous reporting. Optional flags include `--mount /`, `--interface eth0` and `--activity`. Run activity sampling in the logged-in user's session. Clock synchronization matters. The receiver rejects samples over two minutes from its clock or from a future minute. Duplicate and older samples do not replace prior data. A report is at most 8 KiB. Failed samples are not queued or backfilled.

## Home Assistant OS

The collector can read selected [System Monitor](https://www.home-assistant.io/integrations/systemmonitor/) entities using the [Home Assistant REST API](https://contributors.home-assistant.io/core/internals/rest-api/). Add a machine with kind `home`. Enable the relevant sensors, then supply an optional top-level `home_assistant` section in the private roster.

```json
{
  "machine": "home",
  "url": "https://home.example.ts.net",
  "entities": {
    "cpu": "sensor.example_cpu_percent",
    "memory_used": "sensor.example_memory_used",
    "memory_free": "sensor.example_memory_free",
    "disk_used": "sensor.example_disk_used",
    "disk_free": "sensor.example_disk_free",
    "received": "sensor.example_network_in",
    "sent": "sensor.example_network_out"
  }
}
```

Replace the examples with real entity IDs for a single disk and interface. Use cumulative byte counters for network input and output. Fleet sends one fixed, read-only template to `/api/template` over HTTPS each minute. It asks only for configured System Monitor sensors, uses each sensor’s [last reported timestamp](https://www.home-assistant.io/docs/configuration/state_object/), ignores stale values and does not follow redirects. Treat the Home Assistant token as sensitive even though this integration only performs reads.

From the activated worktree with `SQLITE_PATH` unset, run `python manage.py fleet_ha_auth https://home.example.ts.net --token` with the actual origin. Open the temporary loopback link. In Home Assistant, open **Profile → Security → Long-lived access tokens**, create a separate Fleet token and enter it in the local form. The form checks the token with the configured origin and writes `secret_store/fleet_ha.json` with owner-only permissions. It closes after success or 15 minutes. Omitting `--token` uses the [standard login flow](https://contributors.home-assistant.io/core/internals/auth-api/) and may require a fresh sign-in.

A long-lived token inherits the creating user's permissions and can last ten years. To revoke the Mac grant, remove **Antibes Fleet · MacBook Pro development** under **Profile → Security → Long-lived access tokens**, retire the private file and stop or reconfigure the collector. The seven System Monitor sensors can be disabled separately. The development setup reads processor use, memory use and free, disk use and free on `/`, and network in and out on `end0`.

## Verification

Run [`./tools/check`](../tools/check) from the Mac checkout for the full
integration checks. To run just the Fleet tests during development, use
the following commands.

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py test fleet
node --experimental-default-type=module --test tests/fleet*.test.mjs
```

For the optional mobile layout check, start the loopback preview and set
`FLEET_TEST_PORT` to its port. Use a Node environment with Playwright and
its browsers installed. The test supplies fictional readings and alert
settings in the browser and blocks writes. It checks a narrow screen,
rotation during chart inspection and a simulated keyboard over alert rules.

```sh
FLEET_TEST_PORT=8000 node --experimental-default-type=module --test tests/fleet_mobile.test.mjs
FLEET_TEST_PORT=8000 FLEET_TEST_BROWSER=webkit node --experimental-default-type=module --test tests/fleet_mobile.test.mjs
```
