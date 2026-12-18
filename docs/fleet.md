# Fleet

Open **Fleet** in the private Antibes directory. The web page reads a snapshot from SQLite every 30 seconds. A separate foreground process checks Tailscale and takes a local sample every minute, even with the browser closed. Remote reporters can submit a sample to the collector machine. A sleeping collector or a stopped development server will leave gaps.

## Reading the dashboard

- **Connected** comes from the local Tailscale client. **Last report** comes from a machine's measurements. A missing peer or a Tailscale check older than three minutes gives unknown status. Stale measurements disappear from the current numbers after three minutes. The last observation and its history remain visible.
- Select a machine to inspect CPU, memory, the selected filesystem or network traffic. Choose **1h** for minute samples or **24h** for rolling 15-minute buckets. Each dot represents at least one observation. Drag across the chart or use the arrow keys. **More specs** expands inventory collected at startup and refreshed daily. Hardware overrides in the roster fill gaps such as rated clock speeds. Inventory from the device takes precedence.
- **Last 7 days** uses seven complete calendar days in Antibes time, including 23- and 25-hour days. Today's progress appears separately while there are no complete days of history. Weekly totals count only observations. Uptime approximates awake time from distinct minute reports. Missing intervals can mean sleep, power loss, network loss or a stopped collector. The CPU average is weighted by the number of CPU samples.
- **Active time** is optional. Each unlocked sample with less than five minutes of input inactivity counts as one minute on macOS. On Linux desktops, the reporter can use `xprintidle` and a session lock hint. Leave this off on servers and unattended displays. A source which cannot report idle time yields an unknown value. Long reading sessions may be undercounted. The reporter sends a boolean, never keys, app names, URLs or screen contents.
- The traffic arrows show received and sent Mbps on one interface, including local transfers. Daily transfer sums measured bytes. The first sample, interface changes, elapsed times over 90 seconds and decreasing counters produce gaps. A measured interval is attributed to the day of its end. Household internet usage cannot be inferred by adding devices because a transfer can cross two of them. A provider quota is separate.
- Memory uses the system's available memory and binary gigabytes. Storage and transfer use decimal units. Disk usage reflects space unavailable to the current user on the selected filesystem. This includes space shared with other APFS volumes. Attached drives can appear in inventory independently of that meter.
- Raw samples expire after nine days at the collector's daily cleanup. Completed week summaries are cached for up to two minutes. Latest inventory and last-seen metadata remain in the private database. Removing a roster entry hides its history. Give a replacement device a new key.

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

Supported icons are `server`, `laptop`, `mini`, `screen`, `home`, `keyboard` and `cloud`. Optional `specs` fields are strings, listed in `fleet/configuration.py`. Omit `interface` to follow the default interface. Omit `activity` to disable input-idle measurement. Restart the collector after changing the roster. A saved provider reading is optional, for example `"quota": {"month":"2026-12","used_gb":40,"limit_gb":8000}`. It is displayed only for that month. There is no provider login or automatic quota sync.

## Additional machines

These setup instructions are for a separately authorized rollout. No remote installation occurs through the dashboard.

1. Apply the additive `fleet.0001_initial` migration on the target installation during a planned release. It creates two Fleet tables. Use the target's own roster with its own `local` machine. Run the collector independently of the Django web workers.
2. For remote POSTs, configure `FLEET_REPORT_HOST` with a single end-to-end private HTTPS hostname under `.ts.net`. The receiver checks the exact HTTPS host. The optional host accepts only `/fleet/report/`. It requires a private listener or proxy preserving that host and the verified HTTPS scheme. Restrict access to reporting devices. The setting does not configure the network, DNS, Tailscale, TLS, proxy or firewall. The normal public website rejects submissions.
3. Generate an independent high-entropy token for each reporter in a password manager, at least 32 random bytes. Store only its SHA-256 hex digest as `token_sha256` on the corresponding machine in the collector roster. Use `python -c 'import getpass,hashlib; print(hashlib.sha256(getpass.getpass("Device token: ").encode()).hexdigest())'` to compute it without recording the token in shell history. Remove or rotate the digest to revoke a reporter. A reporter cannot also own the local or Home Assistant slot.
4. The reporter needs only `fleet_agent/`, Python 3.11 or later and `python -m pip install -r fleet_agent/requirements.txt` in its own environment. Set `FLEET_ENDPOINT` to `https://receiver.example.ts.net/fleet/report/` with the actual private hostname, `FLEET_MACHINE` to the roster key and `FLEET_TOKEN` to the secret via protected service configuration. No Django password or Django secret belongs on the reporter. Only loopback testing permits plain HTTP.
5. From the directory containing `fleet_agent/`, use `python -m fleet_agent --once` for a smoke test and `python -m fleet_agent` for continuous reporting. Optional flags include `--mount /`, `--interface eth0` and `--activity`. Run activity sampling in the logged-in user's session. Clock synchronization matters. The receiver rejects samples over two minutes from its clock or from a future minute. Duplicate and older samples do not replace prior data. A report is at most 8 KiB. Failed samples are not queued or backfilled.

### Home Assistant OS

The collector can read selected [System Monitor](https://www.home-assistant.io/integrations/systemmonitor/) entities using the [Home Assistant REST API](https://contributors.home-assistant.io/core/internals/rest-api/). Add a machine with kind `home`. Enable the relevant sensors, then supply an optional top-level `home_assistant` section in the private roster.

```json
{
  "machine": "home",
  "url": "https://home.example.ts.net",
  "token": "replace privately",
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

Replace the examples with real entity IDs for a single disk and interface. Use cumulative byte counters for network input and output. The client reads individual configured entities over HTTPS, ignores stale values and does not follow redirects. Treat the Home Assistant token as sensitive even though this integration only performs reads.

## Verification

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test
node --experimental-default-type=module --test tests/*.test.mjs
```
