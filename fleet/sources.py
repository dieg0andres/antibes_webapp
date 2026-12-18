"""Poll existing Tailscale peers and optional Home Assistant system sensors."""

import json
import re
import subprocess
import time
from datetime import timedelta
from ipaddress import ip_address
from urllib.parse import urlsplit

import requests
from django.conf import settings
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from fleet_agent.sampling import network_delta

from .models import Machine


def status():
    raw = subprocess.run(["tailscale", "status", "--json"], capture_output=True,
                         check=True, timeout=10, text=True)
    data = json.loads(raw.stdout)
    if data.get("BackendState") != "Running":
        raise ValueError("Tailscale unavailable")
    return data


def sync(roster, data, now):
    peers = [data["Self"], *(data.get("Peer") or {}).values()]
    by_node = {peer["ID"]: peer for peer in peers if peer.get("ID")}
    for key, config in roster.items():
        peer = by_node.get(config.get("node"))
        if not peer:
            # Losing visibility is different from a confirmed disconnect.
            Machine.objects.filter(pk=key).update(online=None, checked_at=now)
            continue
        online = peer.get("Online")
        values = {"online": online if type(online) is bool else None, "checked_at": now}
        for address in peer.get("TailscaleIPs") or []:
            if ip_address(address).version == 4:
                values["address"] = address
                break
        row, _ = Machine.objects.get_or_create(key=key)
        seen = peer.get("LastSeen") or ""
        seen = None if seen.startswith("0001-") else parse_datetime(seen)
        if online:
            values["last_seen"] = now
        elif seen and timezone.is_aware(seen) and seen <= now and (not row.last_seen or seen > row.last_seen):
            values["last_seen"] = seen
        Machine.objects.filter(pk=key).update(**values)


SIZES = {"B": 1, "KB": 1000, "MB": 10**6, "GB": 10**9, "TB": 10**12,
         "KIB": 1024, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40}
SENSORS = {"cpu", "memory_used", "memory_free", "disk_used", "disk_free", "received", "sent"}
# Read all seven live states in one call. A per-entity REST response may cache
# the timestamp when the same free-space value is reported again.
SENSOR_TEMPLATE = """{% set rows = namespace(values={}) %}
{% for name, entity in sensors.items() %}
{% set s = states[entity] %}
{% if s is not none and s is defined %}
{% set rows.values = dict(rows.values, **{name: [s.state, s.attributes.get('unit_of_measurement'), (s.last_reported | default(s.last_updated)).isoformat()]}) %}
{% endif %}
{% endfor %}
{{ rows.values | to_json }}"""


class HomeAssistant:
    """Read just the explicitly mapped entities. Never request the full household state."""

    def __init__(self, config):
        self.url = config["url"].rstrip("/")
        target = urlsplit(self.url)
        if (target.scheme != "https" or not target.hostname or target.username or target.password
                or target.path or target.query or target.fragment):
            raise ValueError("Home Assistant needs an HTTPS origin.")
        self.token = config.get("token")
        self.expires = None
        self.entities = {field: entity for field, entity in config["entities"].items()
                         if field in SENSORS and isinstance(entity, str)
                         and re.fullmatch(r"sensor\.[a-z0-9_]+", entity)}
        self.previous = None
        self.time = 0

    def authorize(self):
        if self.token and (self.expires is None or time.monotonic() < self.expires):
            return
        grant = json.loads(settings.FLEET_CONFIG.with_name("fleet_ha.json").read_text("utf-8"))
        if grant["url"] != self.url:
            raise ValueError("Unexpected Home Assistant origin.")
        if grant.get("token"):
            self.token = grant["token"]
            return
        response = requests.post(self.url + "/auth/token", data={
            "client_id": grant["client_id"], "refresh_token": grant["refresh_token"],
            "grant_type": "refresh_token",
        }, timeout=5, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError("Home Assistant authorization failed.")
        result = response.json()
        self.expires = time.monotonic() + max(0, int(result["expires_in"]) - 60)
        self.token = result["access_token"]

    def readings(self):
        response = requests.post(
            self.url + "/api/template", headers={"Authorization": "Bearer " + self.token},
            json={"template": SENSOR_TEMPLATE, "variables": {"sensors": self.entities}},
            allow_redirects=False, timeout=6,
        )
        if response.status_code in (401, 403):
            if self.expires is not None:
                self.token = None
            raise ValueError("Home Assistant authorization failed.")
        if response.status_code != 200:
            raise ValueError("Could not read Home Assistant sensors.")
        rows = response.json()
        if not isinstance(rows, dict):
            raise ValueError("Malformed Home Assistant response.")
        return rows

    @staticmethod
    def value(field, row, now):
        try:
            if not isinstance(row, list) or len(row) != 3 or not isinstance(row[1], str):
                return None
            raw, unit, when = row
            stamp = parse_datetime(when)
            if not stamp or not timezone.is_aware(stamp) or abs(now - stamp) > timedelta(minutes=3):
                return None
            number = float(raw)
            if number < 0:
                return None
            if field == "cpu":
                return number if unit == "%" and 0 <= number <= 100 else None
            return round(number * SIZES[unit.upper()])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    def sample(self, now):
        self.authorize()
        readings = self.readings()
        values = {k: self.value(k, readings.get(k), now) for k in self.entities}
        metrics = {"cpu": values.get("cpu")}
        for resource in ("memory", "disk"):
            used = values.get(resource + "_used")
            free = values.get(resource + "_free")
            if None not in (used, free):
                metrics[resource + "_used"] = used
                metrics[resource + "_total"] = used + free
        rx, tx = values.get("received"), values.get("sent")
        counters = (rx, tx) if None not in (rx, tx) else None
        metrics.update(network_delta(self.previous, counters, now.timestamp() - self.time))
        self.previous, self.time = counters, now.timestamp()
        if all(value is None for value in metrics.values()):
            return None
        return {"timestamp": int(now.timestamp()), "metrics": metrics}
