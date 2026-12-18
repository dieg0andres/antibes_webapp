"""Poll existing Tailscale peers and optional Home Assistant system sensors."""

import json
import re
import subprocess
from datetime import timedelta
from ipaddress import ip_address
from urllib.parse import urlsplit

import requests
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


class HomeAssistant:
    """Read just the explicitly mapped entities. Never request the full household state."""

    def __init__(self, config):
        self.url = config["url"].rstrip("/")
        if urlsplit(self.url).scheme != "https":
            raise ValueError("Home Assistant needs HTTPS.")
        self.token = config["token"]
        self.entities = config["entities"]
        self.previous = None
        self.time = 0

    def read(self, field, now):
        entity = self.entities.get(field)
        if not entity or not re.fullmatch(r"sensor\.[a-z0-9_]+", entity):
            return None
        response = requests.get(f"{self.url}/api/states/{entity}",
                                headers={"Authorization": "Bearer " + self.token},
                                allow_redirects=False, timeout=4)
        if response.status_code != 200:
            return None
        value = response.json()
        stamp = parse_datetime(value.get("last_reported") or value.get("last_updated") or "")
        if not stamp or not timezone.is_aware(stamp) or abs(now - stamp) > timedelta(minutes=3):
            return None
        try:
            number = float(value["state"])
            unit = value["attributes"]["unit_of_measurement"]
            if field == "cpu":
                return number if unit == "%" and 0 <= number <= 100 else None
            return round(number * SIZES[unit.upper()])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    def sample(self, now):
        metrics = {"cpu": self.read("cpu", now)}
        for resource in ("memory", "disk"):
            used = self.read(resource + "_used", now)
            free = self.read(resource + "_free", now)
            if None not in (used, free):
                metrics[resource + "_used"] = used
                metrics[resource + "_total"] = used + free
        rx, tx = self.read("received", now), self.read("sent", now)
        counters = (rx, tx) if None not in (rx, tx) else None
        metrics.update(network_delta(self.previous, counters, now.timestamp() - self.time))
        self.previous, self.time = counters, now.timestamp()
        if all(value is None for value in metrics.values()):
            return None
        return {"timestamp": int(now.timestamp()), "metrics": metrics}
