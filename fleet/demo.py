"""Development-only examples, generated in memory and never written to Fleet history."""

import math
import random

from django.utils import timezone

from .history import BINS, dates, timestamp

EXAMPLES = (
    ("Antibes Pi 5", "server", "Debian 12", "Arm Cortex-A76", 4, 16, 512),
    ("MacBook Pro", "laptop", "macOS 15", "Intel Core i9", 8, 32, 1000),
    ("Mac Mini", "mini", "macOS 15", "Intel Core i7", 6, 64, 512),
    ("Home Assistant", "home", "Home Assistant OS", "Arm Cortex-A76", 4, 4, 64),
    ("Pi Display", "screen", "Linux", "Arm Cortex-A72", 4, 4, 32),
    ("Pi 500", "keyboard", "Linux", "Arm Cortex-A76", 4, 8, 64),
    ("Hostinger VPS", "cloud", "Ubuntu 24.04", "Virtual CPU", 4, 16, 200),
)


def demonstration():
    now = timezone.now()
    stamp = timestamp(now)
    days, _ = dates(now)
    machines = []
    rng = random.Random(42)
    for index, (name, kind, os_name, cpu, cores, ram, storage) in enumerate(EXAMPLES):
        disk = (30, 64, 39, 19, 89, 28, 51)[index]
        memory = rng.randint(24, 78)
        active = kind in {"laptop", "mini", "keyboard"}
        offline = kind == "keyboard"
        late = kind == "home"
        week = []
        for j, day in enumerate(days):
            if offline and j == 5:
                week.append(None)
                continue
            minutes = rng.randint(310, 900) if active else day["minutes"]
            week.append({"observed": minutes, "tracked": minutes if active else 0,
                         "active": rng.randint(0, minutes) if active else None,
                         "cpu": rng.randrange(3, 40), "cpu_minutes": minutes,
                         "received": rng.randrange(10**8, 10**10), "sent": rng.randrange(10**8, 10**9),
                         "seconds": minutes * 60})
        trend = []
        for i in range(BINS):
            level = (12, 27, 43, 8, 19, 6, 5)[index]
            trend.append({
                "cpu": max(1, level + rng.randrange(-5, 6) + 26 * max(0, math.sin(i / 5 + index))**9),
                "mem": memory + 4 * math.cos(i / 6), "disk": disk - (i < 44),
                "down": rng.random() * 4, "up": rng.random() * 1.6,
            })
        current = trend[-1]
        if offline:
            trend[-8:] = [None] * 8
        machines.append({
            "key": kind, "name": name, "kind": kind, "location": "hosted" if kind == "cloud" else "home",
            "hostname": f"example-{kind}", "ip": f"192.0.2.{10+index}",
            "specs": {"os": os_name, "processor": cpu, "cores": str(cores), "ram": f"{ram} GB",
                      "model": name, "graphics": "Integrated" if kind != "cloud" else "",
                      "clock": "2.40 GHz rated" if cpu.startswith("Arm") else "", "source": "Example inventory"},
            "online": not offline, "seen": stamp - (7200 if offline else 0), "checked": stamp,
            "reported": stamp - (7200 if offline else 780 if late else 15),
            "now": None if offline or late else {
                "cpu": current["cpu"], "down": current["down"], "up": current["up"],
                "mem": [round(current["mem"] / 100 * ram * 2**30), ram * 2**30],
                "disk": [round(storage * 10**9 * disk / 100), storage * 10**9],
            },
            "trend": trend, "hour": [None] * 60 if offline else trend[-60:],
            "today": rng.randrange(10**8, 10**10), "today_seconds": 7200, "week": week,
            "quota": {"limit_gb": 16000, "used_gb": 1.6} if kind == "cloud" else None,
        })
        services = {
            "server": {"gunicorn": "running", "nginx": "running", "collector": "running"},
            "mini": {"cloudflared": "running"},
            "screen": {"chromium": "waiting"}, "keyboard": {"chromium": None},
        }.get(kind)
        if services:
            machines[-1].update(services=services, services_at=None if offline else stamp - 15)
    return {"machines": machines, "days": days, "as_of": stamp,
            "timezone": timezone.get_current_timezone_name(), "demo": True}
