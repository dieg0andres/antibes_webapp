"""Reference copy of the unprivileged VPS reader. Run as a fixed SSH command.

Only the line "sample" is accepted. There is no shell, dynamic code, command
argument or writable state. The installed reader uses the same protocol.
"""

import json
import os
import platform
import select
import shutil
import sys
import time
from pathlib import Path


def ticks():
    with open("/proc/stat") as f:
        times = list(map(int, f.readline().split()[1:9]))
    return sum(times), times[3] + times[4]


def counters():
    root = Path("/sys/class/net/eth0/statistics")
    return [int((root / name).read_text()) for name in ("rx_bytes", "tx_bytes")]


def serve():
    os_name = platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "Virtual CPU")
    spec = {"processor": cpu[:160], "cores": str(os.cpu_count()), "architecture": platform.machine(),
            "kernel": platform.release(), "os": os_name, "source": "Restricted SSH", "interface": "eth0"}
    last, idle = ticks()
    time.sleep(0.3)
    while select.select([sys.stdin], [], [], 105)[0] and sys.stdin.readline(16) == "sample\n":
        new, new_idle = ticks()
        usage = (round(100 * (1 - (new_idle - idle) / (new - last)), 2)
                 if new > last and 0 <= new_idle - idle <= new - last else None)
        last, idle = new, new_idle
        mem = {row.split()[0]: int(row.split()[1]) * 1024
               for row in Path("/proc/meminfo").read_text().splitlines()
               if row.startswith(("MemTotal:", "MemAvailable:"))}
        size = mem["MemTotal:"]
        spec["ram"] = str(round(size / 2**30)) + " GB"
        disk = shutil.disk_usage("/")
        metrics = {"cpu": usage, "memory_used": size - mem["MemAvailable:"], "memory_total": size,
                   "disk_used": disk.total - disk.free, "disk_total": disk.total}
        now = time.time()
        print(json.dumps({"timestamp": int(now), "metrics": metrics, "inventory": spec,
                          "interface": "eth0", "counters": counters(), "counter_time": now}), flush=True)


if __name__ == "__main__":
    serve()
