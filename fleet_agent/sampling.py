"""Local resource measurements for the central machine and the standalone agent."""

import ctypes
import os
import platform
import re
import time
from pathlib import Path

from .system import command, inventory


def active_minute():
    """Only return a boolean. No input events, app names or account details leave the device."""
    if platform.system() == "Darwin":
        state = command("/usr/sbin/ioreg", "-n", "Root", "-d", "1", "-k", "IOConsoleUsers")
        if '"CGSSessionScreenIsLocked"=Yes' in state:
            return False
        if '"kCGSSessionOnConsoleKey"=Yes' not in state:
            return None
        try:
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            idle = cg.CGEventSourceSecondsSinceLastEventType
            idle.argtypes = [ctypes.c_int32, ctypes.c_uint32]
            idle.restype = ctypes.c_double
            return idle(0, 0xffffffff) < 300
        except (OSError, AttributeError):
            return None
    session = os.environ.get("XDG_SESSION_ID")
    if session:
        locked = command("loginctl", "show-session", session, "-p", "LockedHint", "--value")
        if locked == "yes":
            return False
    ms = command("xprintidle")
    if ms.isdecimal():
        return int(ms) < 300000
    return None


def default_interface():
    if platform.system() == "Darwin":
        match = re.search(r"interface:\s+(\S+)", command("/sbin/route", "-n", "get", "default"))
        return match[1] if match else None
    try:
        for row in Path("/proc/net/route").read_text().splitlines():
            name, destination, *_ = row.split()
            if destination == "00000000":
                return name
    except (OSError, ValueError):
        pass
    return None


def network_delta(previous, current, elapsed):
    if not previous or not current or not 1 <= elapsed <= 90:
        return {}
    rx, tx = (new - old for new, old in zip(current, previous))
    if min(rx, tx) < 0:
        return {}
    return {"received": rx, "sent": tx, "interval": round(elapsed, 3)}


class Sampler:
    def __init__(self, *, interface=None, activity=False, mount="/"):
        import psutil
        self.ps = psutil
        self.interface = interface
        self.mount = mount
        self.activity = activity
        self.previous = None
        self.previous_time = 0
        self.device = None
        self.specs = {}
        self.next_scan = 0

    def sample(self):
        device = self.interface or default_interface()
        if device != self.device:
            self.previous = None
            self.device = device
            self.next_scan = 0
        if time.time() >= self.next_scan:
            self.specs = inventory(self.ps, device)
            self.next_scan = time.time() + 86400
        cpu = self.ps.cpu_percent(interval=0.3 if not self.previous_time else None)
        memory = self.ps.virtual_memory()
        disk = self.ps.disk_usage(self.mount)
        metrics = {
            "cpu": cpu, "memory_used": memory.total - memory.available,
            # APFS shares available space across the system and data volumes.
            "memory_total": memory.total, "disk_used": disk.total - disk.free, "disk_total": disk.total,
            "active": active_minute() if self.activity else None,
        }
        net = self.ps.net_io_counters(pernic=True, nowrap=False).get(device)
        now = time.time()
        counters = (net.bytes_recv, net.bytes_sent) if net else None
        metrics.update(network_delta(self.previous, counters, now - self.previous_time))
        self.previous, self.previous_time = counters, now
        return {"timestamp": int(now), "metrics": metrics, "inventory": self.specs}
