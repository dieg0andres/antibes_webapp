"""Read-only sampling for an attached SSH session. Requires only system Python.

The collector sends this module with system.py on hosts with an existing login.
The only accepted input is 'sample'. Disconnecting ends the sampler.
"""

import ctypes
import json
import os
import platform
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .system import command, default_interface, read, system_specs


def cpu_totals():
    """Cumulative busy and total ticks across all CPUs."""
    if platform.system() == "Darwin":
        # HOST_CPU_LOAD_INFO = 3. The fields are user, system, idle, nice.
        kernel = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        ticks = (ctypes.c_uint32 * 4)()
        count = ctypes.c_uint32(4)
        host = kernel.mach_host_self()
        try:
            if kernel.host_statistics(host, 3, ticks, ctypes.byref(count)):
                raise OSError("CPU counters unavailable")
        finally:
            task = ctypes.c_uint32.in_dll(kernel, "mach_task_self_")
            kernel.mach_port_deallocate(task, host)
        idle = ticks[2]
    else:
        with open("/proc/stat") as f:
            # guest and guest_nice already contribute to user and nice.
            ticks = [int(v) for v in f.readline().split()[1:9]]
        idle = ticks[3] + ticks[4]
    return sum(ticks) - idle, sum(ticks)


def cpu_percent(before, after):
    busy, total = after[0] - before[0], after[1] - before[1]
    if total > 0 and 0 <= busy <= total:
        return round(100 * busy / total, 2)
    return None


def memory():
    if platform.system() == "Darwin":
        total = int(command("/usr/sbin/sysctl", "-n", "hw.memsize"))
        vm = command("/usr/bin/vm_stat")
        pages = dict(re.findall(r"Pages (\w+):\s+(\d+)", vm))
        available = (int(pages["free"]) + int(pages["inactive"])) * os.sysconf("SC_PAGE_SIZE")
    else:
        fields = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+)", read("/proc/meminfo"), re.M))
        total = int(fields["MemTotal"]) * 1024
        available = int(fields["MemAvailable"]) * 1024
    return total - available, total


def traffic(interface):
    if not interface or not re.fullmatch(r"[\w.:-]+", interface):
        return None
    if platform.system() == "Darwin":
        for line in command("/usr/sbin/netstat", "-ibn", "-I", interface).splitlines():
            fields = line.split()
            if len(fields) >= 10 and fields[0] == interface and fields[2].startswith("<Link#"):
                rx, tx = fields[-5], fields[-2]
                if rx.isdecimal() and tx.isdecimal():
                    return int(rx), int(tx)
        return None
    stats = Path("/sys/class/net") / interface / "statistics"
    rx, tx = read(stats / "rx_bytes"), read(stats / "tx_bytes")
    return (int(rx), int(tx)) if rx.isdecimal() and tx.isdecimal() else None


def mac_active():
    console = command("/usr/sbin/ioreg", "-n", "Root", "-d", "1", "-k", "IOConsoleUsers")
    if '"CGSSessionScreenIsLocked"=Yes' in console:
        return False
    if '"kCGSSessionOnConsoleKey"=Yes' not in console:
        return None
    info = command("/usr/sbin/ioreg", "-r", "-c", "IOHIDSystem", "-d", "1")
    idle = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', info)
    return int(idle[1]) < 300 * 10**9 if idle else None


class Desktop:
    """Wayland idle notifications stay on the desktop. Only send an active flag."""

    def __init__(self):
        self.monitor = None
        self.active = None

    def close(self):
        if self.monitor is not None:
            self.monitor.terminate()
            self.monitor.wait(timeout=3)
            self.monitor.stdout.close()
            self.monitor = None
            self.active = None

    def sample(self):
        if platform.system() == "Darwin":
            return mac_active()
        runtime = Path("/run/user") / str(os.getuid())
        socket = runtime / "wayland-0"
        if self.monitor is not None and self.monitor.poll() is not None:
            self.close()
        if not socket.is_socket() or not shutil.which("swayidle"):
            return None
        if self.monitor is None:
            # An explicit empty config prevents running desktop power or lock actions.
            # Start unknown until a resume or a full idle period is observed.
            self.monitor = subprocess.Popen(
                ["swayidle", "-w", "-C", "/dev/null", "timeout", "300", "echo idle",
                 "resume", "echo active", "timeout", "15", "true", "resume", "echo active"],
                env={**os.environ, "XDG_RUNTIME_DIR": str(runtime), "WAYLAND_DISPLAY": socket.name},
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        stream = self.monitor.stdout
        if select.select([stream], [], [], 0)[0]:
            events = os.read(stream.fileno(), 8192).splitlines()
            if not events:
                self.close()
                return None
            self.active = events[-1] == b"active"
        locked = command("loginctl", "show-seat", "seat0", "-p", "ActiveSession", "--value")
        if locked and command("loginctl", "show-session", locked, "-p", "LockedHint", "--value") == "yes":
            return False
        return self.active


def unit_state(unit, *, kiosk=False):
    """Inspect a fixed unit. A launcher waiting for the site is not Chromium."""
    scope = ["--user"] if kiosk else []
    output = command("/usr/bin/systemctl", *scope, "show", unit,
                     "--property=LoadState,ActiveState,MainPID", timeout=2)
    fields = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    if fields.get("LoadState") != "loaded":
        return None
    state = fields.get("ActiveState")
    if state in ("failed", "inactive", "deactivating"):
        return "stopped"
    if state == "activating":
        return "starting"
    pid = fields.get("MainPID", "")
    if state not in ("active", "reloading") or not pid.isdecimal() or pid == "0":
        return None
    if kiosk:
        process = read(f"/proc/{pid}/comm")
        if process == "start-bridge.sh":
            return "waiting"
        if process not in ("chromium", "chromium-browse"):
            return None
    return "running"


def desktop_services():
    # Only send fixed labels and states, never browser URLs or launch arguments.
    if platform.system() == "Darwin":
        try:
            result = subprocess.run(
                ["/usr/bin/pgrep", "-x", "-P", "1", "-u", "root", "cloudflared"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2,
            )
            state = {0: "running", 1: "stopped"}.get(result.returncode)
        except (OSError, subprocess.SubprocessError):
            state = None
        return {"cloudflared": state}
    return {"chromium": unit_state("antibes-kiosk.service", kiosk=True)}


class NativeSampler:
    def __init__(self, activity=False):
        self.previous = None
        self.previous_time = 0
        self.interface = None
        self.next_inventory = 0
        self.desktop = Desktop() if activity else None

    def sample(self):
        interface = default_interface()
        used, total = memory()
        inventory = None
        if time.time() >= self.next_inventory or interface != self.interface:
            inventory = system_specs(interface, total, os.cpu_count(), os.cpu_count())
            inventory["source"] = "Read over SSH"
            self.next_inventory = time.time() + 86400
            self.interface = interface
        disk = shutil.disk_usage("/")
        if not self.previous or not 0 < time.time() - self.previous_time <= 90:
            self.previous = cpu_totals()
            time.sleep(0.3)
        current = cpu_totals()
        metrics = {
            "cpu": cpu_percent(self.previous, current),
            "memory_used": used, "memory_total": total,
            "disk_used": disk.total - disk.free, "disk_total": disk.total,
            "active": self.desktop.sample() if self.desktop else None,
        }
        counters = traffic(interface)
        self.previous_time = time.time()
        self.previous = current
        return {"timestamp": int(self.previous_time), "metrics": metrics, "inventory": inventory,
                "services": desktop_services(),
                "interface": interface, "counters": counters, "counter_time": self.previous_time}

    def close(self):
        if self.desktop:
            self.desktop.close()


def serve():
    sampler = NativeSampler("--activity" in sys.argv)
    try:
        while select.select([sys.stdin], [], [], 105)[0] and sys.stdin.readline() == "sample\n":
            print(json.dumps(sampler.sample(), allow_nan=False), flush=True)
    finally:
        sampler.close()


if __name__ == "__main__":
    serve()
