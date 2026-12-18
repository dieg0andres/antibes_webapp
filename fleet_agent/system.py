"""Read a deliberately small subset of the hardware inventory. No serial numbers."""

import json
import platform
import re
import subprocess
from pathlib import Path


def command(*args, timeout=5):
    try:
        return subprocess.run(args, capture_output=True, check=True, timeout=timeout,
                              encoding="utf-8", errors="replace").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def read(path):
    try:
        return Path(path).read_text().strip("\0\n ")
    except (OSError, UnicodeError):
        return ""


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


def mac_inventory():
    def sysctl(key):
        return command("/usr/sbin/sysctl", "-n", key)

    brand = sysctl("machdep.cpu.brand_string").replace("(R)", "").replace("(TM)", "")
    result = {
        "model": sysctl("hw.model"), "processor": brand.split(" CPU")[0],
        "os": "macOS " + command("/usr/bin/sw_vers", "-productVersion"),
        "release": "Build " + command("/usr/bin/sw_vers", "-buildVersion"),
        "cores": sysctl("hw.physicalcpu"), "threads": sysctl("hw.logicalcpu")
    }
    speed = re.search(r"@\s*([\d.]+)\s*GHz", brand)
    if speed:
        result["clock"] = speed[1] + " GHz base"
    displays = command("/usr/sbin/system_profiler", "SPDisplaysDataType", "-json", timeout=20)
    if displays:
        adapters = json.loads(displays).get("SPDisplaysDataType", [])
        adapters = [a for a in adapters if a.get("sppci_model")]
        adapters.sort(key=lambda a: bool(a.get("spdisplays_vram")), reverse=True)
        if adapters:
            result["graphics"] = adapters[0]["sppci_model"]
            result["vram"] = adapters[0].get("spdisplays_vram")
            if len(adapters) > 1:
                result["secondary"] = adapters[1]["sppci_model"]
    return result


def linux_inventory():
    try:
        release = platform.freedesktop_os_release()
    except (AttributeError, OSError):
        release = {}
    model = read("/proc/device-tree/model") or read("/sys/class/dmi/id/product_name")
    result = {"model": model, "os": release.get("PRETTY_NAME", "Linux"),
              "release": release.get("VERSION_CODENAME", "").capitalize()}
    cpu = re.search(r"^model name\s*:\s*(.+)$", read("/proc/cpuinfo"), re.MULTILINE)
    if cpu:
        result["processor"] = cpu[1]
    freq = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")
    if freq.isdecimal():
        result["clock"] = f"{int(freq)/1e6:.2f} GHz max"
    if model.startswith(("Raspberry Pi 5 ", "Raspberry Pi 500")):
        result.update(processor="Arm Cortex-A76", graphics="VideoCore VII")
    elif model.startswith("Raspberry Pi 4"):
        result.update(processor="Arm Cortex-A72", graphics="VideoCore VI")
    else:
        for line in command("lspci").splitlines():
            if re.search("VGA compatible controller|3D controller|Display controller", line):
                result["graphics"] = line.split(": ")[-1]
                break
    sizes = command("lsblk", "-bndo", "TYPE,SIZE")
    disks = [int(size) for size in re.findall(r"^disk\s+(\d+)$", sizes, re.MULTILINE)]
    if disks:
        result["drives"] = " + ".join(
            f"{s/1e12:g} TB" if s % 10**12 == 0 else f"{s/1e9:.0f} GB" for s in disks)
    return result


def system_specs(interface, memory, physical, logical):
    result = mac_inventory() if platform.system() == "Darwin" else linux_inventory()
    result.update(architecture=platform.machine(), kernel=platform.release(),
                  ram=f"{round(memory / 2**30)} GB",
                  interface=interface, source="Machine report")
    for label, count in [("cores", physical), ("threads", logical)]:
        if not result.get(label) and count:
            result[label] = str(count)
    version = command("tailscale", "version").splitlines()
    if version:
        result["tailscale"] = version[0]
    return {k: v[:160] for k, v in result.items() if v}


def inventory(psutil, interface):
    return system_specs(interface, psutil.virtual_memory().total,
                        psutil.cpu_count(logical=False), psutil.cpu_count())
