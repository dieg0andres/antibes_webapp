"""Poll a verified Tailscale peer. Only the foreground collector opens SSH."""

import json
import os
import select
import shlex
import subprocess
import time
from functools import lru_cache
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path

from django.conf import settings

from fleet_agent import native
from fleet_agent.sampling import network_delta

TAILNET = IPv4Network("100.64.0.0/10")


def online_addresses(state):
    addresses = {}
    for peer in (state.get("Peer") or {}).values():
        if peer.get("Online") is not True or not peer.get("ID"):
            continue
        for ip in peer.get("TailscaleIPs") or ():
            if ":" not in ip and IPv4Address(ip) in TAILNET:
                addresses[peer["ID"]] = ip
                break
    return addresses


@lru_cache(maxsize=1)
def sampler_source():
    # Run these two reviewed modules as one stdlib-only script in memory.
    folder = Path(native.__file__).parent
    return "\n".join((folder / name).read_text("utf-8") for name in ("system.py", "native.py"))


def ssh_command(config, address):
    if IPv4Address(address) not in TAILNET:
        raise ValueError("Expected a Tailscale address.")
    args = [
        "/usr/bin/ssh", "-F", "/dev/null", "-T", "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
        "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no",
        "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
        "-o", "IdentitiesOnly=yes", "-o", "HostKeyAlias=" + config["host_key"],
        "-l", config["user"],
    ]
    if config.get("pinned"):
        hosts = settings.FLEET_CONFIG.with_name("fleet_known_hosts")
        args.extend(["-o", "UserKnownHostsFile=" + str(hosts), "-o", "GlobalKnownHostsFile=none"])
    if config.get("identity"):
        args.extend(["-i", str(settings.FLEET_CONFIG.parent / config["identity"])])
    if config.get("restricted"):
        # The server forces the command for this key. No client-supplied program.
        return [*args, address, "fleet-read"]
    command = "exec /usr/bin/python3 -IBu -c " + shlex.quote(sampler_source())
    return [*args, address, command + (" --activity" if config.get("activity") else "")]


def read_reply(stream):
    deadline = time.monotonic() + 30
    data = bytearray()
    while len(data) <= 8192:
        if not select.select([stream], [], [], max(0, deadline - time.monotonic()))[0]:
            raise TimeoutError
        chunk = os.read(stream.fileno(), 8193 - len(data))
        if not chunk:
            raise ConnectionError
        data.extend(chunk)
        if data.endswith(b"\n") and len(data) <= 8192:
            result = json.loads(data)
            if isinstance(result, dict):
                return result
            break
    raise ValueError("Malformed Fleet reply.")


class SSHSource:
    def __init__(self, config):
        self.config = config
        self.process = self.address = self.previous = None
        self.last = 0

    def close(self):
        self.previous = None
        process, self.process = self.process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()

    def unpack(self, response):
        interface = response.pop("interface", None)
        counters = response.pop("counters", None)
        stamp = response.pop("counter_time", None)
        metrics = response.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError
        if not self.config.get("activity"):
            metrics.pop("active", None)
        if counters is not None:
            if (not isinstance(counters, list) or len(counters) != 2
                    or any(type(v) is not int or not 0 <= v < 2**64 for v in counters)
                    or not isinstance(interface, str) or type(stamp) not in (int, float)
                    or not 0 < stamp < 10**11):
                raise ValueError
            if self.previous and self.previous[0] == interface:
                metrics.update(network_delta(self.previous[1], counters, stamp - self.previous[2]))
            self.previous = (interface, counters, stamp)
        else:
            self.previous = None
        return response

    def sample(self, address):
        if not address:
            self.close()
            return None
        if (self.address != address or self.process is None or self.process.poll() is not None
                or time.time() - self.last > 95):
            self.close()
            self.address = address
            self.process = subprocess.Popen(
                ssh_command(self.config, address), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, bufsize=0,
            )
        try:
            self.process.stdin.write(b"sample\n")
            result = self.unpack(read_reply(self.process.stdout))
            self.last = time.time()
            return result
        except (ValueError, OSError, RecursionError):
            self.close()
            raise
