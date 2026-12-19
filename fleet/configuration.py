"""Explicit roster kept outside version control. Never serialize the raw config."""

import json
import math
import re
from datetime import date

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from .services import SERVICE_IDS

KINDS = {"laptop", "mini", "screen", "server", "home", "cloud", "keyboard"}
SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,49}")
HOST_KEY = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,252}")
SPECS = {
    "processor", "cores", "threads", "clock", "boost", "graphics", "secondary",
    "os", "release", "architecture", "kernel", "model", "ram", "drives", "vram",
    "tailscale", "source", "interface",
}


def configuration():
    try:
        cfg = settings.FLEET_CONFIG.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"machines": {}}
    try:
        cfg = json.loads(cfg)
        nodes = set()
        tokens = set()
        for key, m in cfg["machines"].items():
            if (not SLUG.fullmatch(key) or m["kind"] not in KINDS
                    or not isinstance(m["name"], str) or not m["name"].strip()):
                raise ValueError
            if not isinstance(m.get("hostname", ""), str):
                raise ValueError
            services = m.get("services", [])
            if (not isinstance(services, list)
                    or any(not isinstance(s, str) or s not in SERVICE_IDS for s in services)
                    or len(services) != len(set(services))
                    or (services and key != cfg.get("local") and "ssh" not in m)):
                raise ValueError
            specs = m.get("specs", {})
            if specs.keys() - SPECS or any(not isinstance(s, str) for s in specs.values()):
                raise ValueError
            if "quota" in m:
                quota = m["quota"]
                if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", quota["month"]):
                    raise ValueError
                if "as_of" in quota and date.fromisoformat(quota["as_of"]).strftime("%Y-%m") != quota["month"]:
                    raise ValueError
                for field in ("limit_gb", "used_gb"):
                    amount = quota[field]
                    if type(amount) not in (float, int) or not 0 <= amount <= 10**12 or not math.isfinite(amount):
                        raise ValueError
                if not quota["limit_gb"]:
                    raise ValueError
            if m.get("location", "home") not in ("home", "hosted"):
                raise ValueError
            if m.get("node"):
                if not isinstance(m["node"], str) or m["node"] in nodes:
                    raise ValueError
                nodes.add(m["node"])
            token = m.get("token_sha256")
            if "ssh" in m:
                ssh = m["ssh"]
                if (not m.get("node") or token
                        or ssh.keys() - {"host_key", "user", "identity", "activity", "restricted", "pinned"}
                        or not HOST_KEY.fullmatch(ssh["host_key"])
                        or not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", ssh["user"])
                        or any(type(ssh.get(k, False)) is not bool for k in ("activity", "restricted", "pinned"))
                        or ("identity" in ssh and not re.fullmatch(r"fleet_[a-z0-9_-]+", ssh["identity"]))
                        or (ssh.get("restricted") and not ssh.get("identity"))
                        or (ssh.get("restricted") and ssh.get("activity")
                            and m["kind"] not in {"laptop", "mini", "keyboard"})):
                    raise ValueError
            if token:
                if not re.fullmatch(r"[a-f0-9]{64}", token) or token in tokens:
                    raise ValueError
                tokens.add(token)
        local = cfg.get("local")
        home = cfg.get("home_assistant", {}).get("machine")
        if local and home == local:
            raise ValueError
        for source in (local, home):
            if source and (cfg["machines"][source].get("token_sha256") or "ssh" in cfg["machines"][source]):
                raise ValueError  # Exactly one writer per machine.
        return cfg
    except (KeyError, ValueError, AttributeError, TypeError):
        raise ImproperlyConfigured("Invalid Fleet roster. Check machine keys, nodes and data sources.") from None
