"""Run on a reporting machine, separately from Django."""

import argparse
import json
import os
import sys
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .sampling import Sampler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def send(url, key, token, payload):
    target = urlsplit(url)
    local = target.hostname in {"127.0.0.1", "localhost", "::1"}
    if (not target.hostname or target.username or target.password or target.query or target.fragment
            or target.path != "/fleet/report/" or len(token) < 32
            or not ((target.scheme == "https" and target.hostname.endswith(".ts.net"))
                    or (local and target.scheme == "http"))):
        raise ValueError("Check Fleet endpoint and device credential.")
    request = Request(url, data=json.dumps(payload, allow_nan=False).encode(), headers={
        "Content-Type": "application/json", "X-Fleet-Machine": key,
        "Authorization": "Bearer " + token,
    })
    with build_opener(ProxyHandler({}), NoRedirect).open(request, timeout=10) as response:
        if response.status != 204:
            raise ValueError("Report rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activity", action="store_true", help="Estimate interactive time")
    parser.add_argument("--interface", help="Single network interface, e.g. en0 or eth0")
    parser.add_argument("--mount", default="/")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    url, key, token = [os.environ.get(k) for k in ("FLEET_ENDPOINT", "FLEET_MACHINE", "FLEET_TOKEN")]
    if not (url and key and token):
        parser.error("Set FLEET_ENDPOINT, FLEET_MACHINE and FLEET_TOKEN.")
    sampler = Sampler(activity=args.activity, interface=args.interface, mount=args.mount)
    while True:
        start = time.monotonic()
        try:
            send(url, key, token, sampler.sample())
        except (OSError, ValueError) as exc:
            print(f"Fleet reporting failed ({type(exc).__name__}).", file=sys.stderr)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(1, 60 - (time.monotonic() - start)))


if __name__ == "__main__":
    sys.exit(main())
