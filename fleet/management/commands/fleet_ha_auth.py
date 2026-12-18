"""One-time Home Assistant authorization. Keep OAuth codes out of Django access logs."""

import base64
import hashlib
import json
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

import requests
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Link the collector to Home Assistant from a local browser."

    def add_arguments(self, parser):
        parser.add_argument("url")
        parser.add_argument("--token", action="store_true",
                            help="Use a Home Assistant profile token instead of OAuth.")

    def handle(self, *args, **options):
        origin = options["url"].rstrip("/")
        parts = urlsplit(origin)
        if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password
                or parts.path or parts.query or parts.fragment):
            raise CommandError("Use the HTTPS origin of Home Assistant.")
        destination = settings.FLEET_CONFIG.with_name("fleet_ha.json")
        if destination.exists():
            raise CommandError("Already paired. Revoke the old grant before replacing it.")
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")

        class Callback(BaseHTTPRequestHandler):
            timeout = 5

            def log_message(self, *args):
                pass

            def save(self, grant):
                with os.fdopen(os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                    json.dump({"url": origin, **grant}, f)
                self.redirect("/done")

            def do_POST(self):
                if (not options["token"] or self.path != "/link" or self.headers.get("Origin") != client[:-1]
                        or self.headers.get("Host") != urlsplit(client).netloc or destination.exists()
                        or self.headers.get_content_type() != "application/x-www-form-urlencoded"):
                    return self.send_error(403)
                try:
                    length = int(self.headers["Content-Length"])
                    if not 0 < length <= 4096:
                        return self.send_error(400)
                    form = parse_qs(self.rfile.read(length).decode(), max_num_fields=2)
                    token = form["token"][0].strip()
                    if form.get("state") != [state] or len(token) < 32 or not token.isascii():
                        return self.send_error(403)
                    check = requests.get(origin + "/api/", headers={"Authorization": "Bearer " + token},
                                         timeout=6, allow_redirects=False)
                    if check.status_code != 200 or not check.json().get("message"):
                        return self.send_error(403)
                    self.save({"token": token})
                except (KeyError, TypeError, ValueError, OSError, requests.RequestException):
                    self.send_error(502)

            def redirect(self, target):
                self.send_response(303)
                self.send_header("Location", target)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()

            def do_GET(self):
                if self.headers.get("Host") != urlsplit(client).netloc:
                    return self.send_error(403)
                path = urlsplit(self.path)
                if options["token"] and path.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Referrer-Policy", "same-origin")
                    self.send_header("Content-Security-Policy", "default-src 'none'; form-action 'self'; frame-ancestors 'none'")
                    self.end_headers()
                    self.wfile.write((
                        '<title>Fleet · Home Assistant</title><h1>Connect Home Assistant</h1>'
                        '<form method="post" action="/link" autocomplete="off">'
                        f'<input type="hidden" name="state" value="{state}">'
                        '<label>Fleet token <input name="token" type="password" autocomplete="new-password" required></label>'
                        '<button>Connect Fleet</button></form>'
                    ).encode())
                    return
                if path.path == "/":
                    return self.redirect(origin + "/auth/authorize?" + urlencode({
                        "client_id": client, "redirect_uri": client + "callback", "state": state,
                        "code_challenge": challenge, "code_challenge_method": "S256",
                    }))
                if path.path == "/done" and destination.exists():
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(b"Fleet is connected to Home Assistant. You can close this tab.")
                    self.server.finished = True
                    return
                query = parse_qs(path.query)
                if (options["token"] or path.path != "/callback" or query.get("state") != [state]
                        or not query.get("code") or destination.exists()):
                    return self.send_error(403)
                try:
                    response = requests.post(origin + "/auth/token", data={
                        "grant_type": "authorization_code", "code": query["code"][0],
                        "client_id": client, "code_verifier": verifier,
                    }, timeout=10, allow_redirects=False)
                    if response.status_code != 200:
                        return self.send_error(403)
                    refresh = response.json()["refresh_token"]
                    if not refresh or not isinstance(refresh, str):
                        raise ValueError
                    self.save({"client_id": client, "refresh_token": refresh})
                except (KeyError, TypeError, ValueError, OSError, requests.RequestException):
                    return self.send_error(502)

        with HTTPServer(("127.0.0.1", 0), Callback) as server:
            client = f"http://127.0.0.1:{server.server_port}/"
            self.stdout.write("Open this local pairing link in the browser signed into Home Assistant")
            self.stdout.write(client)
            server.finished = False
            server.timeout = 1
            deadline = time.monotonic() + 900
            while not server.finished and time.monotonic() < deadline:
                server.handle_request()
        if not destination.exists():
            raise CommandError("Pairing expired.")
        return "Home Assistant grant stored in the private Fleet folder."
