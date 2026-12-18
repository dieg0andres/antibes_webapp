"""Exercise host validation with the same settings that Django loads at startup."""

import os
from runpy import run_path
from unittest.mock import patch

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase


def web_settings(**environment):
    # The test runner forces DEBUG off and adds testserver. Read the actual
    # defaults in isolation, without reloading the developer's .env.
    with patch.dict(os.environ), patch("environ.Env.read_env"):
        os.environ.pop("DJANGO_DEBUG", None)
        os.environ.pop("BRIDGE_DISPLAY_HOST", None)
        os.environ.update(environment)
        values = run_path(str(settings.BASE_DIR / "config" / "settings.py"))
    return {key: values[key] for key in ("DEBUG", "ALLOWED_HOSTS", "BRIDGE_DISPLAY_HOST")}


class WebSettingsTests(SimpleTestCase):
    def test_safe_defaults_and_plain_error_pages(self):
        config = web_settings()
        self.assertIs(config["DEBUG"], False)
        self.assertEqual(config["ALLOWED_HOSTS"], ["app.antibesln.com"])
        with self.settings(**config):
            response = self.client.get("/missing/", HTTP_HOST="app.antibesln.com")
            self.assertNotContains(response, "URLconf", status_code=404)
            self.assertNotContains(response, "personal_finance", status_code=404)

    def test_production_accepts_the_public_display_and_rejects_untrusted_hosts(self):
        config = web_settings(DJANGO_DEBUG="False", BRIDGE_DISPLAY_HOST="app.antibesln.com")
        self.assertIs(config["DEBUG"], False)
        self.assertEqual(config["ALLOWED_HOSTS"], ["app.antibesln.com"])
        with self.settings(**config):
            response = self.client.get("/bridge/enhanced/", HTTP_HOST="app.antibesln.com:443")
            self.assertContains(response, "Bridge Enhanced")
            for host in (
                "app.antibesln.com.example.org", "sub.app.antibesln.com", "example.org",
                "localhost", "127.0.0.1", "[::1]", "192.0.2.1:8000",
            ):
                with self.subTest(host=host):
                    response = self.client.get("/", HTTP_HOST=host)
                    self.assertNotContains(response, "DisallowedHost", status_code=400)

    def test_production_error_hides_exception_details(self):
        config = web_settings(BRIDGE_DISPLAY_HOST="app.antibesln.com")
        self.client.raise_request_exception = False
        with self.settings(**config), patch(
            "main.bridge_enhanced._dashboard_assets", side_effect=RuntimeError("private detail")
        ):
            response = self.client.get("/bridge/enhanced/", HTTP_HOST="app.antibesln.com")
            self.assertNotContains(response, "private detail", status_code=500)
            self.assertNotContains(response, "Traceback", status_code=500)

    def test_local_debug_keeps_loopback_previews(self):
        config = web_settings(DJANGO_DEBUG="True")
        self.assertIs(config["DEBUG"], True)
        with self.settings(**config, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH=""):
            for host in ("127.0.0.1:8000", "localhost:8001", "[::1]:8002"):
                with self.subTest(host=host):
                    self.assertContains(self.client.get("/", HTTP_HOST=host), "App directory")
            with self.assertLogs("django.security.DisallowedHost", level="ERROR"):
                self.assertEqual(self.client.get("/", HTTP_HOST="unlisted.example.org").status_code, 400)

    def test_separate_display_host_is_exact(self):
        config = web_settings(BRIDGE_DISPLAY_HOST=" Display.Example.org ")
        with self.settings(**config):
            url = "/bridge/enhanced/"
            self.assertContains(self.client.get(url, HTTP_HOST="display.example.org"), "Bridge Enhanced")
            self.assertEqual(self.client.get(url, HTTP_HOST="app.antibesln.com").status_code, 403)
            self.assertEqual(self.client.get(url, HTTP_HOST="other.display.example.org").status_code, 400)

    def test_display_configuration_cannot_widen_host_access(self):
        for host in ("*", ".example.org", "*.example.org", "https://example.org", "example.org:443"):
            with self.subTest(host=host), self.assertRaisesMessage(ImproperlyConfigured, "BRIDGE_DISPLAY_HOST"):
                web_settings(BRIDGE_DISPLAY_HOST=host)
