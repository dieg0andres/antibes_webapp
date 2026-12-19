import json
import re
from pathlib import Path
from shutil import copy
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings
from django.urls import NoReverseMatch, reverse

from main.bridge_enhanced import ASSET_ROOT


# Let the test hosts reach Bridge's own display checks after Django validates Host.
@override_settings(
    SECURE_SSL_REDIRECT=False,
    BRIDGE_DISPLAY_HOST="",
    ALLOWED_HOSTS=["127.0.0.1", "localhost", "display.example.org", "other.example.org"],
)
class EnhancedBridgeTests(SimpleTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8000"

    def test_versioned_styles_and_import_map_cover_nested_modules(self):
        response = self.client.get(reverse("bridge_enhanced"))
        html = response.content.decode()
        version = response.context["version"]
        self.assertRegex(version, r"^[0-9a-f]{16}$")
        entry = f'<script type="module" src="/static/main/js/bridge_enhanced.js?v={version}">'
        self.assertLess(html.index('<script type="importmap">'), html.index(entry))
        mapping = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
        imports = json.loads(mapping.group(1))["imports"]
        for module in ("clocks", "world", "calendar", "weather", "glance", "stocks", "clock_dials", "clock_type", "remote"):
            url = f"/static/main/js/bridge_{module}.js"
            self.assertEqual(imports[url], f"{url}?v={version}")
        styles = re.findall(r'<link rel="stylesheet" href="([^"]+)">', html)
        self.assertEqual(styles, [
            f"/static/main/css/bridge_{name}.css?v={version}"
            for name in ("enhanced", "clocks", "clock_dials", "clock_type", "world", "weather", "glance", "remote")
        ])

    def test_only_content_changes_rotate_the_asset_version_on_reload(self):
        def version():
            return self.client.get(reverse("bridge_enhanced")).context["version"]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for kind in ("css", "js"):
                (root / kind).mkdir()
                for asset in (ASSET_ROOT / kind).glob(f"bridge_*.{kind}"):
                    copy(asset, root / kind)
            original = version()
            with patch("main.bridge_enhanced.ASSET_ROOT", root):
                self.assertEqual(version(), original)
                for path in ("js/bridge_clock_dials.js", "css/bridge_weather.css", "js/bridge_enhanced.js"):
                    with self.subTest(path=path):
                        asset = root / path
                        before = version()
                        asset.write_bytes(asset.read_bytes() + b"/* updated */")
                        self.assertNotEqual(version(), before)

    def test_retired_dashboards_are_unavailable(self):
        for name in ("pay_mortgage", "bridge"):
            with self.subTest(name=name):
                self.assertEqual(self.client.get(f"/{name}/").status_code, 404)
                with self.assertRaises(NoReverseMatch):
                    reverse(name)

    @patch("main.bridge_enhanced.build_balance_context", return_value={"refresh_at": 123})
    def test_dashboard_embeds_balance_from_same_origin(self, build):
        url = reverse("bridge_enhanced")
        balance_url = reverse("bridge_balance")
        self.assertEqual(url, "/bridge/enhanced/")
        self.assertEqual(balance_url, "/bridge/enhanced/balance/")
        display = self.client.get(url)
        self.assertContains(display, f'src="{balance_url}"')
        self.assertEqual(display["X-Frame-Options"], "DENY")
        self.assertIn("no-store", display["Cache-Control"])
        build.assert_not_called()
        balance = self.client.get(balance_url)
        self.assertContains(balance, 'data-refresh-at="123"')
        self.assertEqual(balance["X-Frame-Options"], "SAMEORIGIN")
        self.assertIn("no-store", balance["Cache-Control"])
        build.assert_called_once_with()

    def test_glance_opens_the_dashboard_with_its_own_feature_selected(self):
        url = reverse("bridge_glance")
        self.assertEqual(url, "/bridge/enhanced/glance/")
        response = self.client.get(url)
        self.assertRedirects(response, reverse("bridge_enhanced") + "#glance")
        self.assertIn("no-store", response["Cache-Control"])

    def test_local_only_by_default_and_read_only(self):
        for route in ("bridge_enhanced", "bridge_glance", "bridge_balance", "bridge_photos", "bridge_stocks", "bridge_weather"):
            with self.subTest(route=route):
                url = reverse(route)
                self.assertEqual(self.client.get(url, REMOTE_ADDR="192.0.2.4").status_code, 403)
                self.assertEqual(self.client.get(url, HTTP_HOST="display.example.org").status_code, 403)
                self.assertEqual(self.client.post(url).status_code, 405)
        self.assertEqual(self.client.get(reverse("bridge_enhanced"), HTTP_HOST="localhost").status_code, 200)

    @override_settings(BRIDGE_DISPLAY_HOST="display.example.org")
    def test_public_host_is_opt_in_and_serves_the_dashboard_without_login(self):
        url = reverse("bridge_enhanced")
        response = self.client.get(url, HTTP_HOST="display.example.org", REMOTE_ADDR="192.0.2.4")
        self.assertContains(response, "Bridge Enhanced")
        self.assertIn("no-store", response["Cache-Control"])
        self.assertEqual(self.client.get(url, HTTP_HOST="other.example.org").status_code, 403)
        self.assertEqual(self.client.post(url, HTTP_HOST="display.example.org").status_code, 405)

    @patch("main.bridge_enhanced.get_weather", return_value={"current": None})
    def test_weather(self, weather):
        response = self.client.get(reverse("bridge_weather"))
        self.assertEqual(response.json(), weather.return_value)
        self.assertIn("no-store", response["Cache-Control"])

    @patch("main.bridge_enhanced.get_watchlist", return_value={"symbols": ["^GSPC"]})
    @patch("main.bridge_enhanced.get_stock", return_value={"symbol": "^GSPC"})
    def test_only_watchlist_symbols_reach_provider(self, stock, watchlist):
        url = reverse("bridge_stocks")
        self.assertEqual(self.client.get(url).json(), watchlist.return_value)
        self.assertEqual(self.client.get(url, {"symbol": "AAPL"}).status_code, 404)
        stock.assert_not_called()
        quote = self.client.get(url, {"symbol": "^GSPC"})
        self.assertEqual(quote.json(), stock.return_value)
        self.assertIn("no-store", quote["Cache-Control"])
        stock.assert_called_once_with("^GSPC")
