from unittest.mock import patch

from django.test import SimpleTestCase, override_settings
from django.urls import reverse


@override_settings(BRIDGE_DISPLAY_HOST="")
class EnhancedBridgeTests(SimpleTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8000"

    @patch("main.views.build_bridge_dashboard", return_value={"refresh_at": 123})
    def test_only_enhanced_copy_allows_same_origin_framing(self, build):
        url = reverse("bridge_enhanced")
        self.assertEqual(url, "/bridge/enhanced/")
        display = self.client.get(url)
        self.assertContains(display, reverse("bridge_balance"))
        self.assertIn("no-store", display["Cache-Control"])
        build.assert_not_called()
        original = self.client.get("/bridge/")
        copy = self.client.get(reverse("bridge_balance"))
        self.assertEqual(original.content, copy.content)
        self.assertEqual(original["X-Frame-Options"], "DENY")
        self.assertEqual(copy["X-Frame-Options"], "SAMEORIGIN")
        self.assertNotContains(original, "bridge_enhanced")

    def test_local_only_by_default_and_read_only(self):
        for route in ("bridge_enhanced", "bridge_balance", "bridge_photos", "bridge_stocks", "bridge_weather"):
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
