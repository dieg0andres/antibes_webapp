from unittest.mock import patch

from django.contrib.staticfiles import finders
from django.test import SimpleTestCase, override_settings
from PIL import Image


@override_settings(ALLOWED_HOSTS=["app.antibesln.com"], DEBUG=False, PRIVATE_PASSWORD_HASH="configured")
class FinanceInstallTests(SimpleTestCase):
    home = "/personal_finance/"

    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "app.antibesln.com"

    def test_scoped_public_resources_and_install_icons(self):
        response = self.client.get(self.home + "manifest.webmanifest", secure=True)
        self.assertEqual(response["Content-Type"], "application/manifest+json")
        self.assertFalse(response.cookies)
        manifest = response.json()
        for key in ("id", "scope", "start_url"):
            self.assertEqual(manifest[key], self.home)
        self.assertEqual(manifest["name"], "MyFinance")
        self.assertEqual(manifest["display"], "standalone")
        self.assertEqual([(s["name"], s["url"]) for s in manifest["shortcuts"]], [
            ("Add transaction", self.home + "add/"),
            ("View transactions", self.home + "transactions/"),
            ("Monthly budget", self.home + "budgets/"),
        ])
        icons = manifest["icons"]
        self.assertEqual({(i["purpose"], i["sizes"]) for i in icons},
                         {("any", "192x192"), ("any", "512x512"), ("maskable", "512x512")})
        images = [(i["src"], i["sizes"]) for i in icons]
        images.append(("/static/myfinance/icons/apple-touch-icon.png", "180x180"))
        images.append(("/static/myfinance/icons/favicon.png", "48x48"))
        for src, size in images:
            self.assertTrue(src.startswith("/static/myfinance/icons/"))
            with Image.open(finders.find(src.removeprefix("/static/"))) as icon:
                self.assertEqual((icon.mode, icon.format), ("RGB", "PNG"))
                self.assertEqual(f"{icon.width}x{icon.height}", size)
                icon.verify()
        worker = self.client.get(self.home + "sw.js", secure=True)
        self.assertEqual(worker["Service-Worker-Allowed"], self.home)
        self.assertIn("no-cache", worker["Cache-Control"])
        self.assertEqual(worker["Content-Type"], "text/javascript")
        self.assertFalse(worker.cookies)
        for path in ("sw.js", "manifest.webmanifest"):
            self.assertEqual(self.client.post(self.home + path, secure=True).status_code, 405)

    def test_finance_lock_screens_have_scoped_install_and_login(self):
        for path in ("", "budgets/", "net-income/", "transactions/", "add/", "transactions/7/edit/"):
            page = self.client.get(self.home + path, secure=True)
            self.assertTemplateUsed(page, "main/unlock.html")
            self.assertContains(page, 'rel="manifest" href="/personal_finance/manifest.webmanifest"')
            self.assertContains(page, 'action="https://app.antibesln.com/personal_finance/unlock/"')
            self.assertContains(page, "myfinance/icons/apple-touch-icon.png")
            self.assertIn("no-store", page["Cache-Control"])
        for path in ("/", "/mytodoist/", "/fleet/"):
            self.assertNotContains(self.client.get(path, secure=True), "myfinance/icons/")

    @patch("main.private_access._password_status", return_value=200)
    def test_scoped_unlock_preserves_only_valid_finance_destinations(self, password_status):
        login = self.home + "unlock/"
        page = self.client.get(self.home + "add/?from=home", secure=True)
        self.assertContains(page, 'name="from" value="home"')
        for params, destination in [
            ({"page":"myfinance_add"}, "add/"),
            ({"page":"myfinance_add", "from":"home"}, "add/?from=home"),
            ({"page":"myfinance_add", "from":"https://other.test/"}, "add/"),
            ({"page":"myfinance_transactions"}, "transactions/"),
            ({"page":"myfinance_budgets", "month":"2027-02"}, "budgets/?month=2027-02"),
            ({"page":"myfinance_income", "month":"2027-02"}, "net-income/?month=2027-02"),
            ({"page":"myfinance_income", "month":"2027-02&other=1"}, "net-income/"),
            ({"page":"myfinance_edit", "transaction_id":"7"}, "transactions/7/edit/"),
            ({"page":"myfinance_edit", "transaction_id":"-1"}, "transactions/"),
            ({"page":"myfinance_import_review", "batch_id":"https://other.test/"}, ""),
            ({"page":"myfinance_import_review", "batch_id":"00000000-0000-0000-0000-000000000000?x"}, ""),
            ({"page":"myfinance_import_review"}, ""),
            ({"page":"mytodoist"}, ""),
        ]:
            result = self.client.post(login, {**params, "action":"unlock"}, secure=True)
            self.assertRedirects(result, self.home + destination, fetch_redirect_response=False)
        password_status.return_value = 403
        failed = self.client.post(login, {"page":"myfinance_budgets", "month":"2027-02"}, secure=True)
        self.assertContains(failed, 'value="2027-02"', status_code=403)
        self.assertContains(failed, "personal_finance/unlock/", status_code=403)
        self.assertEqual(self.client.get(login, secure=True).status_code, 405)
