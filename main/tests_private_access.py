from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest.mock import patch

from django.contrib.auth.hashers import make_password
from django.test import Client, SimpleTestCase, override_settings
from django.urls import reverse

from main.private_access import COOKIE, LOCAL_COOKIE, MAX_AGE, MAX_FAILURES, WINDOW


PUBLIC = {
    "HTTP_HOST": "app.antibesln.com", "REMOTE_ADDR": "192.0.2.1",
}
PASSWORD = "unit test only"
PASSWORD_HASH = make_password(PASSWORD)


@override_settings(
    DEBUG=False, LOCAL_APP_DIRECTORY=False, PRIVATE_PASSWORD_HASH=PASSWORD_HASH,
    SECURE_SSL_REDIRECT=True, CSRF_COOKIE_SECURE=True, SESSION_COOKIE_SECURE=True,
    ALLOWED_HOSTS=["app.antibesln.com", "127.0.0.1", "localhost", "app.antibesln.com.example.org"],
)
class PrivateAccessTests(SimpleTestCase):
    def setUp(self):
        self.client = Client(**PUBLIC)
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(CACHE_DIR=folder, CACHES={"default": {
            "BACKEND": "django.core.cache.backends.filebased.FileBasedCache",
            "LOCATION": str(folder),
        }}))

    def unlock(self, page="index"):
        result = self.client.post("/", {"password": PASSWORD, "page": page}, secure=True)
        self.assertEqual(result.status_code, 302)
        return result

    def assertPrivate(self, response):
        self.assertIn("private", response["Cache-Control"])
        self.assertIn("no-store", response["Cache-Control"])
        self.assertEqual(response["X-Robots-Tag"], "noindex, nofollow")

    def test_compact_login_preserves_the_separate_task_app_prompt(self):
        for page in ("index", "fleet", "myfinance", "mytodoist", "mytodoist_quick_add"):
            with self.subTest(page=page):
                response = self.client.get(reverse(page), secure=True)
                self.assertContains(response, 'id="password"')
                self.assertEqual(b'compact-unlock' in response.content, not page.startswith("mytodoist"))

    @patch("main.private_access.check_password")
    def test_http_redirects_before_the_form_and_rejects_password_posts(self, check):
        client = Client(HTTP_HOST="app.antibesln.com")
        path = reverse("myfinance")
        for headers in ({}, {"HTTP_CF_VISITOR": '{"scheme":"https"}'},
                        {"HTTP_X_FORWARDED_PROTO": "https"}):
            redirected = client.get(path, **headers)
            self.assertEqual(redirected.url, "https://app.antibesln.com" + path)
            self.assertNotIn(b"password", redirected.content)
            denied = client.post("/", {"password": PASSWORD}, **headers)
            self.assertEqual(denied.status_code, 301)
            self.assertNotIn(COOKIE, denied.cookies)
        check.assert_not_called()
        self.assertTemplateUsed(client.get("/", secure=True), "main/unlock.html")

    @patch("main.views.build_directory")
    @patch("main.views.build_dashboard")
    @patch("myfinance.dashboard.snapshot")
    @patch("main.views.pull_old_tasks_to_today")
    def test_anonymous_pages_data_and_actions_run_no_private_helpers(self, pull, finance, tasks, directory):
        for page in ("index", "mytodoist_dashboard", "myfinance"):
            with self.subTest(page=page):
                response = self.client.get(reverse(page), secure=True)
                self.assertTemplateUsed(response, "main/unlock.html")
                login_path = {"index": "/", "mytodoist_dashboard": reverse("mytodoist_dashboard"),
                              "myfinance": reverse("myfinance_unlock")}[page]
                self.assertContains(response, f'action="https://app.antibesln.com{login_path}"')
                self.assertContains(response, f'name="page" value="{page}"')
                self.assertNotContains(response, "/admin/")
                self.assertNotContains(response, "App directory")
                self.assertPrivate(response)
                self.assertNotIn(COOKIE, response.cookies)

        for response in (
            self.client.get(reverse("myfinance_data"), secure=True),
            self.client.post(reverse("myfinance_add"), {"amount": "1.00"}, secure=True),
            self.client.post(reverse("mytodoist_dashboard"), {"action": "pull_old_tasks_to_today"},
                             content_type="application/json", secure=True),
        ):
            self.assertEqual(response.status_code, 403)
            self.assertEqual(response.json(), {"error": "Password required."})
            self.assertPrivate(response)
        for helper in (directory, tasks, finance, pull):
            helper.assert_not_called()

    def test_password_post_requires_csrf_and_never_echoes_input(self):
        client = Client(enforce_csrf_checks=True, **PUBLIC)
        form = client.get("/", secure=True)
        params = {"password": PASSWORD}
        origin = {"HTTP_ORIGIN": "https://app.antibesln.com"}
        self.assertEqual(client.post("/", params, secure=True, **origin).status_code, 403)
        params["csrfmiddlewaretoken"] = form.cookies["csrftoken"].value
        denied = client.post("/", {**params, "password": "wrong guess"}, secure=True, **origin)
        self.assertContains(denied, "Incorrect password", status_code=403)
        self.assertNotContains(denied, "wrong guess", status_code=403)
        self.assertNotIn(COOKIE, denied.cookies)
        self.assertPrivate(denied)
        self.assertTrue(form.cookies["csrftoken"]["secure"])
        success = client.post("/", params, secure=True, **origin)
        self.assertEqual(success.status_code, 302)
        self.assertTrue(success.cookies[COOKIE]["secure"])
        self.assertEqual(client.post("/", {"action": "lock"}, secure=True, **origin).status_code, 403)

    @patch("main.views.build_dashboard", return_value={})
    @patch("main.views.pull_old_tasks_to_today", return_value=[])
    @patch("myfinance.dashboard.snapshot", return_value={"sample": 1})
    def test_one_cookie_unlocks_all_pages_data_and_actions(self, finance, pull, tasks):
        success = self.unlock("mytodoist_dashboard")
        self.assertEqual(success.url, reverse("mytodoist_dashboard"))
        self.assertPrivate(success)
        cookie = success.cookies[COOKIE]
        self.assertTrue(cookie["secure"])
        self.assertTrue(cookie["httponly"])
        self.assertEqual(cookie["samesite"], "Lax")
        self.assertEqual(cookie["domain"], "")
        self.assertEqual(cookie["path"], "/")
        self.assertEqual(cookie["max-age"], 400 * 86400)
        self.assertNotIn(PASSWORD, cookie.value)
        self.assertNotIn(PASSWORD_HASH, cookie.value)
        for page, template in (("index", "main/directory.html"),
                               ("mytodoist_dashboard", "main/mytodoist_dashboard.html"),
                               ("myfinance", "myfinance/dashboard.html")):
            response = self.client.get(reverse(page), secure=True)
            self.assertTemplateUsed(response, template)
            self.assertPrivate(response)
            self.assertIn(COOKIE, response.cookies)
        result = self.client.post(reverse("mytodoist_dashboard"), {"action": "pull_old_tasks_to_today"},
                                  content_type="application/json", secure=True)
        self.assertEqual(result.json()["status"], "success")
        pull.assert_called_once()
        self.assertEqual(tasks.call_count, 2)
        response = self.client.get(reverse("myfinance_data"), secure=True)
        self.assertEqual(response.json(), {"sample": 1})
        self.assertIn(COOKIE, response.cookies)
        self.assertPrivate(response)
        self.assertEqual(finance.call_count, 2)
        self.assertTemplateUsed(Client(**PUBLIC).get("/", secure=True), "main/unlock.html")
        self.assertRedirects(self.client.get("/admin/", secure=True), "/admin/login/?next=/admin/",
                             fetch_redirect_response=False)

    @patch("mytodoist.views.remaining_today", return_value=4)
    def test_background_badge_checks_cannot_renew_private_access(self, count):
        path = reverse("mytodoist")
        self.unlock()
        response = self.client.get(path, {"badge": "remaining"}, secure=True, HTTP_ACCEPT="application/json")
        self.assertEqual(response.json(), {"badge": 4})
        self.assertPrivate(response)
        self.assertNotIn(COOKIE, response.cookies)
        self.client.post("/", {"action": "lock"}, secure=True)
        locked = self.client.get(path, {"badge": "remaining"}, secure=True, HTTP_ACCEPT="application/json")
        self.assertEqual(locked.status_code, 403)
        self.assertNotIn("badge", locked.json())
        count.assert_called_once()

    def test_renewal_survives_browser_restart_but_old_cookie_expires(self):
        start = int(time())
        with patch("django.core.signing.time.time", return_value=start):
            first = self.unlock().cookies[COOKIE].value
        reopened = Client(**PUBLIC)
        reopened.cookies[COOKIE] = first
        with patch("django.core.signing.time.time", return_value=start + MAX_AGE - 3600):
            response = reopened.get("/", secure=True)
            self.assertNotEqual(response.cookies[COOKIE].value, first)
            self.assertEqual(response.cookies[COOKIE]["max-age"], MAX_AGE)
        with patch("django.core.signing.time.time", return_value=start + MAX_AGE + 60):
            self.assertContains(reopened.get("/", secure=True), "App directory")
            self.assertTemplateUsed(self.client.get("/", secure=True), "main/unlock.html")

    def test_invalid_cookie_password_rotation_and_manual_lock(self):
        token = self.unlock().cookies[COOKIE].value
        for invalid in ("unlocked", token + "x"):
            self.client.cookies[COOKIE] = invalid
            response = self.client.get("/", secure=True)
            self.assertTemplateUsed(response, "main/unlock.html")
            self.assertNotIn(COOKIE, response.cookies)
        self.client.cookies[COOKIE] = token
        with self.settings(PRIVATE_PASSWORD_HASH=make_password("replacement")):
            self.assertTemplateUsed(self.client.get("/", secure=True), "main/unlock.html")
            self.assertEqual(self.client.get(reverse("myfinance_data"), secure=True).status_code, 403)
        with self.settings(SECRET_KEY="rotated signing key for test only", SECRET_KEY_FALLBACKS=[]):
            self.assertTemplateUsed(self.client.get("/", secure=True), "main/unlock.html")
        self.assertContains(self.client.get("/", secure=True), "Lock this browser")
        locked = self.client.post("/", {"action": "lock"}, secure=True)
        self.assertEqual(locked.cookies[COOKIE]["max-age"], 0)
        self.assertTrue(locked.cookies[COOKIE]["secure"])
        self.assertTemplateUsed(self.client.get("/", secure=True), "main/unlock.html")

    def test_only_known_pages_are_valid_post_login_destinations(self):
        self.assertEqual(self.unlock("myfinance").url, reverse("myfinance"))
        self.assertEqual(self.unlock("personal_finance_dashboard_ui").url, "/")
        self.assertEqual(self.unlock("//example.com").url, "/")

    @patch("main.private_access.check_password", return_value=False)
    def test_failures_are_limited_across_clients_but_expire(self, check):
        with patch("main.private_access.time") as timer:
            timer.time.return_value = 1000
            for _ in range(MAX_FAILURES):
                self.assertEqual(self.client.post("/", {"password": "bad"}, secure=True).status_code, 403)
            other = Client(**{**PUBLIC, "REMOTE_ADDR": "192.0.2.2"})
            denied = other.post("/", {"password": PASSWORD}, secure=True)
            self.assertEqual(denied.status_code, 429)
            self.assertEqual(denied["Retry-After"], str(WINDOW))
            self.assertEqual(check.call_count, MAX_FAILURES)
            timer.time.return_value += WINDOW + 1
            self.assertEqual(other.post("/", {"password": "bad"}, secure=True).status_code, 403)

    @override_settings(LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="")
    def test_no_password_never_opens_public_routes(self):
        for page in ("index", "mytodoist_dashboard", "myfinance", "myfinance_data"):
            self.assertEqual(self.client.get(reverse(page), secure=True).status_code, 503)
        for host in ("localhost", "127.0.0.1", "app.antibesln.com.example.org"):
            response = self.client.get(reverse("mytodoist_dashboard"), secure=True, HTTP_HOST=host)
            self.assertEqual(response.status_code, 404)
        with self.settings(DEBUG=True):
            self.assertContains(self.client.get("/", HTTP_HOST="localhost", REMOTE_ADDR="127.0.0.1", secure=True),
                                "App directory")

    @override_settings(LOCAL_APP_DIRECTORY=True, DEBUG=True, SECURE_SSL_REDIRECT=False, CSRF_COOKIE_SECURE=False)
    def test_local_password_preview_and_non_private_pages(self):
        local = Client(HTTP_HOST="127.0.0.1:8000")
        self.assertTemplateUsed(local.get("/"), "main/unlock.html")
        result = local.post("/", {"password": PASSWORD})
        self.assertFalse(result.cookies[LOCAL_COOKIE]["secure"])
        self.assertContains(local.get("/"), "Local<span>&nbsp;development</span>")
        for name in ("bridge_enhanced", "bridge_remote_control", "giotube", "tag2_0"):
            response = Client(HTTP_HOST="localhost").get(reverse(name))
            self.assertEqual(response.status_code, 200)
            self.assertTemplateNotUsed(response, "main/unlock.html")
            self.assertNotIn(LOCAL_COOKIE, response.cookies)
