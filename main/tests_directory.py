from html import escape
from itertools import chain
from unittest.mock import patch
from urllib.parse import urlsplit

from django.contrib.auth.hashers import make_password
from django.contrib.staticfiles import finders
from django.core.management import get_commands
from django.template.loader import render_to_string
from django.test import SimpleTestCase, override_settings
from django.urls import URLResolver, get_resolver, include, path, resolve, reverse
from django.utils.html import strip_tags
from PIL import Image

from main.views_helpers.directory import build_directory


def example(request):
    raise AssertionError("The directory must never run an endpoint")


urlpatterns = [
    path("extra/", include(([
        path("page/", example, name="new_page"),
        path("items/<int:pk>/", example, name="item"),
    ], "extra"))),
]


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    ALLOWED_HOSTS=["127.0.0.1", "localhost", "[::1]", "app.antibesln.com"],
)
class DirectoryTests(SimpleTestCase):
    def setUp(self):
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8000"

    def test_shared_home_link_is_icon_only_with_an_accessible_name(self):
        link = render_to_string("main/home_link.html")
        self.assertIn('href="/"', link)
        self.assertIn('aria-label="Antibes home"', link)
        self.assertIn("<svg", link)
        self.assertEqual(strip_tags(link).strip(), "")

    def test_directory_shares_finance_controls_but_keeps_its_own_preferences_and_identity(self):
        page = self.client.get("/")
        self.assertContains(page, 'data-appearance-key="antibes.directory.appearance"', count=1)
        self.assertContains(page, 'name="theme-color"', count=1)
        self.assertContains(page, "myfinance/appearance.js", count=1)
        self.assertContains(page, "myfinance/theme.css", count=1)
        self.assertTemplateUsed(page, "myfinance/appearance.html")
        self.assertContains(page, 'id="clear-search" aria-label="Clear search"')
        for control in ('id="appearance-toggle"', 'data-mode="dark"', 'data-mode="light"', 'id="accent-picker"'):
            self.assertContains(page, control, count=1)
        for finance_only in ('id="install-finance"', "myfinance/install.js", "myfinance/icons/"):
            self.assertNotContains(page, finance_only)

    def test_reference_groups_start_collapsed_and_all_shortcuts_have_icons(self):
        page = self.client.get("/")
        self.assertContains(page, '<details class="endpoints"', count=sum(map(bool, page.context["groups"].values())))
        self.assertNotRegex(page.content.decode(), r"<details\b[^>]*\bopen\b")
        for links in page.context["pages"].values():
            for link in links:
                self.assertContains(page, f'id="page-{link["name"]}"')
        for fragment in page.context["screens"]:
            self.assertContains(page, f'id="screen-{fragment}"')

    def test_only_app_pages_and_bridge_screens_can_be_pinned(self):
        page = self.client.get("/")
        self.assertContains(page, '<main class="wrap hide-paths">')
        self.assertContains(page, 'id="show-paths" type="checkbox" role="switch"', count=1)
        self.assertNotContains(page, 'role="switch" checked')
        self.assertContains(page, 'id="favorites-heading"', count=1)
        self.assertContains(page, 'id="pin-button"', count=1)
        names = [link["name"] for links in page.context["pages"].values() for link in links]
        names.extend(page.context["screens"])
        self.assertEqual(len(set(names)), len(names))
        self.assertContains(page, 'class="page-row"', count=len(names))
        for name in names:
            self.assertContains(page, f'class="page-row" data-name="{name}"', count=1)

    def test_directory_and_its_unlock_screen_share_classic_sail(self):
        directory = self.client.get("/")
        with self.settings(PRIVATE_PASSWORD_HASH="configured"):
            locked = self.client.get("/", HTTP_HOST="app.antibesln.com", secure=True)
        self.assertTemplateUsed(locked, "main/unlock.html")
        self.assertTemplateUsed(directory, "main/directory.html")
        for response in (locked, directory):
            self.assertContains(response, 'name="apple-mobile-web-app-title" content="Antibes"', count=1)
            self.assertContains(response, 'name="apple-mobile-web-app-capable" content="yes"')
            self.assertNotContains(response, 'rel="manifest"')
            self.assertNotContains(response, "mytodoist/icons/")

        for name, size, attributes in (
            ("favicon-32", 32, 'rel="icon" type="image/png"'),
            ("icon-192", 192, 'rel="icon" type="image/png"'),
            ("apple-touch-icon", 180, 'rel="apple-touch-icon"'),
        ):
            with self.subTest(icon=name):
                path = f"main/icons/{name}.png"
                link = f'<link {attributes} sizes="{size}x{size}" href="/static/{path}">'
                for response in (locked, directory):
                    self.assertContains(response, link, count=1, html=True)
                with Image.open(finders.find(path)) as icon:
                    self.assertEqual((icon.format, icon.mode, icon.size), ("PNG", "RGB", (size, size)))
                    icon.verify()

    @override_settings(PRIVATE_PASSWORD_HASH="configured")
    def test_other_unlock_screens_do_not_inherit_directory_icons(self):
        for name in ("mytodoist", "mytodoist_dashboard", "fleet", "myfinance"):
            with self.subTest(page=name):
                response = self.client.get(reverse(name), HTTP_HOST="app.antibesln.com", secure=True)
                self.assertTemplateUsed(response, "main/unlock.html")
                self.assertNotContains(response, "/static/main/icons/")
                self.assertNotContains(response, 'name="apple-mobile-web-app-title" content="Antibes"')

    def test_local_home_and_bridge_shortcuts(self):
        for host, addr in [("127.0.0.1:8000", "127.0.0.1"), ("localhost", "127.0.0.1"), ("[::1]", "::1")]:
            with self.subTest(host=host):
                response = self.client.get("/", HTTP_HOST=host, REMOTE_ADDR=addr)
                self.assertContains(response, "App directory")
                self.assertContains(response, "Local<span>&nbsp;development</span>")
                self.assertIn("no-store", response["Cache-Control"])
                self.assertContains(response, 'href="/"')
                for screen in ("bridge", "photos", "clock", "world", "calendar", "weather", "stocks", "glance"):
                    self.assertContains(response, f'href="{reverse("bridge_enhanced")}#{screen}"')

    def test_mytodoist_directory_link_and_task_updates_use_the_dashboard_url(self):
        url = reverse("mytodoist_dashboard")
        self.assertEqual(url, "/mytodoist/dashboard/")
        directory = self.client.get("/")
        self.assertContains(directory, f'href="{url}"')
        self.assertContains(directory, "<span>My Todoist</span>")
        self.assertNotContains(directory, "/todoist/")

        with patch("main.views.build_dashboard", return_value={}):
            dashboard = self.client.get(url)
            self.assertEqual(self.client.get("/todoist/").status_code, 404)
        self.assertContains(dashboard, "<h1>My Todoist Dashboard</h1>")
        self.assertContains(dashboard, f'data-action-url="{url}"')
        self.assertNotContains(dashboard, "/todoist/")

    def test_six_apps_and_separate_shortcuts_preserve_technical_routes(self):
        response = self.client.get("/")
        apps = [row["name"] for row in response.context["pages"]["Apps"]]
        self.assertEqual(apps, ["myfinance", "mytodoist", "fleet", "bridge_enhanced", "giotube", "tag2_0"])
        for name in apps:
            self.assertContains(response, f'id="art-{name}"')
        for alias in ("bridge_balance", "bridge_glance"):
            self.assertNotContains(response, f'class="page-row" data-name="{alias}"')
            self.assertContains(response, f'class="endpoint" data-name="{alias}"')
        self.assertContains(response, 'class="page-row" data-name="glance"', count=1)
        self.assertContains(response, '<details class="shortcuts glass">')
        self.assertContains(response, '<details class="reference">')
        advanced = response.content.decode().split('<details class="reference">')[1]
        self.assertIn('id="show-paths"', advanced)
        self.assertIn(f'href="{reverse("admin:index")}"', advanced)

    @override_settings(MYFINANCE_AI_ENABLED=True)
    def test_astra_is_a_searchable_pinnable_shortcut_only_when_enabled(self):
        response = self.client.get("/")
        ai = next(row for row in response.context["pages"]["MyFinance"] if row["name"] == "myfinance_ai")
        self.assertEqual(ai["title"], "Astra")
        self.assertIn("imports", ai["keywords"])
        self.assertContains(response, 'class="page-row" data-name="myfinance_ai"', count=1)
        self.assertContains(response, f'href="{reverse("myfinance_ai")}"', count=1)
        self.assertNotContains(response, 'class="endpoint" data-name="myfinance_ai"')
        with self.settings(MYFINANCE_AI_ENABLED=False):
            disabled = self.client.get("/")
            self.assertNotContains(disabled, 'class="page-row" data-name="myfinance_ai"')
            self.assertNotContains(disabled, f'href="{reverse("myfinance_ai")}"')

    @override_settings(MYFINANCE_AI_ENABLED=False)
    def test_finance_lists_only_myfinance_pages_and_data(self):
        response = self.client.get("/")
        self.assertEqual(
            [link["name"] for link in response.context["pages"]["MyFinance"]],
            ["myfinance_transactions", "myfinance_add", "myfinance_budgets", "myfinance_investments", "myfinance_income"],
        )
        self.assertContains(response, "<span>MyFinance</span>")
        self.assertContains(response, f'href="{reverse("myfinance_add")}?from=home"', count=1)
        self.assertContains(response, "<span>MyFinance dashboard data</span>")
        self.assertContains(response, f'href="{reverse("myfinance_data")}"')
        self.assertNotContains(response, "/personal_finance/dashboard/")
        self.assertNotContains(response, "/trading/")
        self.assertNotContains(response, "/admin/main/volatility")
        self.assertNotContains(response, "/admin/main/impliedvolsnapshot/")

    @override_settings(DEBUG=False)
    def test_retired_dashboard_pages_and_data_endpoints_return_404(self):
        for url in (
            "/personal_finance/dashboard/",
            "/personal_finance/dashboard/ui/",
            "/trading/dashboard/",
            "/trading/volatility_dashboard/",
            "/trading/volatility_dashboard/ui/",
            "/trading/volatility_dashboard/graphs/",
            "/trading/volatility_dashboard/graphs/ui/",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 404)

    def test_old_finance_refresh_and_export_are_removed(self):
        self.assertNotIn("update_personal_finance_data", get_commands())
        url = "/personal_finance/dashboard/"
        self.assertEqual(self.client.get(url, {"refresh": "1"}).status_code, 404)
        self.assertEqual(self.client.post(url, {"action": "refresh"}).status_code, 404)

    @override_settings(LOCAL_APP_DIRECTORY=False)
    def test_unlocked_public_home_works_independently_of_local_settings(self):
        self.enterContext(self.settings(
            PRIVATE_PASSWORD_HASH=make_password("example"),
            CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}},
        ))
        self.client.defaults.update(HTTP_HOST="app.antibesln.com", REMOTE_ADDR="192.0.2.1")
        unlocked = self.client.post("/", {"password": "example"}, secure=True)
        self.assertRedirects(unlocked, "/", fetch_redirect_response=False)
        for debug in (False, True):
            with self.subTest(debug=debug), self.settings(DEBUG=debug):
                response = self.client.get("/", secure=True)
                self.assertContains(response, "App directory")
                self.assertContains(response, "Production")
                self.assertNotContains(response, "development")
                self.assertContains(response, f'href="{reverse("bridge_enhanced")}"')
                self.assertContains(response, f'href="{reverse("myfinance")}"')
                self.assertContains(response, f'href="{reverse("admin:index")}"')
                self.assertEqual(response["X-Robots-Tag"], "noindex, nofollow")
                self.assertIn("no-store", response["Cache-Control"])

    # Even an additional trusted host must not serve the app directory.
    @override_settings(
        BRIDGE_DISPLAY_HOST="display.example.org",
        ALLOWED_HOSTS=["127.0.0.1", "display.example.org", "app.antibesln.com.example.org"],
    )
    def test_other_environments_keep_the_original_homepage(self):
        for settings, request in [
            ({"DEBUG": False}, {}),
            ({"LOCAL_APP_DIRECTORY": False}, {}),
            ({}, {"REMOTE_ADDR": "192.0.2.1"}),
            ({}, {"HTTP_HOST": "display.example.org"}),
            ({}, {"HTTP_HOST": "app.antibesln.com.example.org"}),
        ]:
            with self.subTest(settings=settings, request=request), self.settings(**settings):
                response = self.client.get("/", **request)
                self.assertEqual(response.content, b"<h1>Hello World</h1>")

    def test_every_configured_route_is_represented_and_links_resolve(self):
        def names(resolver, namespace=""):
            for entry in resolver.url_patterns:
                if isinstance(entry, URLResolver):
                    child = entry.namespace + ":" if entry.namespace else ""
                    yield from names(entry, namespace + child)
                else:
                    yield namespace + (entry.name or "")

        response = self.client.get("/")
        rows = list(chain(*response.context["pages"].values(), *response.context["groups"].values()))
        self.assertCountEqual(["index", *(row["name"] for row in rows)], names(get_resolver()))
        for row in rows:
            with self.subTest(path=row["path"]):
                self.assertContains(response, f'<code>{escape(row["path"])}</code>')
                if row["url"]:
                    self.assertContains(response, f'href="{row["url"]}"')
                    self.assertEqual(resolve(urlsplit(row["url"]).path).view_name, row["name"])
                else:
                    self.assertNotContains(response, f'href="{escape(row["path"])}"')

    def test_investment_history_link_requires_local_review_mode(self):
        url = reverse("myfinance_investment_history")
        with self.settings(MYFINANCE_HISTORY_REVIEW=False):
            self.assertNotContains(self.client.get("/"), f'href="{url}"')
        with self.settings(MYFINANCE_HISTORY_REVIEW=True):
            response = self.client.get("/")
            self.assertContains(response, f'href="{url}"', count=1)
            self.assertContains(response, "Local copy only")

    def test_private_app_routes_have_directory_labels_and_usage_notes(self):
        groups = self.client.get("/").context["groups"]
        for row in groups["Other"]:
            self.assertFalse(row["name"].startswith(("myfinance_", "mytodoist_", "fleet_")), row["path"])
        data = {row["name"]: row["note"] for row in groups["Data endpoints"]}
        self.assertEqual(data["mytodoist_summaries"], "GET + POST")
        self.assertEqual(data["fleet_settings"], "GET + POST")
        self.assertEqual(data["fleet_badge"], "GET")
        for name in ("myfinance_details", "myfinance_edit"):
            self.assertEqual(data[name], "Transaction ID")

        files = {row["name"]: row for row in groups["Files"]}
        self.assertEqual(files["mytodoist_picture"]["note"], "Picture ID")
        for app in ("myfinance", "mytodoist", "fleet"):
            for suffix in ("manifest", "worker"):
                name = f"{app}_{suffix}"
                self.assertEqual(files[name]["url"], reverse(name))

    def test_actions_and_required_inputs_are_reference_only(self):
        response = self.client.get("/")
        actions = {row["name"]: row["note"] for row in response.context["groups"]["Remote actions"]}
        bridge = ("start", "cancel", "pair", "rename", "rename_remote", "remove", "command", "poll", "disconnect")
        names = [f"bridge_remote_{action}" for action in bridge]
        names.extend(["myfinance_unlock", "myfinance_delete", "mytodoist_push", "fleet_push", "fleet_report"])
        for name in names:
            url = reverse(name)
            self.assertEqual(actions[name], "POST only")
            self.assertContains(response, f"<code>{url}</code>")
            self.assertNotContains(response, f'href="{url}"')
        self.assertContains(response, "/media/&lt;path:path&gt;")
        self.assertContains(response, "/bridge/enhanced/photos/&lt;str:photo_id&gt;/")
        self.assertNotContains(response, 'href="/admin/logout/"')
        self.assertNotContains(response, 'href="/admin/autocomplete/"')
        self.assertNotContains(response, 'href="/admin/search/"')
        self.assertNotContains(response, 'href="/admin/fleet/machine/add/"')
        self.assertNotContains(response, 'href="/admin/fleet/sample/add/"')
        self.assertContains(response, 'href="/admin/database/"')
        self.assertContains(response, 'href="/admin/media/"')

    @override_settings(ROOT_URLCONF=__name__)
    def test_new_nested_routes_appear_without_directory_metadata(self):
        page, item = build_directory()["groups"]["Other"]
        self.assertEqual(page["url"], "/extra/page/")
        self.assertEqual(item["path"], "/extra/items/<int:pk>/")
        self.assertIsNone(item["url"])
