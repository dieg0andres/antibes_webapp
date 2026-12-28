import json
import re
from datetime import date, datetime, time
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.contrib.auth.hashers import make_password
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from .deployment import deployment_label, record_deployment
from .models import Label, Project, SavedFilter, Task
from .views import APP_SHELL, ASSET_ROOT, _workspace_assets


@override_settings(
    ALLOWED_HOSTS=["localhost", "app.antibesln.com"], DEBUG=True, LOCAL_APP_DIRECTORY=True,
    PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False, CSRF_COOKIE_SECURE=False,
)
class WorkspaceTests(TestCase):
    def setUp(self):
        self.client = Client(HTTP_HOST="localhost")
        self.url = reverse("mytodoist")
        self.work = Project.objects.create(name="Example", color="green", icon="work")
        self.label = Label.objects.create(name="Review")

    def send(self, kind, item=None, action="save", expected=200, **fields):
        if item:
            fields.update(id=item.pk, revision=item.revision)
        response = self.client.post(self.url, {"kind": kind, "action": action, **fields})
        self.assertEqual(response.status_code, expected, response.content[:120])
        self.assertIn("no-store", response["Cache-Control"])
        return response.json()

    @patch("requests.sessions.Session.request", side_effect=AssertionError("External request"))
    def test_private_page_uses_own_store_and_escapes_the_initial_data(self, _request):
        hostile = "</script><script>alert(1)</script>"
        self.assertEqual(self.url, "/mytodoist/")
        self.send("task", title=hostile, priority=4)
        self.assertContains(self.client.get("/"), 'href="/mytodoist/"')
        page = self.client.get(self.url)
        self.assertTemplateUsed(page, "mytodoist/workspace.html")
        self.assertIn("no-store", page["Cache-Control"])
        self.assertNotContains(page, hostile)
        self.assertEqual(page.context["data"]["tasks"][0]["title"], hostile)
        self.assertEqual(page.context["options"]["zone"], "America/Chicago")

    @override_settings(DEBUG=False, LOCAL_APP_DIRECTORY=False, PRIVATE_PASSWORD_HASH=make_password("example"),
                       CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}})
    def test_shared_password_for_reads_and_writes_with_csrf(self):
        client = Client(HTTP_HOST="app.antibesln.com", REMOTE_ADDR="192.0.2.1", enforce_csrf_checks=True)
        origin = {"HTTP_ORIGIN": "https://app.antibesln.com", "secure": True}
        with patch("mytodoist.views.snapshot") as snapshot:
            locked = client.get(self.url, secure=True)
            self.assertTemplateUsed(locked, "main/unlock.html")
            self.assertContains(locked, 'name="page" value="mytodoist"')
            denied_read = client.get(self.url, secure=True, HTTP_ACCEPT="application/json")
            self.assertEqual(denied_read.status_code, 403)
            self.assertIn("no-store", denied_read["Cache-Control"])
            version = client.get(self.url, {"check": "version"}, secure=True, HTTP_ACCEPT="application/json")
            self.assertEqual(version.status_code, 403)
            self.assertIn("no-store", version["Cache-Control"])
            token = locked.cookies["csrftoken"].value
            payload = {"kind": "task", "action": "save", "title": "Private", "priority": 3}
            denied = client.post(self.url, payload, HTTP_X_CSRFTOKEN=token, **origin)
            self.assertEqual(denied.status_code, 403)
            self.assertFalse(Task.objects.exists())
            snapshot.assert_not_called()
        unlocked = client.post("/", {"page": "mytodoist", "password": "example"}, HTTP_X_CSRFTOKEN=token, **origin)
        self.assertEqual(unlocked.url, self.url)
        self.assertTemplateUsed(client.get(self.url, secure=True), "mytodoist/workspace.html")
        self.assertEqual(client.post(self.url, payload, **origin).status_code, 403)
        saved = client.post(self.url, payload, HTTP_X_CSRFTOKEN=token, **origin)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(Task.objects.get().title, "Private")
        client.post("/", {"action": "lock"}, HTTP_X_CSRFTOKEN=token, **origin)
        self.assertTemplateUsed(client.get(self.url, secure=True), "main/unlock.html")

    def test_loopback_preview_does_not_open_other_hosts(self):
        self.assertEqual(self.client.get(self.url, HTTP_HOST="app.antibesln.com", secure=True).status_code, 503)
        self.assertEqual(self.client.get(self.url, REMOTE_ADDR="192.0.2.1").status_code, 404)

    def test_single_home_link_is_outside_the_dynamic_task_controls(self):
        for path in (self.url, reverse("mytodoist_dashboard")):
            with self.subTest(path=path):
                page = self.client.get(path)
                self.assertTemplateUsed(page, "main/home_link.html")
                self.assertContains(page, 'href="/"', count=1)
                self.assertContains(page, '/static/main/css/home_link.css')
                toolbar = page.content.decode().split('<header id="toolbar">')[1].split('</header>')[0]
                self.assertIn('<div id="task-tools"></div>', toolbar)
                self.assertIn('aria-label="Antibes home"', toolbar)

    def test_workspace_and_dashboard_version_styles_and_all_imports(self):
        for url in (self.url, reverse("mytodoist_dashboard")):
            with self.subTest(url=url):
                response = self.client.get(url)
                html = response.content.decode()
                version = response.context["version"]
                self.assertRegex(version, r"^[0-9a-f]{16}$")
                entry = f'<script type="module" src="/static/mytodoist/workspace.js?v={version}">'
                mapping = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
                self.assertLess(mapping.start(), html.index(entry))
                imports = json.loads(mapping.group(1))["imports"]
                for script in ASSET_ROOT.glob("*.js"):
                    if script.name != "workspace.js":
                        path = f"/static/mytodoist/{script.name}"
                        self.assertEqual(imports[path], f"{path}?v={version}")
                for style in ("workspace", "dashboard", "phone", "touch", "push-settings"):
                    self.assertIn(f'href="/static/mytodoist/{style}.css?v={version}"', html)

    def test_app_version_is_private_fresh_and_independent_of_tasks(self):
        def check_version():
            with self.assertNumQueries(0):
                response = self.client.get(self.url, {"check": "version"}, HTTP_ACCEPT="application/json")
            self.assertIn("no-store", response["Cache-Control"])
            self.assertEqual(set(response.json()), {"version", "deployed"})
            return response.json()["version"]

        version = check_version()
        self.send("task", title="Private draft", priority=4)
        self.assertEqual(check_version(), version)
        for path in (self.url, reverse("mytodoist_dashboard")):
            page = self.client.get(path)
            self.assertContains(page, f'data-version="{version}"')
            self.assertContains(page, "Last deployed · Houston time")
            self.assertNotContains(page, f'<code>{version}</code>')
            self.assertContains(page, "Check for updates")
            self.assertContains(page, 'id="app-update"')
            self.assertContains(page, "Update now")

        with TemporaryDirectory() as directory:
            extra = Path(directory) / "shell.html"
            extra.write_text("first")
            with patch("mytodoist.views.APP_SHELL", (*APP_SHELL, str(extra))):
                before = check_version()
                extra.write_text("second")
                self.assertNotEqual(check_version(), before)

    def test_verified_deployment_in_houston_time_does_not_change_the_app_version(self):
        version = _workspace_assets()["version"]
        with TemporaryDirectory() as directory, timezone.override("Asia/Tokyo"), patch(
            "mytodoist.deployment.RECORD", Path(directory) / "deployment.json"
        ):
            self.assertContains(self.client.get(self.url), "Not recorded")
            for instant, label in (
                ("2026-12-20T09:30:11Z", "Dec 20, 2026 · 3:30 AM CST"),
                ("2026-07-02T01:35:00Z", "Jul 1, 2026 · 8:35 PM CDT"),
                ("2026-11-01T06:30:00Z", "Nov 1, 2026 · 1:30 AM CDT"),
                ("2026-11-01T07:30:00Z", "Nov 1, 2026 · 1:30 AM CST"),
            ):
                with self.subTest(instant=instant):
                    with patch("mytodoist.deployment.timezone.now", return_value=datetime.fromisoformat(instant)):
                        record_deployment(version, "test-commit")
                    self.assertEqual(deployment_label(version, commit="test-commit"), label)
                    self.assertIsNone(deployment_label("other-version"))
                    for path in (self.url, reverse("mytodoist_dashboard")):
                        page = self.client.get(path)
                        self.assertContains(page, f'<div data-deployed>{label}</div>')
                        self.assertContains(page, f'data-version="{version}"')
                    with self.assertNumQueries(0):
                        check = self.client.get(self.url, {"check": "version"}, HTTP_ACCEPT="application/json")
                    self.assertEqual(check.json(), {"version": version, "deployed": label})

    def test_invalid_deployment_record_never_substitutes_the_current_time(self):
        with TemporaryDirectory() as directory:
            record = Path(directory) / "deployment.json"
            with patch("mytodoist.deployment.RECORD", record):
                for invalid in ("{", "[]", "{}", '{"version":"abc","deployed_at":"2026-01-01T12:00"}'):
                    record.write_text(invalid)
                    self.assertIsNone(deployment_label("abc"))

    def test_changing_a_picker_module_or_style_updates_the_asset_urls(self):
        def version():
            return self.client.get(self.url).context["version"]

        original = version()
        with TemporaryDirectory() as directory:
            root = copytree(ASSET_ROOT, Path(directory) / "mytodoist")
            with patch("mytodoist.views.ASSET_ROOT", root):
                self.assertEqual(version(), original)
                for name in ("suggestions.js", "editors.js", "phone.css", "workspace.js", "app-updates.js"):
                    before = version()
                    asset = root / name
                    asset.write_bytes(asset.read_bytes() + b"/* updated */")
                    self.assertNotEqual(version(), before, name)
                    check = self.client.get(self.url, {"check": "version"}, HTTP_ACCEPT="application/json")
                    self.assertEqual(check.json(), {"version": version(), "deployed": None})

    def test_release_urls_change_when_nginx_receives_the_new_label_styles(self):
        with TemporaryDirectory() as directory:
            source = copytree(ASSET_ROOT, Path(directory) / "source")
            collected = copytree(source, Path(directory) / "mytodoist")
            with patch("mytodoist.views.ASSET_ROOT", source), self.settings(STATIC_ROOT=directory):
                original = _workspace_assets()
                css = source / "workspace.css"
                css.write_bytes(css.read_bytes() + b"/* new label styles */")
                preview = _workspace_assets()
                self.assertNotEqual(preview["version"], original["version"])
                with self.settings(DEBUG=False):
                    self.assertEqual(_workspace_assets(), original)
                    (collected / css.name).write_bytes(css.read_bytes())
                    self.assertEqual(_workspace_assets(), preview)

    @patch("requests.sessions.Session.request", side_effect=AssertionError("External request"))
    @patch("django.utils.timezone.localdate", return_value=date(2026, 12, 18))
    def test_dashboard_and_refresh_share_the_private_task_store(self, _now, _request):
        url = reverse("mytodoist_dashboard")
        old = self.send("task", title="Late", priority=2, due="2026-12-07", time="07:45",
                        recurrence="every Monday", labels=[self.label.id])
        before = self.client.get(self.url, HTTP_ACCEPT="application/json")
        self.assertIn("no-store", before["Cache-Control"])
        self.assertEqual(before.json()["data"], old["data"])
        for day, done in [(date(2026, 12, 10), True), (date(2026, 12, 18), False), (None, False),
                          (date(2026, 12, 22), False)]:
            Task.objects.create(title="Keep", due=day, completed=done)
        page = self.client.get(url)
        self.assertIn("no-store", page["Cache-Control"])
        self.assertEqual(page.context["data"], self.client.get(self.url).context["data"])
        self.assertEqual(len(page.context["data"]["tasks"]), 5)
        self.assertContains(page, '<base href="/mytodoist/">')
        self.assertNotContains(page, "api.todoist.com")
        saved = self.client.post(url, {"action": "pull_old_tasks_to_today"}).json()
        self.assertEqual(saved["updated"], 1)
        self.assertEqual(saved["data"], self.client.get(self.url, HTTP_ACCEPT="application/json").json()["data"])
        self.assertFalse(Task.objects.filter(title="Keep").exclude(revision=1).exists())
        late = Task.objects.get(pk=old["id"])
        self.assertEqual((late.due, late.time, late.revision), (date(2026, 12, 18), time(7, 45), 2))
        self.assertEqual(late.repeat_anchor, date(2026, 12, 7))
        self.assertEqual(late.labels.get(), self.label)
        self.assertEqual(self.client.post(url, {"action": "pull_old_tasks_to_today"}).json()["updated"], 0)
        self.send("task", late, "complete")
        late.refresh_from_db()
        self.assertEqual(late.due, date(2026, 12, 21))

    @patch("django.utils.timezone.localdate", return_value=date(2026, 12, 18))
    def test_repeating_tasks_advance_once_skip_missed_days_and_undo(self, _now):
        result = self.send("task", title="Review", recurrence="EVERY monday and thursday",
                           project=self.work.pk, labels=[self.label.pk], time="08:00", priority=1)
        task = Task.objects.get(pk=result["id"])
        self.assertEqual(task.recurrence, "every Monday and Thursday")
        self.assertEqual(task.due, date(2026, 12, 21))
        self.send("task", task, "complete")
        self.send("task", task, "complete", expected=409)
        task.refresh_from_db()
        self.assertFalse(task.completed)
        self.assertEqual(task.due, date(2026, 12, 24))
        self.assertEqual((task.time, task.project, task.priority), (time(8), self.work, 1))
        self.assertEqual(task.labels.get(), self.label)
        self.send("task", task, "schedule", due="2026-12-21", time="08:00", recurrence=task.recurrence)
        task.refresh_from_db()
        self.assertEqual(task.due, date(2026, 12, 21))
        self.send("task", task, "schedule", due="2026-11-02", recurrence="every 2 weeks")
        task.refresh_from_db()
        self.send("task", task, "complete")
        task.refresh_from_db()
        self.assertEqual(task.due, date(2026, 12, 28))
        self.assertEqual(Task.objects.count(), 1)
        self.send("task", task, "schedule", due="", recurrence="")
        task.refresh_from_db()
        self.assertIsNone(task.repeat_anchor)
        self.assertIsNone(task.due)
        self.assertFalse(task.recurrence)

    @patch("django.utils.timezone.localdate", return_value=date(2026, 12, 18))
    def test_calendar_rules_preserve_month_ends_and_leap_dates(self, _now):
        for rule, start, first, second, third in [
            ("every day", "", "2026-12-18", "2026-12-19", "2026-12-20"),
            ("every weekday", "2026-12-19", "2026-12-21", "2026-12-22", "2026-12-23"),
            ("every Monday", "", "2026-12-21", "2026-12-28", "2027-01-04"),
            ("every month", "2027-01-31", "2027-01-31", "2027-02-28", "2027-03-31"),
            ("every month on the 15th", "", "2027-01-15", "2027-02-15", "2027-03-15"),
            ("every month on the 31st", "2028-02-01", "2028-02-29", "2028-03-31", "2028-04-30"),
            ("every year", "2028-02-29", "2028-02-29", "2029-02-28", "2030-02-28"),
        ]:
            with self.subTest(rule=rule):
                result = self.send("task", title="Review", recurrence=rule, due=start, priority=3)
                task = Task.objects.get(pk=result["id"])
                self.assertEqual(task.due.isoformat(), first)
                for expected in [second, third]:
                    self.send("task", task, "complete")
                    task.refresh_from_db()
                    self.assertEqual(task.due.isoformat(), expected)
        for _ in range(2):
            self.send("task", task, "complete")
            task.refresh_from_db()
        self.assertEqual(task.due, date(2032, 2, 29))
        self.send("task", task, "schedule", recurrence="every month on the 32nd", expected=400)
        self.send("task", task, "schedule", recurrence="every 0 weeks", expected=400)
        self.send("task", task, "schedule", recurrence="every Friday and never", expected=400)

    @patch("django.utils.timezone.localdate", return_value=date(2026, 12, 18))
    def test_batch_complete_advances_repeats_and_rolls_back_on_stale_revision(self, _now):
        saved = self.send("task", title="Read", recurrence="every weekday", time="09:30", priority=2)
        repeat = Task.objects.get(pk=saved["id"])
        one = Task.objects.create(title="One-off")
        self.send("task", action="batch", field="complete", selected=[f"{repeat.pk}:1", f"{one.pk}:2"], expected=409)
        repeat.refresh_from_db()
        self.assertEqual(repeat.due, date(2026, 12, 18))
        self.send("task", action="batch", field="complete", selected=[f"{repeat.pk}:1", f"{one.pk}:1"])
        one.refresh_from_db()
        repeat.refresh_from_db()
        self.assertTrue(one.completed)
        self.assertFalse(repeat.completed)
        self.assertEqual((repeat.due, repeat.time), (date(2026, 12, 21), time(9, 30)))
        self.send("task", action="batch", field="due", due="", selected=[f"{repeat.pk}:2"])
        repeat.refresh_from_db()
        self.assertEqual((repeat.due, repeat.time, repeat.recurrence, repeat.repeat_anchor), (None, None, "", None))

    def test_task_lifecycle_preserves_other_fields_and_labels(self):
        values = self.send("task", title="Plan", description="First line\nSecond line", priority=2,
                           due="2026-12-20", time="08:15", labels=[self.label.id])
        row = values["data"]["tasks"][0]
        self.assertEqual(row["labels"], [self.label.id])
        self.assertIsNone(row["project_id"])
        task = Task.objects.get(id=values["id"])
        self.send("task", task, "schedule", due="2026-12-21", time="09:20")
        task.refresh_from_db()
        self.assertEqual((task.due, task.time), (date(2026, 12, 21), time(9, 20)))
        self.assertEqual(task.labels.get(), self.label)
        for action, completed in [("complete", True), ("reopen", False)]:
            self.send("task", task, action)
            task.refresh_from_db()
            self.assertEqual(task.completed, completed)
        self.send("task", task, title="Plan again", priority=1, project=self.work.id)
        task.refresh_from_db()
        self.assertEqual(task.project, self.work)
        self.assertIsNone(task.due)
        self.assertFalse(task.labels.exists())
        self.send("task", task, "delete")
        self.assertFalse(Task.objects.exists())

    def test_projects_labels_and_filters_share_the_extended_palette(self):
        colors = self.client.get(self.url).context["options"]["colors"]
        self.assertGreaterEqual(len(set(colors)), 24)
        self.assertEqual(len(colors), len(set(colors)))
        self.assertTrue({"charcoal", "red", "orange", "green", "teal", "blue", "purple", "pink"} <= set(colors))
        for kind, model, color, fields in [
            ("project", Project, "mint_green", {"icon": "work", "favorite": "on"}),
            ("label", Label, "berry_red", {}),
            ("filter", SavedFilter, "sky_blue", {"project": self.work.id}),
        ]:
            with self.subTest(kind=kind):
                choices = model._meta.get_field("color").choices
                self.assertEqual(list(colors), [key for key, _ in choices])
                saved = self.send(kind, name="Palette", color=color, **fields)
                item = model.objects.get(pk=saved["id"])
                self.send(kind, item, name="Palette", color="unknown", expected=400, **fields)
                item.refresh_from_db()
                self.assertEqual((item.color, item.revision), (color, 1))

    def test_project_icons_share_the_model_choices_and_reject_unknown_values(self):
        icons = self.client.get(self.url).context["options"]["icons"]
        self.assertEqual(list(icons), [key for key, _ in Project._meta.get_field("icon").choices])
        self.assertGreaterEqual(len(set(icons)), 128)
        self.assertEqual(tuple(icons[:8]), ("hash", "work", "home", "book", "leaf", "heart", "plane", "star"))
        self.send("project", self.work, name="Example", icon="warehouse", color="purple", favorite="on")
        self.work.refresh_from_db()
        self.send("project", self.work, name="Example", icon="unknown", color="red", expected=400)
        self.work.refresh_from_db()
        self.assertEqual((self.work.icon, self.work.color, self.work.favorite, self.work.revision),
                         ("warehouse", "purple", True, 2))
        self.assertEqual(self.client.get(self.url).context["data"]["projects"][0]["icon"], "warehouse")

    def test_label_and_filter_icons_keep_their_defaults_and_accept_every_project_icon(self):
        icons = self.client.get(self.url).context["options"]["icons"]
        for kind, model, conditions in [
            ("label", Label, {}),
            ("filter", SavedFilter, {"project": self.work.pk, "label": self.label.pk, "priority": 1}),
        ]:
            with self.subTest(kind=kind):
                choices = model._meta.get_field("icon").choices
                self.assertEqual([key for key, _ in choices], [kind, *icons])
                fields = {"color": "navy", "favorite": "on", **conditions}
                result = self.send(kind, name="New", **fields)
                item = model.objects.get(pk=result["id"])
                self.assertEqual(item.icon, kind)
                self.send(kind, item, name="New", icon="credit-card", **fields)
                self.send(kind, item, name="Stale", icon="work", expected=409, **fields)
                item.refresh_from_db()
                # Older open forms still submit renames without the icon.
                self.send(kind, item, name="Renamed", **fields)
                item.refresh_from_db()
                self.send(kind, item, name="Invalid", icon="unknown", expected=400, **fields)
                rows = self.client.get(self.url).context["data"][kind + "s"]
                row = next(row for row in rows if row["id"] == item.pk)
                self.assertEqual((row["name"], row["icon"], row["color"], row["favorite"], row["revision"]),
                                 ("Renamed", "credit-card", "navy", True, 3))
                self.send(kind, item, name="Renamed", icon=kind, **fields)
                item.refresh_from_db()
                self.assertEqual(item.icon, kind)

    def test_favorites_and_saved_filters_survive_rename(self):
        result = self.send("filter", name="Next", project=self.work.id, priority=1, date="day-after",
                           label=self.label.id, color="green", favorite="on")
        saved = SavedFilter.objects.get(pk=result["id"])
        self.assertTrue(saved.favorite)
        self.send("project", self.work, name="Renamed", icon="work", color="green", favorite="on")
        self.work.refresh_from_db()
        self.assertTrue(self.work.favorite)
        self.assertEqual(saved.project.name, "Renamed")
        self.send("label", self.label, "favorite")
        self.label.refresh_from_db()
        self.assertTrue(self.label.favorite)
        self.send("filter", saved, "unfavorite")
        saved.refresh_from_db()
        self.assertFalse(saved.favorite)
        self.send("project", self.work, "delete", expected=409)
        self.send("label", self.label, "delete", expected=409)
        self.send("filter", saved, "delete")
        self.send("label", self.label, "delete")
        self.assertFalse(Label.objects.exists())

    def test_deleting_a_project_keeps_tasks_in_inbox(self):
        task = Task.objects.create(title="Keep me", project=self.work)
        self.send("project", self.work, "delete")
        task.refresh_from_db()
        self.assertIsNone(task.project_id)

    def test_batch_edits_only_the_selected_tasks_and_preserves_times_and_labels(self):
        first = Task.objects.create(title="First", due=date(2026, 12, 21), time=time(11, 30))
        first.labels.add(self.label)
        second = Task.objects.create(title="Second")
        untouched = Task.objects.create(title="Third")

        def apply(field, **changes):
            selected = [f"{item.pk}:{item.revision}" for item in (first, second)]
            self.send("task", action="batch", field=field, selected=selected, **changes)
            first.refresh_from_db()
            second.refresh_from_db()

        apply("due", due="2027-01-02")
        self.assertEqual(first.time, time(11, 30))
        self.assertEqual(second.due, date(2027, 1, 2))
        apply("project", project=self.work.id)
        self.assertEqual(second.project, self.work)
        apply("priority", priority=1)
        apply("complete")
        for task in (first, second):
            self.assertTrue(task.completed)
            self.assertEqual(task.priority, 1)
        apply("due", due="")
        apply("project", project="")
        self.assertIsNone(first.due)
        self.assertIsNone(first.time)
        self.assertIsNone(first.project)
        self.assertEqual(first.labels.get(), self.label)
        untouched.refresh_from_db()
        self.assertEqual(untouched.revision, 1)

    def test_batch_checks_all_revisions_and_rejects_invalid_fields(self):
        first = Task.objects.create(title="First")
        second = Task.objects.create(title="Second", revision=2)
        self.send("task", action="batch", field="complete",
                  selected=[f"{first.pk}:1", f"{second.pk}:1"], expected=409)
        for payload in [
            {"field": "title", "title": "Unexpected"},
            {"field": "priority", "priority": "9"},
            {"field": "due", "due": "2026-02-31"},
            {"field": "project", "project": "9999"},
            {"field": "project"},
            {"field": "complete", "selected": []},
            {"field": "complete", "selected": [f"{first.pk}:1", "invalid"]},
        ]:
            with self.subTest(payload=payload):
                self.send("task", action="batch", expected=400, **{"selected": [f"{first.pk}:1"], **payload})
        first.refresh_from_db()
        self.assertEqual(first.revision, 1)
        self.assertFalse(first.completed)

    def test_rejects_stale_changes(self):
        task = Task.objects.create(title="Original")
        self.send("task", task, title="Edited elsewhere", priority=1)
        self.send("task", task, title="Out of date", priority=4, expected=409)
        self.send("task", task, "delete", expected=409)
        task.refresh_from_db()
        self.assertEqual(task.title, "Edited elsewhere")

    def test_invalid_action_or_input_cannot_partially_update_a_task(self):
        task = Task.objects.create(title="Existing")
        for fields in [
            {"priority": 9}, {"title": "  "}, {"due": "2026-02-30"}, {"time": "09:30"},
            {"project": 999}, {"labels": [self.label.id, 999]}, {"action": "favorite"},
        ]:
            with self.subTest(fields=fields):
                self.send("task", task, expected=400, **{"title": "Update", "priority": 1, **fields})
        self.send("unknown", expected=400)
        self.send("label", name="review", color="red", expected=400)
        self.send("filter", name="Empty", color="blue", expected=400)
        self.send("project", name="Inbox", color="green", icon="hash", expected=400)
        task.refresh_from_db()
        self.assertEqual((task.title, task.revision), ("Existing", 1))
        self.assertFalse(task.labels.exists())
