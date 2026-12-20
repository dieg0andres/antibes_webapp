from datetime import date
from unittest.mock import patch

from django.contrib.auth.models import Permission, User
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Label, Project, SavedFilter, Task
from .revisions import StaleEdit
from .views import edit, snapshot


def url(model, action, *args):
    return reverse(f"admin:mytodoist_{model._meta.model_name}_{action}", args=args)


@override_settings(SECURE_SSL_REDIRECT=False)
class MyTodoistAdminTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.owner = User.objects.create_superuser(username="owner")

    def setUp(self):
        self.client.force_login(self.owner)

    def create(self, model, **fields):
        link = url(model, "add")
        self.assertNotContains(self.client.get(link), 'name="revision"')
        result = self.client.post(link, fields)
        self.assertRedirects(result, url(model, "changelist"))
        obj = model.objects.latest("pk")
        self.assertEqual(obj.revision, 1)
        return obj

    def change(self, obj, **fields):
        path = url(obj, "change", obj.pk)
        self.assertContains(self.client.get(path), f'name="revision" value="{obj.revision}"')
        response = self.client.post(path, {"revision": obj.revision, **fields})
        self.assertRedirects(response, url(obj, "changelist"))
        old = obj.revision
        obj.refresh_from_db()
        self.assertEqual(obj.revision, old + 1)

    def delete(self, obj):
        path = url(obj, "delete", obj.pk)
        self.assertContains(self.client.get(path), f'name="revision" value="{obj.revision}"')
        response = self.client.post(path, {"post": "yes", "revision": obj.revision})
        self.assertRedirects(response, url(obj, "changelist"))
        self.assertFalse(type(obj).objects.filter(pk=obj.pk).exists())

    def test_manage_all_records_and_keep_workspace_relations(self):
        project = self.create(Project, name="Work", color="blue", icon="work")
        label = self.create(Label, name="Today", color="green")
        saved = self.create(SavedFilter, name="Review", color="red", project=project.pk, label=label.pk)
        task = self.create(Task, title="Fresh", project=project.pk, labels=[label.pk], priority=2)
        self.change(project, name="Office", color="teal", icon="work", favorite="on")
        self.change(label, name="Urgent", icon="lightning", color="pink")
        self.change(saved, name="Office review", icon="office", color="red",
                    project=project.pk, label=label.pk, priority=1)
        self.assertEqual((label.icon, saved.icon), ("lightning", "office"))
        self.change(task, title="Ready", priority=1, project=project.pk, labels=[label.pk], completed="on")
        self.assertTrue(task.completed)
        self.assertIsNotNone(task.completed_at)
        self.assertTrue(project.favorite)
        self.assertEqual(snapshot()["tasks"][0]["labels"], [label.pk])
        self.assertEqual(snapshot()["filters"][0]["priority"], 1)
        self.assertContains(self.client.get(url(Task, "changelist"), {"q": "Urgent"}), "Ready")
        self.change(task, title="Reopened", priority=1, project=project.pk, labels=[label.pk])
        self.assertFalse(task.completed)
        self.assertIsNone(task.completed_at)
        for obj in (project, label):
            protected = self.client.post(url(obj, "delete", obj.pk), {"post": "yes", "revision": obj.revision})
            self.assertContains(protected, "protected")
            self.assertTrue(type(obj).objects.filter(pk=obj.pk).exists())
        self.delete(saved)
        self.delete(label)
        self.delete(project)
        task.refresh_from_db()
        self.assertIsNone(task.project)
        self.assertFalse(task.labels.exists())
        self.delete(task)

    def test_workspace_form_rules_and_internal_fields(self):
        for model, fields, error in (
            (Project, {"name": "Inbox", "color": "blue", "icon": "work"}, "Inbox is built in"),
            (SavedFilter, {"name": "Empty", "color": "red"}, "at least one condition"),
            (Task, {"title": "Time", "priority": 1, "time": "12:00"}, "Choose a date"),
            (Task, {"title": "Rule", "priority": 1, "recurrence": "never"}, "Try every day"),
        ):
            with self.subTest(error=error):
                self.assertContains(self.client.post(url(model, "add"), fields), error)
                self.assertFalse(model.objects.exists())
        label = self.create(Label, name="Review", color="blue", revision=42)
        response = self.client.post(url(Label, "add"), {"name": "REVIEW", "color": "blue"})
        self.assertContains(response, "already in use")
        self.assertEqual(Label.objects.get(), label)

    @patch("django.utils.timezone.localdate", return_value=date(2027, 1, 31))
    def test_repeating_completion_preserves_calendar_anchor(self, _today):
        fields = {"title": "Month end", "priority": 2, "recurrence": "EVERY MONTH", "time": "09:00"}
        task = self.create(Task, **fields)
        self.assertEqual(task.repeat_anchor, date(2027, 1, 31))
        self.assertEqual(task.recurrence, "every month")
        for expected in (date(2027, 2, 28), date(2027, 3, 31)):
            self.change(task, **fields, due=task.due, completed="on")
            self.assertFalse(task.completed)
            self.assertIsNone(task.completed_at)
            self.assertEqual(task.due, expected)
            self.assertEqual(task.repeat_anchor, date(2027, 1, 31))
        self.change(task, title=task.title, priority=2, recurrence="")
        self.assertIsNone(task.repeat_anchor)

    def test_stale_saves_and_deletes_cannot_overwrite_the_other_editor(self):
        task = self.create(Task, title="Initial", priority=1)
        self.change(task, title="From admin", priority=1)
        workspace = {"kind": "task", "id": str(task.pk), "action": "save", "title": "From workspace",
                     "priority": "3", "revision": "1"}
        with self.assertRaises(StaleEdit):
            edit(workspace)
        edit({**workspace, "revision": "2"})
        for action in ("change", "delete"):
            response = self.client.post(url(task, action, task.pk), {
                "post": "yes", "revision": "2", "title": "Lost edit", "priority": 2,
            }, follow=True)
            self.assertContains(response, "This record changed")
            task.refresh_from_db()
            self.assertEqual((task.title, task.revision), ("From workspace", 3))
        self.assertNotContains(self.client.get(url(Task, "changelist")), "delete_selected")

    def test_view_only_staff_cannot_edit(self):
        staff = User.objects.create_user(username="staff", is_staff=True)
        staff.user_permissions.add(Permission.objects.get(codename="view_task"))
        self.client.force_login(staff)
        task = Task.objects.create(title="Visible")
        self.assertContains(self.client.get(url(Task, "change", task.pk)), "Visible")
        for link in (url(Task, "change", task.pk), url(Task, "delete", task.pk), url(Task, "add")):
            self.assertEqual(self.client.post(link, {"title": "Changed", "priority": 2, "revision": 1}).status_code, 403)
        self.assertEqual(Task.objects.get().title, "Visible")
