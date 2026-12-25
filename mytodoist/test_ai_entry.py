from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from ai.client import AIError
from .models import Label, Project, Task


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    ALLOWED_HOSTS=["localhost", "app.antibesln.com"], MYTODOIST_AI_ENABLED=True, MYFINANCE_AI_ENABLED=False,
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "todoist-ai"}},
)
class TaskDraftTests(TestCase):
    def setUp(self):
        cache.clear()
        self.enterContext(self.settings(CACHE_DIR=Path(self.enterContext(TemporaryDirectory()))))
        self.client = Client(HTTP_HOST="localhost", enforce_csrf_checks=True)
        self.url = reverse("mytodoist_ai_draft")
        self.page = self.client.get(reverse("mytodoist"))
        self.token = self.page.cookies["csrftoken"].value
        self.ask = self.enterContext(patch("mytodoist.ai_entry.client.ask"))
        self.ask.return_value = dict(title="Call Ana", description="", project=None, labels=[],
                                     due=None, time=None, priority=None, review="")

    def post(self, message="Call Ana", **extra):
        return self.client.post(self.url, {"message": message, **extra}, HTTP_X_CSRFTOKEN=self.token)

    def test_one_request_includes_current_names_without_other_task_data(self):
        Task.objects.create(title="Unrelated private task", description="Private details")
        Project.objects.create(name="Summer Trip", favorite=True)
        Project.objects.create(name="Work")
        Label.objects.create(name="Errands")
        Label.objects.create(name="Calls")
        message = "Call Ana tomorrow at nine AM, summer vacation project, label errand, priority two."
        self.ask.return_value.update(project="Summer Trip", labels=["Errands"], priority=2,
                                     due="2027-01-01", time="09:00")
        with patch("django.utils.timezone.now", return_value=datetime(2027, 1, 1, 3, 30, tzinfo=timezone.utc)):
            response = self.post(message, description="Private note", projects="Fake project", labels="Fake label")
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response["Cache-Control"])
        self.assertEqual(response.json(), self.ask.return_value)
        self.ask.assert_called_once()
        _, data, schema = self.ask.call_args.args
        self.assertEqual(data, {"message": message, "now": "2026-12-31T21:30-06:00",
                                "weekday": "Thursday", "zone": "America/Chicago",
                                "projects": ["Inbox", "Summer Trip", "Work"], "labels": ["Calls", "Errands"]})
        self.assertFalse(schema["additionalProperties"])
        self.assertCountEqual(schema["required"], self.ask.return_value)
        self.assertEqual(Task.objects.get().title, "Unrelated private task")
        self.assertEqual(Project.objects.count(), 2)
        self.assertEqual(Label.objects.count(), 2)

    def test_missing_fields_are_distinct_from_explicit_clear_and_inbox(self):
        self.assertEqual(self.post().json(), self.ask.return_value)
        self.assertEqual(self.ask.call_args.args[1]["projects"], ["Inbox"])
        self.assertEqual(self.ask.call_args.args[1]["labels"], [])
        self.ask.return_value.update(due="", project="Inbox")
        self.assertEqual(self.post("Call Ana, in Inbox with no date").json(), self.ask.return_value)
        self.assertFalse(Task.objects.exists())

    def test_disabled_locked_or_invalid_requests_do_not_contact_astra(self):
        self.assertEqual(self.page.context["options"]["aiDraft"], self.url)
        with self.settings(MYTODOIST_AI_ENABLED=False, MYFINANCE_AI_ENABLED=True):
            self.assertFalse(self.client.get(reverse("mytodoist")).context["options"]["aiDraft"])
            self.assertEqual(self.post().status_code, 404)
        with self.settings(PRIVATE_PASSWORD_HASH="locked"):
            self.assertEqual(self.post().status_code, 403)
        self.assertEqual(self.client.get(self.url).status_code, 405)
        self.assertEqual(self.client.post(self.url, {"message": "test"}).status_code, 403)
        for invalid in (" ", "x" * 501, "a\x00b"):
            self.assertEqual(self.post(invalid).status_code, 400)
        self.assertEqual(self.post(audio=SimpleUploadedFile("clip.wav", b"audio")).status_code, 400)
        self.ask.assert_not_called()

    def test_invalid_provider_output_cannot_be_applied(self):
        original = self.ask.return_value
        for changes in ({"id": 1}, {"title": " "}, {"title": "x" * 501}, {"description": None},
                        {"title": "Call\nPay"}, {"time": "25:00"}, {"time": "11:30:00"},
                        {"due": "2026-02-29"}, {"due": "", "time": "11:00"}, {"project": 1},
                        {"labels": [""]}, {"labels": [1]}, {"labels": "Calls"}, {"priority": True},
                        {"priority": 5}, {"review": ["broken"]}):
            with self.subTest(changes=changes):
                self.ask.return_value = {**original, **changes}
                self.assertEqual(self.post().status_code, 422)
        self.assertFalse(Task.objects.exists())

    def test_failure_and_throttle_are_independent_of_finance_and_manual_entry(self):
        cache.set("myfinance-ai-requests", ["untouched"])
        self.ask.side_effect = AIError("Astra unavailable")
        for _ in range(18):
            response = self.post()
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error"], "AI is unavailable. Try again or add the task manually.")
        throttled = self.post()
        self.assertEqual(throttled.status_code, 429)
        self.assertTrue(1 <= int(throttled["Retry-After"]) <= 60)
        self.assertEqual(self.ask.call_count, 18)
        self.assertEqual(cache.get("myfinance-ai-requests"), ["untouched"])
        saved = self.client.post(reverse("mytodoist"), dict(kind="task", action="save", title="Call Ana", priority=4),
                                 HTTP_X_CSRFTOKEN=self.token)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(Task.objects.get().title, "Call Ana")
