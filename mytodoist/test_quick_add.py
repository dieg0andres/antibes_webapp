from unittest.mock import patch

from django.contrib.auth.hashers import make_password
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from .models import Label, Project, Task


@override_settings(
    DEBUG=True, LOCAL_APP_DIRECTORY=True, PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False,
    ALLOWED_HOSTS=["localhost", "app.antibesln.com"], MYTODOIST_AI_ENABLED=True,
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}},
)
class QuickAddTests(TestCase):
    def setUp(self):
        self.client = Client(HTTP_HOST="localhost")
        self.url = reverse("mytodoist_quick_add")

    def test_minimal_page_uses_the_same_editor_without_sending_existing_tasks(self):
        self.assertEqual(self.url, "/quick-add/")
        self.assertContains(self.client.get("/"), f'href="{self.url}"')
        task = Task.objects.create(title="Unrelated private task")
        task.pictures.create(filename="a" * 32 + ".bin", document_name="Private.pdf")
        Project.objects.create(name="Work")
        Label.objects.create(name="Calls")
        response = self.client.get(self.url)
        self.assertIn("no-store", response["Cache-Control"])
        self.assertContains(response, 'id="quick-capture"')
        self.assertContains(response, 'class="capture-back" href="/mytodoist/"')
        self.assertContains(response, 'placeholder="Type or dictate a task"')
        self.assertContains(response, 'Fill with AI')
        self.assertContains(response, 'id="editor"')
        self.assertContains(response, 'id="api" action="/mytodoist/"')
        self.assertIsNone(response.context["options"]["push"])
        self.assertContains(response, f'capture.css?v={response.context["version"]}')
        for text in ('id="sidebar"', 'id="dock"', 'id="page"', task.title, "Private.pdf"):
            self.assertNotContains(response, text)
        self.assertEqual(set(response.context["data"]), {"projects", "labels"})
        self.assertEqual(response.context["data"]["projects"][0]["name"], "Work")
        self.assertEqual(response.context["data"]["labels"][0]["name"], "Calls")
        self.assertEqual(response.context["options"]["aiDraft"], reverse("mytodoist_ai_draft"))
        limits = response.context["options"]["pictureLimits"]
        self.assertEqual((limits["count"], limits["fileMB"], limits["batchMB"]), (10, 16, 32))
        self.assertIn(".xlsx", limits["extensions"])
        self.assertEqual(self.client.post(self.url, {"title": "Cannot save here"}).status_code, 405)
        self.assertEqual(Task.objects.count(), 1)

    def test_old_bookmark_reaches_the_new_install_page_without_forwarding_writes(self):
        old = "/mytodoist/quick-add/"
        self.assertRedirects(self.client.get(old), self.url)
        self.assertEqual(self.client.head(old).url, self.url)
        self.assertEqual(self.client.post(old, {"action": "save"}).status_code, 405)
        self.assertFalse(Task.objects.exists())

    @override_settings(MYTODOIST_AI_ENABLED=False)
    def test_disabled_ai_still_allows_manual_review(self):
        page = self.client.get(self.url)
        self.assertContains(page, "Review task")
        self.assertNotContains(page, "Fill with AI")
        self.assertFalse(page.context["options"]["aiDraft"])

    @override_settings(PRIVATE_PASSWORD_HASH=make_password("fixture"), CSRF_COOKIE_SECURE=True)
    def test_quick_add_unlock_stays_in_scope_and_draft_rejects_files(self):
        client = Client(HTTP_HOST="app.antibesln.com", REMOTE_ADDR="192.0.2.1", enforce_csrf_checks=True)
        page = client.get("/mytodoist/quick-add/", secure=True, follow=True)
        self.assertEqual(page.redirect_chain, [(self.url, 302)])
        self.assertContains(page, 'action="https://app.antibesln.com/quick-add/"')
        self.assertContains(page, "/quick-add/manifest.webmanifest")
        self.assertNotContains(page, "quick-capture")
        headers = {"HTTP_ORIGIN": "https://app.antibesln.com", "secure": True,
                   "HTTP_X_CSRFTOKEN": page.cookies["csrftoken"].value}
        unlocked = client.post(self.url, {"action": "unlock", "password": "fixture"}, **headers)
        self.assertEqual(unlocked.url, self.url)
        self.assertContains(client.get(self.url, secure=True), 'id="quick-capture"')
        with patch("mytodoist.ai_entry.client.ask") as ask:
            result = client.post(reverse("mytodoist_ai_draft"), {
                "message": "Call Alex", "documents": SimpleUploadedFile("sample.txt", b"Private"),
            }, **headers)
            self.assertEqual(result.status_code, 400)
            ask.assert_not_called()
        self.assertFalse(Task.objects.exists())
