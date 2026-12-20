from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.contrib.auth.hashers import make_password
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import transaction
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from PIL import Image

from .models import Task, TaskImage
from .pictures import MAX_PICTURES


def upload(fmt="PNG", color="blue", orientation=None):
    buf = BytesIO()
    image = Image.new("RGB", (500, 400), color)
    exif = image.getexif()
    exif[270] = "private note"
    if orientation:
        exif[274] = orientation
    image.save(buf, fmt, exif=exif)
    # Original names and declared types must never determine storage or output.
    return SimpleUploadedFile("sensitive-name.jpg", buf.getvalue(), "image/jpeg")


@override_settings(
    ALLOWED_HOSTS=["localhost", "app.antibesln.com"], DEBUG=True, LOCAL_APP_DIRECTORY=True,
    PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False, CSRF_COOKIE_SECURE=False,
)
class TaskPictureTests(TestCase):
    def setUp(self):
        self.client = Client(HTTP_HOST="localhost")
        self.url = reverse("mytodoist")
        self.folder = Path(self.enterContext(TemporaryDirectory())) / "pictures"
        self.enterContext(self.settings(MYTODOIST_IMAGE_DIR=self.folder))

    def save(self, task=None, status=200, **values):
        data = {"kind": "task", "action": "save", "title": "Sample", "description": "plain text", "priority": 4}
        if task:
            data.update(id=task.pk, revision=task.revision)
        response = self.client.post(self.url, {**data, **values})
        self.assertEqual(response.status_code, status, response.content[:200])
        return response.json()

    def picture_url(self, pk):
        return reverse("mytodoist_picture", args=(pk,))

    def test_multiple_pictures_only_load_in_editor_and_keep_order_across_changes(self):
        result = self.save(pictures=[upload(), upload("JPEG", "orange", 6)])
        task = Task.objects.get()
        self.assertEqual(task.description, "plain text")
        a, b = task.pictures.order_by("pk")
        self.assertEqual(result["data"]["tasks"][0]["pictures"], [a.pk, b.pk])
        self.assertRegex(a.filename, r"^[a-f0-9]{32}\.png$")
        self.assertTrue(b.filename.endswith(".jpg"))
        self.assertEqual((self.folder / a.filename).stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.folder.stat().st_mode & 0o777, 0o700)
        for url in (self.url, reverse("mytodoist_dashboard")):
            self.assertNotContains(self.client.get(url), a.filename)
        full = self.client.get(self.picture_url(b.pk))
        self.assertEqual(full["Content-Type"], "image/jpeg")
        self.assertIn("no-store", full["Cache-Control"])
        with Image.open(BytesIO(b"".join(full.streaming_content))) as image:
            self.assertEqual(image.size, (400, 500))
            self.assertFalse(image.getexif())
        small = self.client.get(self.picture_url(a.pk), {"preview": "1"})
        self.assertEqual(small["Content-Type"], "image/png")
        self.assertIn("no-store", small["Cache-Control"])
        with Image.open(BytesIO(small.content)) as image:
            self.assertEqual(image.size, (300, 240))
        self.save(task, title="Text-only change")
        task.refresh_from_db()
        self.save(task, action="schedule", due="2030-04-01")
        task.refresh_from_db()
        self.save(task, action="complete")
        task.refresh_from_db()
        self.assertEqual(task.pictures.count(), 2)
        self.assertTrue(task.completed)
        with self.captureOnCommitCallbacks(execute=True):
            result = self.save(task, remove_picture=[a.pk], pictures=[upload("WEBP")])
        self.assertFalse((self.folder / a.filename).exists())
        self.assertEqual(self.client.get(self.picture_url(a.pk), {"preview": 1}).status_code, 404)
        self.assertEqual(result["data"]["tasks"][0]["pictures"], [b.pk, task.pictures.latest("pk").pk])
        self.assertEqual(len(list(self.folder.iterdir())), 2)
        with self.captureOnCommitCallbacks(execute=True):
            task.delete()
        self.assertFalse(TaskImage.objects.exists())
        self.assertFalse(list(self.folder.iterdir()))

    def test_stale_and_foreign_edits_cannot_remove_or_leave_pictures(self):
        self.save(pictures=[upload()])
        task = Task.objects.get()
        picture = task.pictures.get()
        other = Task.objects.create(title="Other")
        self.save(other, status=400, remove_picture=picture.pk, pictures=[upload()])
        self.save(task, status=409, revision=2, remove_picture=picture.pk, pictures=[upload()])
        self.save(task, status=400, title="", remove_picture=picture.pk, pictures=[upload()])
        other.refresh_from_db()
        self.assertEqual((other.title, other.revision), ("Other", 1))
        self.assertEqual(list(self.folder.iterdir()), [self.folder / picture.filename])
        self.assertEqual(TaskImage.objects.get().pk, picture.pk)

    def test_task_delete_rollback_keeps_file_and_row(self):
        self.save(pictures=[upload()])
        picture = TaskImage.objects.get()
        with self.captureOnCommitCallbacks(execute=True):
            with transaction.atomic():
                Task.objects.all().delete()
                transaction.set_rollback(True)
        self.assertTrue((self.folder / picture.filename).is_file())
        self.assertEqual(TaskImage.objects.get().pk, picture.pk)

    def test_invalid_batch_rejects_entire_save_and_cleans_up(self):
        invalid = SimpleUploadedFile("broken.png", b"<svg></svg>", "image/png")
        self.save(status=400, pictures=[upload(), invalid])
        self.save(status=400, pictures=[upload() for _ in range(MAX_PICTURES + 1)])
        with patch("mytodoist.pictures.MAX_FILE_MB", 0):
            self.save(status=400, pictures=[upload()])
        with patch("mytodoist.pictures.MAX_BATCH_MB", 0):
            self.save(status=400, pictures=[upload()])
        self.save(status=400, kind="project", name="Not a task", pictures=upload())
        self.assertFalse(Task.objects.exists())
        self.assertFalse(list(self.folder.iterdir()))

    def test_reject_full_task_without_overwriting_existing_data(self):
        self.save(pictures=[upload()])
        task = Task.objects.get()
        with patch("mytodoist.pictures.MAX_PICTURES", 1):
            self.save(task, status=400, pictures=[upload()])
        self.assertEqual(task.pictures.count(), 1)
        self.assertEqual(len(list(self.folder.iterdir())), 1)

    def test_no_path_traversal_or_symlink_reads(self):
        task = Task.objects.create(title="Sample")
        self.folder.mkdir()
        outside = self.folder.parent / "secret.png"
        outside.write_bytes(b"private")
        name = "0" * 32 + ".png"
        (self.folder / name).symlink_to(outside)
        for filename in ("../secret.png", name, "a" * 32 + ".jpg"):
            picture = task.pictures.create(filename=filename)
            for preview in (0, 1):
                self.assertEqual(self.client.get(self.picture_url(picture.pk), {"preview": preview}).status_code, 404)
        self.assertEqual(self.client.get(self.picture_url(2**63)).status_code, 404)

    @override_settings(PRIVATE_PASSWORD_HASH=make_password("test"), CACHES={
        "default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"},
    })
    def test_locked_requests_cannot_read_or_upload(self):
        client = Client(HTTP_HOST="app.antibesln.com", REMOTE_ADDR="192.0.2.1", enforce_csrf_checks=True)
        origin = {"HTTP_ORIGIN": "https://app.antibesln.com", "secure": True}
        token = client.get(self.url, secure=True).cookies["csrftoken"].value
        data = {"kind": "task", "action": "save", "title": "Sample", "priority": 4}
        self.assertEqual(client.post(self.url, {**data, "pictures": upload()},
                                     HTTP_X_CSRFTOKEN=token, **origin).status_code, 403)
        client.post("/", {"page": "mytodoist", "password": "test"}, HTTP_X_CSRFTOKEN=token, **origin)
        self.assertEqual(client.post(self.url, {**data, "pictures": upload()}, **origin).status_code, 403)
        self.assertFalse(self.folder.exists())
        self.assertEqual(client.post(self.url, {**data, "pictures": upload()},
                                     HTTP_X_CSRFTOKEN=token, **origin).status_code, 200)
        url = self.picture_url(TaskImage.objects.get().pk)
        for preview in (0, 1):
            res = client.get(url, {"preview": preview}, secure=True)
            self.assertEqual(res.status_code, 200)
            self.assertIn("no-store", res["Cache-Control"])
            res.close()
        client.post("/", {"action": "lock"}, HTTP_X_CSRFTOKEN=token, **origin)
        for preview in (0, 1):
            self.assertEqual(client.get(url, {"preview": preview}, secure=True).status_code, 403)
