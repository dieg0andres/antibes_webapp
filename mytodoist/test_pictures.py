from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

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

    def test_documents_are_private_downloads_and_only_explicit_removals_change_them(self):
        name, body = 'Résumé & notes.TXT', b"Sample text"
        result = self.save(pictures=upload(), documents=SimpleUploadedFile(name, body, "text/html"))
        task = Task.objects.get()
        picture, doc = task.pictures.order_by("pk")
        row = result["data"]["tasks"][0]
        self.assertEqual(row["pictures"], [picture.pk])
        self.assertEqual(row["documents"], [{"id": doc.pk, "name": name}])
        self.assertEqual(row["description"], "plain text")
        self.assertRegex(doc.filename, r"^[a-f0-9]{32}\.bin$")
        self.assertNotIn(doc.filename, str(row))
        stored = self.folder / doc.filename
        self.assertEqual(stored.stat().st_mode & 0o777, 0o600)
        url = reverse("mytodoist_file", args=(doc.pk,))
        response = self.client.get(url)
        self.assertEqual(response["Content-Type"], "application/octet-stream")
        self.assertEqual(response["X-Content-Type-Options"], "nosniff")
        self.assertIn("no-store", response["Cache-Control"])
        self.assertIn("attachment; filename*=utf-8''R%C3%A9sum%C3%A9", response["Content-Disposition"])
        self.assertEqual(b"".join(response.streaming_content), body)
        for wrong in (self.picture_url(doc.pk), self.picture_url(doc.pk) + "?preview=1",
                      reverse("mytodoist_file", args=(picture.pk,)), reverse("mytodoist_file", args=(2**63,))):
            self.assertEqual(self.client.get(wrong).status_code, 404)
        with self.settings(PRIVATE_PASSWORD_HASH="locked"):
            self.assertEqual(self.client.get(url).status_code, 403)
            self.save(task, status=403, documents=SimpleUploadedFile("new.txt", body))
        other = Task.objects.create(title="Other")
        self.save(other, status=400, remove_document=doc.pk)
        self.save(task, title="Text only")
        task.refresh_from_db()
        self.assertEqual(stored.read_bytes(), body)
        with self.captureOnCommitCallbacks(execute=True):
            self.save(task, remove_document=doc.pk)
        self.assertFalse(stored.exists())
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(task.pictures.get(), picture)

    def test_attachment_limits_combine_documents_and_pictures_and_retry_is_atomic(self):
        def note():
            return SimpleUploadedFile("notes.csv", b"one,two\n")

        self.save(status=400, documents=[note() for _ in range(MAX_PICTURES)], pictures=upload())
        with patch("mytodoist.pictures.MAX_BATCH_MB", 0):
            self.save(status=400, documents=note())
        with patch("mytodoist.pictures.MAX_FILE_MB", 0):
            self.save(status=400, documents=note())
        self.save(status=400, title="", pictures=upload(), documents=note())
        self.save(status=400, kind="project", documents=note())
        self.assertFalse(Task.objects.exists())
        self.assertFalse(list(self.folder.iterdir()))
        self.save(documents=note())
        task = Task.objects.get()
        current = task.pictures.get()
        self.save(task, revision=900, status=409, documents=note())
        with patch("mytodoist.pictures.MAX_PICTURES", 1):
            self.save(task, status=400, pictures=upload())
            self.assertEqual(list(self.folder.iterdir()), [self.folder / current.filename])
            with self.captureOnCommitCallbacks(execute=True):
                self.save(task, remove_document=current.pk, pictures=upload())
        self.assertIsNone(task.pictures.get().document_name)

    def test_document_formats_and_download_fidelity(self):
        files = {"statement.pdf": b"%PDF-1.4\n%%EOF", "sample.csv": "field\nvalue".encode("utf-16"),
                 "note.txt": "Note café".encode()}
        for ext, part in (("docx", "word/document.xml"), ("xlsx", "xl/workbook.xml"), ("pptx", "ppt/presentation.xml")):
            buffer = BytesIO()
            with ZipFile(buffer, "w") as archive:
                archive.writestr("[Content_Types].xml", "<Types/>")
                archive.writestr(part, "<sample/>")
            files["example." + ext] = buffer.getvalue()
        for ext, stream in (("doc", "WordDocument"), ("xls", "Workbook"), ("ppt", "PowerPoint Document")):
            files["legacy." + ext] = bytes.fromhex("D0CF11E0A1B11AE1") + (stream + "\0").encode("utf-16-le")
        self.save(documents=[SimpleUploadedFile(name, value) for name, value in files.items()])
        self.assertEqual(TaskImage.objects.count(), len(files))
        for item in TaskImage.objects.all():
            self.assertEqual((self.folder / item.filename).read_bytes(), files[item.document_name])
        with self.captureOnCommitCallbacks(execute=True):
            Task.objects.get().delete()
        self.assertFalse(list(self.folder.iterdir()))

    def test_unsupported_disguised_or_malformed_uploads_leave_no_partial_files(self):
        for name, body in (("x.html", b"<html>"), ("x.pdf", b"plain text"), ("x.docx", b"PK\x03\x04"),
                           ("x.ppt", b"binary"), ("x.txt", b"abc\0"), ("invalid:notes.csv", b"demo"),
                           ("empty.csv", b""), ("renamed.jpg", b"fake")):
            with self.subTest(name=name):
                self.save(status=400, pictures=upload(), documents=SimpleUploadedFile(name, body))
                self.assertFalse(list(self.folder.iterdir()))
                self.assertFalse(Task.objects.exists())

    def test_display_name_excludes_direction_controls_discarded_by_multipart_parser(self):
        self.save(documents=SimpleUploadedFile("a\u202etxt.csv", b"demo"))
        self.assertEqual(TaskImage.objects.get().document_name, "atxt.csv")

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
