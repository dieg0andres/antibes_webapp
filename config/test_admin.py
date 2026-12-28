"""Exercise the deployed admin URL configuration against an isolated database."""

from datetime import timedelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.contrib.auth.models import Permission, User
from django.contrib.sessions.models import Session
from django.db import OperationalError, connection
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from PIL import Image

from fleet.models import Machine, Sample
from main.admin_database import table_sizes
from mytodoist.models import Task


def url(name, *args):
    return reverse("admin:" + name, args=args)


@override_settings(SECURE_SSL_REDIRECT=False)
class AdminTestCase(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.owner = User.objects.create_superuser(username="owner")

    def setUp(self):
        self.client.force_login(self.owner)


class NavigationTests(AdminTestCase):
    def test_mobile_form_styles_do_not_change_task_administration(self):
        self.assertContains(self.client.get(url("auth_user_changelist")), "main/css/admin_mobile.css")
        self.assertNotContains(self.client.get(url("mytodoist_task_changelist")), "main/css/admin_mobile.css")

    def test_index_and_sidebar_keep_auth_and_link_all_sections(self):
        index = self.client.get(url("index"))
        for title in ("Users", "Groups", "My Todoist", "Fleet", "Media", "Database overview"):
            self.assertContains(index, title)
        for link in (
            url("auth_user_changelist"), url("auth_group_changelist"),
            url("mytodoist_task_changelist"), url("mytodoist_label_changelist"),
            url("mytodoist_project_changelist"), url("mytodoist_savedfilter_changelist"),
            url("fleet_machine_changelist"), url("fleet_sample_changelist"),
            url("media_collection", "photos"), url("media_collection", "videos"),
            url("media_collection", "thumbnails"), url("database"),
        ):
            for menu in ("available_apps", "app_list"):
                self.assertIn(link, [model["admin_url"] for app in index.context[menu] for model in app["models"]])
            self.assertContains(index, f'href="{link}"')
        self.assertNotContains(index, url("fleet_machine_add"))
        self.assertNotContains(index, url("fleet_sample_add"))
        self.assertContains(index, url("mytodoist_task_add"))

    def test_private_views_require_admin_session_and_superuser_and_reject_writes(self):
        links = (
            url("database"), url("database_table", "auth_user"), url("media"),
            url("media_collection", "videos"), url("media_preview", "photos", "fake"),
        )
        for link in links:
            self.assertEqual(self.client.post(link).status_code, 405)
            self.assertEqual(self.client.delete(link).status_code, 405)
        staff = User.objects.create_user(username="staff", is_staff=True)
        staff.user_permissions.add(Permission.objects.get(codename="view_machine"))
        self.client.force_login(staff)
        index = self.client.get(url("index"))
        self.assertContains(index, "Machines")
        for name in ("My Todoist", "Samples", "Database overview", "Bridge photos"):
            self.assertNotContains(index, name)
        for link in (*links, url("mytodoist_task_changelist"), url("fleet_sample_changelist")):
            self.assertEqual(self.client.get(link).status_code, 403)
        self.client.logout()
        for link in links:
            self.assertRedirects(self.client.get(link), f'{url("login")}?next={link}',
                                 fetch_redirect_response=False)


class FleetAdminTests(AdminTestCase):
    def test_even_superusers_can_only_inspect_machines_and_samples(self):
        machine = Machine.objects.create(key="pi-demo", online=True, address="192.0.2.1")
        sample = Sample.objects.create(machine=machine, minute=timezone.now(), cpu=22.5, memory_used=2048)
        for name, obj in (("fleet_machine", machine), ("fleet_sample", sample)):
            listing = url(name + "_changelist")
            detail = url(name + "_change", obj.pk)
            add = url(name + "_add")
            delete = url(name + "_delete", obj.pk)
            for link in (listing, detail):
                page = self.client.get(link)
                self.assertContains(page, "Read only")
                self.assertContains(page, "pi-demo")
                self.assertNotContains(page, 'name="_save"')
                self.assertNotContains(page, 'name="_selected_action"')
                self.assertNotContains(page, f'href="{add}"')
                self.assertNotContains(page, f'href="{delete}"')
            for link in (add, delete):
                self.assertEqual(self.client.get(link).status_code, 403)
            for link in (detail, add, delete, listing):
                result = self.client.post(link, {"action": "delete_selected", "_selected_action": obj.pk,
                                                "post": "yes", "key": "changed", "cpu": "1"})
                self.assertIn(result.status_code, (403, 405))
        machine.refresh_from_db()
        sample.refresh_from_db()
        self.assertEqual(sample.cpu, 22.5)
        self.assertEqual(machine.key, "pi-demo")
        self.assertEqual(Machine.objects.count(), 1)
        history = self.client.get(url("fleet_sample_changelist"), {"machine__key__exact": "pi-demo"})
        self.assertContains(history, "22.5%")
        self.assertContains(history, "2.0\u00a0KB")


class DatabaseAdminTests(AdminTestCase):
    def test_catalog_includes_join_tables_counts_storage_and_paged_records(self):
        Task.objects.bulk_create([Task(title=f"Demo {number}") for number in range(26)])
        page = self.client.get(url("database"))
        self.assertIn("no-store", page["Cache-Control"])
        inventory = {item["name"]: item for item in page.context["tables"]}
        self.assertCountEqual(inventory, connection.introspection.table_names())
        self.assertIn("mytodoist_task_labels", inventory)
        self.assertIn("auth_user_groups", inventory)
        self.assertGreater(page.context["database_size"], 0)
        self.assertEqual(inventory["mytodoist_task"]["records"], "26")
        if page.context["sizes_available"]:
            self.assertGreater(inventory["mytodoist_task"]["size"], 0)
        for name in inventory:
            with self.subTest(table=name):
                path = url("database_table", name)
                self.assertContains(page, f'href="{path}"')
                detail = self.client.get(path)
                self.assertContains(detail, "Table structure")
                self.assertContains(detail, "Read only")
                self.assertIn("no-store", detail["Cache-Control"])
                self.assertIsNotNone(detail.context["page"])
        tasks = url("database_table", "mytodoist_task")
        self.assertNotContains(self.client.get(tasks), "Demo 0<")
        self.assertContains(self.client.get(tasks, {"page": 2}), "Demo 0")
        self.assertEqual(self.client.get(url("database_table", "sqlite_master")).status_code, 404)
        self.assertEqual(self.client.get(url("database_table", 'auth_user" WHERE 1=1')).status_code, 404)

    def test_private_values_are_never_shown_and_unknown_tables_have_no_preview(self):
        user = User.objects.create(username="member", password="secret-password-hash")
        session = Session.objects.create(session_key="secret-session-id", session_data="secret-session-data",
                                         expire_date=timezone.now() + timedelta(days=1))
        users = self.client.get(url("database_table", "auth_user"))
        self.assertContains(users, user.username)
        self.assertContains(users, 'data-field="username">member</td>')
        self.assertNotContains(users, 'data-field="password"')
        self.assertNotContains(users, user.password)
        sessions = self.client.get(url("database_table", "django_session"))
        self.assertNotContains(sessions, session.session_key)
        self.assertNotContains(sessions, session.session_data)
        with connection.cursor() as cursor:
            cursor.execute("CREATE TABLE private_extension (token TEXT)")
            cursor.execute("INSERT INTO private_extension VALUES ('do-not-display')")
        self.assertContains(self.client.get(url("database")), "private_extension")
        detail = self.client.get(url("database_table", "private_extension"))
        self.assertContains(detail, "token")
        self.assertNotContains(detail, "do-not-display")

    def test_sqlite_without_dbstat_still_reports_totals_and_counts(self):
        with patch("main.admin_database.table_sizes", return_value={}):
            page = self.client.get(url("database"))
            self.assertContains(page, "Unavailable")
            self.assertContains(page, "mytodoist_task")
        with connection.cursor() as cursor, patch.object(cursor, "execute",
                                                         side_effect=OperationalError("no such table: dbstat")):
            self.assertEqual(table_sizes(cursor), {})


class MediaAdminTests(AdminTestCase):
    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.album = self.root / "private"
        self.album.mkdir()
        media = self.root / "media"
        self.videos = media / "videos"
        self.thumbs = media / "thumbnails"
        self.videos.mkdir(parents=True)
        self.thumbs.mkdir()
        self.enterContext(self.settings(BRIDGE_PHOTO_DIR=str(self.album), MEDIA_ROOT=media))

    def test_only_regular_whitelisted_files_and_resized_metadata_free_previews(self):
        photo = self.album / "example & photo.JPG"
        exif = Image.Exif()
        exif[315] = "Private artist"
        Image.new("RGB", (900, 600)).save(photo, exif=exif)
        original = photo.read_bytes()
        for name in (".hidden.jpg", "config.txt", "script.svg"):
            (self.album / name).write_bytes(original)
        (self.album / "linked.jpg").symlink_to(photo)
        (self.album / "folder.jpg").mkdir()
        listing = self.client.get(url("media"))
        self.assertContains(listing, "example &amp; photo.JPG")
        self.assertEqual(listing.context["page"].paginator.count, 1)
        item, = listing.context["page"]
        link = item["url"]
        self.assertTrue(link.startswith("/admin/media/photos/"))
        self.assertNotIn("example", link)
        for data, dimensions in (({}, (900, 600)), ({"small": 1}, (480, 320))):
            result = self.client.get(link, data)
            self.assertEqual(result["Content-Type"], "image/jpeg")
            self.assertIn("no-store", result["Cache-Control"])
            with Image.open(BytesIO(result.content)) as preview:
                self.assertEqual(preview.size, dimensions)
                self.assertFalse(preview.getexif())
        self.assertEqual(photo.read_bytes(), original)
        photo.write_bytes(b"replaced")
        self.assertEqual(self.client.get(link).status_code, 404)
        invalid, = self.client.get(url("media")).context["page"]
        self.assertEqual(self.client.get(invalid["url"]).status_code, 404)
        self.assertEqual(self.client.get(url("media_collection", "secrets")).status_code, 404)
        self.assertEqual(self.client.get(url("media_preview", "videos", "bad")).status_code, 404)

    def test_video_links_matching_thumbnails_search_pagination_and_missing_folder(self):
        (self.videos / "clip #1.mp4").write_bytes(b"fixture")
        Image.new("RGB", (80, 40)).save(self.thumbs / "clip #1.png")
        (self.videos / "other.mov").write_bytes(b"fixture")
        listing = self.client.get(url("media_collection", "videos"), {"q": "CLIP"})
        self.assertContains(listing, "/media/videos/clip%20%231.mp4")
        self.assertNotContains(listing, "other.mov")
        clip, = listing.context["page"]
        self.assertEqual(self.client.get(clip["preview"]).status_code, 200)
        self.assertContains(self.client.get(url("media_collection", "thumbnails")), "clip #1.png")
        for number in range(25):
            (self.album / f"camera-{number:02d}.jpg").write_bytes(b"test")
        first = self.client.get(url("media"), {"q": "camera"})
        self.assertContains(first, "q=camera&amp;page=2")
        self.assertNotContains(first, "camera-24.jpg")
        self.assertContains(self.client.get(url("media"), {"page": 2}), "camera-24.jpg")
        with self.settings(BRIDGE_PHOTO_DIR=str(self.root / "missing")):
            self.assertContains(self.client.get(url("media")), "unavailable")
