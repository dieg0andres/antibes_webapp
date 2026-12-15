import os
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import SimpleTestCase
from django.urls import reverse
from PIL import Image

from main.views_helpers.bridge_photos import HOUSTON, _jpeg, _photos


class BridgePhotoTests(SimpleTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(BASE_DIR=root, BRIDGE_PHOTO_DIR=""))
        self.addCleanup(_jpeg.cache_clear)
        self.addCleanup(_photos.cache_clear)
        self.clock = self.enterContext(patch("django.utils.timezone.now"))
        self.clock.return_value = datetime(2026, 3, 7, 23, 59, tzinfo=HOUSTON)
        self.album = root / "bridge_photos"
        self.album.mkdir()
        self.client.defaults["HTTP_HOST"] = "127.0.0.1:8000"
        self.url = reverse("bridge_photos")

    def photos(self):
        response = self.client.get(self.url)
        self.assertIn("no-store", response.headers["Cache-Control"])
        return response.json()["photos"]

    def save_photo(self, name, tags, width=7):
        exif = Image.Exif()
        exif.update(tags)
        path = self.album / name
        Image.new("RGB", (width, 5)).save(path, exif=exif)
        return path

    def test_memories_use_original_dates_and_reuse_opaque_slideshow_urls(self):
        # DateTimeOriginal can be in the EXIF subdirectory or at the top level.
        self.save_photo("a.jpg", {36867: "2019:03:07 12:34:56"}, width=8)
        self.save_photo("B.jpg", {34665: {36867: "2012:03:07 23:59:59"}, 315: "Private"}, width=9)
        self.save_photo("c.jpg", {36867: "2012:03:07 01:00:00"}, width=10)
        response = self.client.get(self.url)
        data = response.json()
        a, b, c = data["photos"]
        self.assertEqual(data["memories"], [
            {"url": b, "years": 14}, {"url": c, "years": 14}, {"url": a, "years": 7},
        ])
        self.assertNotIn(b".jpg", response.content)
        self.assertNotIn(b"2012:03:07", response.content)
        self.assertNotIn(b"Private", response.content)
        for url, width in zip(data["photos"], (8, 9, 10)):
            with Image.open(BytesIO(self.client.get(url).content)) as preview:
                self.assertEqual(preview.width, width)
                self.assertFalse(preview.getexif())

    def test_memories_ignore_other_dates_and_metadata_without_losing_slides(self):
        missing = self.save_photo("missing.jpg", {})
        stamp = datetime(2019, 3, 7, 12, tzinfo=HOUSTON).timestamp()
        os.utime(missing, (stamp, stamp))
        # DateTime and DateTimeDigitized do not establish when a photo was taken.
        self.save_photo("edited.jpg", {
            306: "2019:03:07 12:00:00", 34665: {36868: "2019:03:07 12:00:00"},
        })
        self.save_photo("malformed.jpg", {36867: "2019:03:07 27:00:00"})
        self.save_photo("today.jpg", {36867: "2026:03:07 04:00:00"})
        self.save_photo("future.jpg", {36867: "2027:03:07 04:00:00"})
        self.save_photo("other-month.jpg", {36867: "2019:04:07 04:00:00"})
        hidden = self.save_photo(".hidden.jpg", {36867: "2019:03:07 04:00:00"})
        (self.album / "link.jpg").symlink_to(hidden)
        data = self.client.get(self.url).json()
        self.assertEqual(len(data["photos"]), 6)
        self.assertEqual(data["memories"], [])

    def test_memories_change_at_houston_midnight_without_reordering_the_album(self):
        self.save_photo("a.jpg", {36867: "2019:03:07 08:00:00"})
        self.save_photo("b.jpg", {36867: "2015:03:08 08:00:00"})
        before = self.client.get(self.url).json()
        a, b = before["photos"]
        self.assertEqual(before["memories"], [{"url": a, "years": 7}])
        self.clock.return_value += timedelta(minutes=1)
        after = self.client.get(self.url).json()
        self.assertEqual(after["photos"], before["photos"])
        self.assertEqual(after["memories"], [{"url": b, "years": 11}])
        self.assertEqual(after["refresh_at"], before["refresh_at"] + 23 * 3600)

    def test_discovery_at_houston_midnight_and_daylight_saving(self):
        self.assertEqual(self.photos(), [])
        Image.new("RGB", (7, 5)).save(self.album / "new.jpg")
        self.assertEqual(self.photos(), [])
        self.assertEqual(_photos.cache_info().misses, 1)
        self.clock.return_value += timedelta(minutes=1)
        response = self.client.get(self.url).json()
        self.assertEqual(len(response["photos"]), 1)
        self.assertEqual(response["refresh_at"], self.clock.return_value.timestamp() + 23 * 3600)
        self.assertEqual(_photos.cache_info().misses, 2)

    def test_external_album_retries_after_mount_and_reads_gif_without_altering_it(self):
        Image.new("RGB", (18, 4)).save(self.album / "other.jpg")
        external = Path(self.enterContext(TemporaryDirectory())) / "album"
        self.enterContext(self.settings(BRIDGE_PHOTO_DIR=str(external)))
        self.assertEqual(self.client.get(self.url).status_code, 503)
        external.mkdir()
        path = external / "sample.gif"
        Image.new("RGB", (9, 6), "red").save(
            path, save_all=True, append_images=[Image.new("RGB", (9, 6), "blue")],
        )
        original = path.read_bytes()
        url, = self.photos()
        response = self.client.get(url)
        self.assertEqual(response["Content-Type"], "image/jpeg")
        with Image.open(BytesIO(response.content)) as preview:
            self.assertEqual(preview.size, (9, 6))
            self.assertGreater(preview.getpixel((0, 0))[0], 240)
        self.assertEqual(path.read_bytes(), original)

    def test_only_regular_images_in_album_are_listed_without_exposing_names(self):
        Image.new("RGB", (7, 5)).save(self.album / "Beach.PNG")
        Image.new("RGB", (8, 6)).save(self.album / "a family photo.JPG")
        Image.new("RGB", (3, 2)).save(self.album.parent / "private.jpg")
        (self.album / "link.jpg").symlink_to(self.album.parent / "private.jpg")
        (self.album / "folder.png").mkdir()
        for name in (".hidden.jpg", "notes.txt", "incomplete.png"):
            (self.album / name).touch()
        first, second = self.photos()
        self.assertNotIn("family", first)
        self.assertNotIn("Beach", second)
        with Image.open(BytesIO(self.client.get(first).content)) as photo:
            self.assertEqual(photo.size, (8, 6))
        self.assertEqual(self.client.post(self.url).status_code, 405)
        self.assertEqual(self.client.get(self.url + "private.jpg/").status_code, 404)

    def test_preview_rotates_resizes_and_strips_metadata_without_editing_original(self):
        path = self.album / "portrait.jpg"
        exif = Image.Exif()
        exif[274] = 6
        exif[315] = "Private name"
        Image.new("RGB", (2400, 1200)).save(path, exif=exif, comment=b"Private comment")
        source = path.read_bytes()
        url, = self.photos()
        response = self.client.get(url)
        self.assertEqual(response["Content-Type"], "image/jpeg")
        self.assertIn("no-store", response["Cache-Control"])
        self.assertNotIn(b"Private", response.content)
        with Image.open(BytesIO(response.content)) as preview:
            self.assertEqual(preview.size, (480, 960))
            self.assertFalse(preview.getexif())
        self.assertEqual(path.read_bytes(), source)
        self.assertEqual(self.client.get(url).content, response.content)
        self.assertEqual(_jpeg.cache_info().hits, 1)
        self.assertEqual(list(self.album.iterdir()), [path])

    def test_replacement_removal_and_corrupt_files(self):
        path = self.album / "vacation.png"
        Image.new("RGB", (4, 5)).save(path)
        old, = self.photos()
        self.assertEqual(self.client.get(old).status_code, 200)
        path.write_bytes(b"invalid image")
        self.assertEqual(self.client.get(old).status_code, 404)
        self.clock.return_value += timedelta(days=1)
        new, = self.photos()
        self.assertNotEqual(new, old)
        for url in (old, new):
            self.assertEqual(self.client.get(url).status_code, 404)
        self.album.rename(self.album.parent / "originals")
        self.clock.return_value += timedelta(days=1)
        self.assertEqual(self.photos(), [])
        self.album.symlink_to(self.album.parent / "originals", target_is_directory=True)
        self.clock.return_value += timedelta(days=1)
        self.assertEqual(self.photos(), [])
