import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from main.views_helpers.giotube_helpers import build_giotube_playlist
from main.views_helpers.video_duration import video_duration


def box(kind, data):
    return struct.pack(">I4s", 8 + len(data), kind) + data


def movie(ticks, scale=1000):
    return box(b"moov", box(b"mvhd", struct.pack(">12xII", scale, ticks)))


@override_settings(SECURE_SSL_REDIRECT=False)
class GioTubeTests(SimpleTestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(self.settings(MEDIA_ROOT=root))
        self.videos = root / "videos"
        self.videos.mkdir()

    def test_compact_player_and_duration_badges(self):
        (self.videos / "first_clip.mp4").write_bytes(movie(222000))
        (self.videos / "second.mov").write_bytes(movie(3605000))
        (self.videos / "unfinished.m4v").write_bytes(b"truncated")
        with patch("main.views_helpers.video_duration.subprocess.run") as probe:
            response = self.client.get(reverse("giotube"))
        probe.assert_not_called()
        self.assertContains(response, "Play random")
        self.assertContains(response, "Browse")
        self.assertContains(response, 'aria-label="Antibes home"', count=1)
        self.assertContains(response, 'href="#top"')
        self.assertContains(response, '<span class="duration">3:42</span>')
        self.assertContains(response, '<span class="duration">1:00:05</span>')
        self.assertContains(response, 'class="duration"', count=2)
        self.assertContains(response, 'id="player-error"')
        self.assertTrue(all(video["thumbnail_url"].endswith("/main/antibes.svg")
                            for video in response.context["videos"]))
        self.assertContains(response, "Unfinished")
        for removed in ("Welcome back", "Start watching", "Drop a clip", " MB", ">MP4<"):
            self.assertNotContains(response, removed)

    def test_empty_library_has_no_player_buttons_or_directory_instructions(self):
        response = self.client.get(reverse("giotube"))
        self.assertContains(response, "No videos yet.")
        self.assertContains(response, 'aria-label="Antibes home"', count=1)
        self.assertContains(response, 'href="/"', count=1)
        for removed in ("<video", "<button", "media/videos"):
            self.assertNotContains(response, removed)

    def test_extended_size_media_before_version_one_movie_header(self):
        media = struct.pack(">I4sQ", 1, b"mdat", 24) + bytes(8)
        header = struct.pack(">B19xIQ", 1, 1_000_000, 5_400_000_000)
        (self.videos / "long.MP4").write_bytes(media + box(b"moov", box(b"mvhd", header)))
        self.assertEqual(build_giotube_playlist()[0]["duration"], "1:30:00")

    def test_bad_headers_omit_the_badge_without_hiding_the_clip(self):
        path = self.videos / "bad.mp4"
        for data in (movie(1, 0), movie(0xffffffff), movie(0), movie(12)[:-1],
                     box(b"moov", box(b"mvhd", b"")), struct.pack(">I4s", 2, b"moov")):
            with self.subTest(data=data):
                path.write_bytes(data)
                self.assertEqual(build_giotube_playlist()[0]["duration"], "")

    def test_replacing_a_clip_refreshes_the_cached_duration(self):
        path = self.videos / "clip.mp4"
        path.write_bytes(movie(8000))
        self.assertEqual(build_giotube_playlist()[0]["duration"], "0:08")
        replacement = self.videos / "replacement.tmp"
        replacement.write_bytes(movie(65000))
        replacement.replace(path)
        self.assertEqual(build_giotube_playlist()[0]["duration"], "1:05")

    @patch("main.views_helpers.video_duration.subprocess.run")
    def test_probes_are_bounded_cached_and_retried_after_timeout(self, probe):
        path = self.videos / "one.webm"
        path.touch()
        self.assertEqual(video_duration(path, path.stat(), 0), "")
        probe.assert_not_called()
        probe.side_effect = [subprocess.TimeoutExpired("ffprobe", 1),
                             subprocess.CompletedProcess([], 0, stdout=b"65.2\n")]
        self.assertEqual(build_giotube_playlist()[0]["duration"], "")
        self.assertEqual(build_giotube_playlist()[0]["duration"], "1:05")
        self.assertLessEqual(probe.call_args.kwargs["timeout"], 1)
        self.assertEqual(video_duration(path, path.stat(), 0), "1:05")
        self.assertEqual(probe.call_count, 2)
