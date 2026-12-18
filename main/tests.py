import json
from pathlib import Path
from tempfile import TemporaryDirectory

from django.conf import settings
from django.contrib.auth.hashers import make_password
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse


class PersonalFinanceTests(SimpleTestCase):
    @override_settings(
        PRIVATE_PASSWORD_HASH=make_password("finance test"),
        CACHES={"default": {"BACKEND": "django.core.cache.backends.dummy.DummyCache"}},
    )
    def test_dashboard_reads_expenses_and_budget_from_local_snapshots(self):
        self.client.defaults["HTTP_HOST"] = settings.APP_DIRECTORY_HOST
        unlocked = self.client.post("/", {"password": "finance test"}, secure=True)
        self.assertRedirects(unlocked, "/", fetch_redirect_response=False)
        url = reverse("personal_finance_dashboard")
        self.assertContains(self.client.get(reverse("personal_finance_dashboard_ui"), secure=True), url)
        with TemporaryDirectory() as directory, self.settings(PERSONAL_FINANCE_DATA_DIR=Path(directory)):
            (Path(directory) / "ExpenseDB_2026_01_03_1200.csv").write_text(
                "Date,Category,Subcategory,Merchant,Description,Amount,Source,Comments\n"
                "2026-01-02,Food,Groceries,Market,Apples,-12.50,Apple Card,\n"
            )
            (Path(directory) / "Budget.csv").write_text(
                "Category,Subcategory,Monthly_Budget,Annual_Budget\n"
                "Food,Groceries,100,1200\nFood Total,,100,1200\n"
            )
            data = self.client.get(url, secure=True).json()
            self.assertFalse(data["is_stale"])
            budget = data["metrics"]["current_month_budget"]
            self.assertEqual(budget["total_spend_mtd"], 12.50)
            self.assertEqual(budget["total_budget"], 100)


class TagLeaderboardTests(TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.override_settings = override_settings(BASE_DIR=Path(self.temp_dir.name))
        self.override_settings.enable()
        self.url = reverse("tag2_0_leaderboard")
        self.ui_url = reverse("tag2_0_leaderboard_ui")

    def tearDown(self):
        self.override_settings.disable()
        self.temp_dir.cleanup()

    @property
    def leaderboard_path(self):
        return Path(self.temp_dir.name) / "data_store" / "tag2_0_leaderboard.json"

    def post_json(self, payload):
        return self.client.post(
            self.url,
            secure=True,
            data=json.dumps(payload),
            content_type="application/json",
        )

    def test_get_returns_empty_leaderboard_without_creating_file(self):
        response = self.client.get(self.url, secure=True)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"top_10_scores": []})
        self.assertFalse(self.leaderboard_path.exists())

    def test_ui_route_renders_leaderboard_template(self):
        response = self.client.get(self.ui_url, secure=True)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "High Scores")

    def test_ui_includes_json_leaderboard_url(self):
        response = self.client.get(self.ui_url, secure=True)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, f'data-leaderboard-url="{self.url}"')

    def test_post_requires_json_content_type(self):
        response = self.client.post(self.url, data={"name": "Diego", "score": 10}, secure=True)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["status"], "error")
        self.assertFalse(self.leaderboard_path.exists())

    def test_post_validates_required_json_fields(self):
        response = self.post_json({"name": "Diego"})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["status"], "error")
        self.assertFalse(self.leaderboard_path.exists())

    def test_post_saves_valid_score(self):
        response = self.post_json(
            {"name": "Diego", "score": 42, "message": "Nice run"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["saved"])

        with self.leaderboard_path.open(encoding="utf-8") as leaderboard_file:
            saved_leaderboard = json.load(leaderboard_file)

        self.assertEqual(len(saved_leaderboard["top_10_scores"]), 1)
        saved_score = saved_leaderboard["top_10_scores"][0]
        self.assertEqual(saved_score["name"], "Diego")
        self.assertEqual(saved_score["score"], 42)
        self.assertEqual(saved_score["message"], "Nice run")
        self.assertIn("date", saved_score)

    def test_leaderboard_keeps_top_10_scores_only(self):
        for score in range(1, 11):
            response = self.post_json({"name": f"Player {score}", "score": score})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["saved"])

        low_score_response = self.post_json({"name": "Low", "score": 0})
        self.assertEqual(low_score_response.status_code, 200)
        self.assertFalse(low_score_response.json()["saved"])

        high_score_response = self.post_json({"name": "High", "score": 11})
        self.assertEqual(high_score_response.status_code, 200)
        self.assertTrue(high_score_response.json()["saved"])

        saved_scores = high_score_response.json()["leaderboard"]["top_10_scores"]
        score_values = [score["score"] for score in saved_scores]

        self.assertEqual(len(saved_scores), 10)
        self.assertEqual(score_values, list(range(11, 1, -1)))
