import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from django.test import Client, TestCase, override_settings
from django.urls import reverse

from .models import Task, TaskReminder
from .views import snapshot


@override_settings(
    ALLOWED_HOSTS=["localhost", "app.antibesln.com"], DEBUG=True, LOCAL_APP_DIRECTORY=True,
    PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False, CSRF_COOKIE_SECURE=False,
)
class ReminderTests(TestCase):
    def setUp(self):
        self.url = reverse("mytodoist")
        self.client = Client(HTTP_HOST="localhost")
        self.now = self.enterContext(patch("django.utils.timezone.now"))
        self.now.return_value = datetime(2027, 1, 1, 14, 0, tzinfo=UTC)  # 08:00 in Chicago

    def post(self, expected=200, **values):
        response = self.client.post(self.url, values)
        self.assertEqual(response.status_code, expected, response.content[:120])
        self.assertIn("no-store", response["Cache-Control"])
        return response.json()

    def save(self, reminders=None, **values):
        if reminders is not None:
            values["reminders"] = json.dumps(reminders)
        return self.post(kind="task", action="save", title="Call", priority=2, **values)

    def due(self):
        response = self.client.get(self.url, {"reminders": "due"}, HTTP_ACCEPT="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response["Cache-Control"])
        return response.json()["reminders"]

    def dismiss(self, alert, expected=200):
        result = self.post(expected, kind="reminder", action="dismiss", id=alert["id"], trigger=alert["trigger"])
        if expected == 200:
            self.assertEqual(result, {"ok": True})

    def test_badge_tracks_today_and_overdue_independently_of_reminders(self):
        def count():
            response = self.client.get(self.url, {"badge": "remaining"}, HTTP_ACCEPT="application/json")
            self.assertEqual(response.status_code, 200)
            self.assertIn("no-store", response["Cache-Control"])
            self.assertEqual(set(response.json()), {"badge"})
            return response.json()["badge"]

        task = Task.objects.create(title="Today", due="2027-01-01")
        overdue = Task.objects.create(title="Earlier", due="2026-12-30")
        Task.objects.create(title="Done", due="2026-12-31", completed=True)
        Task.objects.create(title="Unscheduled")
        Task.objects.create(title="Later", due="2027-01-02")
        self.assertEqual(count(), 2)
        response = self.client.get(self.url, {"reminders": "due"}, HTTP_ACCEPT="application/json")
        self.assertEqual(response.json(), {"badge": 2, "reminders": []})
        self.post(kind="task", action="complete", id=task.pk, revision=task.revision)
        self.assertEqual(count(), 1)
        self.post(kind="task", action="delete", id=overdue.pk, revision=overdue.revision)
        self.assertEqual(count(), 0)
        self.now.return_value = datetime(2027, 1, 2, 5, 59, tzinfo=UTC)
        self.assertEqual(count(), 0)
        self.now.return_value += timedelta(minutes=1)
        self.assertEqual(count(), 1)

    @override_settings(PRIVATE_PASSWORD_HASH="locked")
    def test_locked_badge_does_not_reveal_task_counts(self):
        Task.objects.create(title="Private", due="2026-12-31")
        response = self.client.get(self.url, {"badge": "remaining"}, HTTP_ACCEPT="application/json")
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("badge", response.json())

    def test_saved_list_retains_ids_deduplicates_and_clears(self):
        initial = self.save([{"after": 30}, {"after": 30}, {"at": "2027-01-02T12:30"}])
        task = initial["data"]["tasks"][0]
        first, second = task["reminders"]
        self.assertEqual(first["at"], "2027-01-01T08:30")
        self.assertEqual(second["at"], "2027-01-02T12:30")
        self.assertIsNone(task["due"])
        pk = task["id"]
        self.now.return_value += timedelta(minutes=10)
        self.save(id=pk, revision=1)
        self.assertEqual(snapshot()["tasks"][0]["reminders"], [first, second])
        self.save([{"id": first["id"]}], id=pk, revision=2)
        self.assertEqual(snapshot()["tasks"][0]["reminders"], [first])
        self.save([], id=pk, revision=2, expected=409)
        self.assertTrue(TaskReminder.objects.exists())
        self.save([], id=pk, revision=3)
        self.assertFalse(TaskReminder.objects.exists())

    def test_alerts_are_read_only_and_dismissal_preserves_task_revision(self):
        task = self.save([{"after": 1}])["data"]["tasks"][0]
        self.assertEqual(self.due(), [])
        self.now.return_value += timedelta(minutes=1)
        alert, = self.due()
        self.assertEqual(alert, {"task_id": task["id"], "title": "Call", "id": task["reminders"][0]["id"],
                                 "trigger": "2027-01-01T14:01:00+00:00"})
        self.assertEqual(self.due(), [alert])
        self.dismiss({**alert, "trigger": "2027-01-02T14:01:00+00:00"}, 409)
        self.assertEqual(self.due(), [alert])
        self.dismiss(alert)
        self.dismiss(alert)
        self.assertEqual(self.due(), [])
        self.assertEqual(snapshot()["tasks"][0]["reminders"], [])
        self.assertEqual(Task.objects.get().revision, 1)
        self.save([{"id": alert["id"]}], id=task["id"], revision=1)
        self.assertEqual(self.due(), [])

    def test_before_follows_rescheduling_and_the_next_task_occurrence(self):
        pk = self.save([{"before": 30}], due="2027-01-01", time="08:30", recurrence="every day")["id"]
        alert, = self.due()
        self.post(kind="task", action="schedule", id=pk, revision=1, due="2027-01-01", time="09:00")
        self.assertEqual(self.due(), [])
        self.now.return_value += timedelta(minutes=30)
        self.dismiss(alert, 409)
        self.dismiss(self.due()[0])
        self.post(kind="task", action="complete", id=pk, revision=2)
        self.assertEqual(self.due(), [])
        self.now.return_value += timedelta(days=1)
        self.assertEqual(self.due()[0]["trigger"], "2027-01-02T14:30:00+00:00")
        self.post(kind="task", action="schedule", id=pk, revision=3, due="2027-01-02", time="")
        self.assertEqual(self.due(), [])
        self.assertEqual(TaskReminder.objects.get().before, 30)

    def test_completing_and_deleting_cancel_alerts(self):
        pk = self.save([{"after": 0}])["id"]
        alert, = self.due()
        self.post(kind="task", action="complete", id=pk, revision=1)
        self.assertEqual(self.due(), [])
        self.dismiss(alert, 409)
        self.post(kind="task", action="delete", id=pk, revision=2)
        self.assertFalse(TaskReminder.objects.exists())

    def test_bad_reminder_rolls_back_the_whole_edit(self):
        pk = self.save([{"after": 0}])["id"]
        other = Task.objects.create(title="Other")
        self.save([{"id": TaskReminder.objects.get().pk}], id=other.pk, revision=1, expected=400)
        for value in [None, False, {"every": "every day"}, {"before": 1}, {"interval": 0}, {"after": -1},
                      {"after": True}, {"id": True}, {"after": 1.5}, {"at": "2027-03-14T02:30"},
                      {"every": "never", "time": "08:00"}, {"at": "2027-02-29T10:00"}, {"time": "12:00"}]:
            with self.subTest(value=value):
                self.save([{"after": 1}, value], expected=400, revision=1, id=pk)
        self.save([{"after": 0}] * 101, expected=400, revision=1, id=pk)
        self.post(kind="task", action="save", title="New", priority=1, reminders="{", expected=400)
        self.assertEqual(Task.objects.count(), 2)
        self.assertEqual(Task.objects.get(pk=pk).revision, 1)
        self.assertEqual(TaskReminder.objects.get().task_id, pk)

    def test_recurring_alerts_catch_up_once_per_rule(self):
        self.save([{"interval": 120}, {"every": "every Monday", "time": "09:00"},
                   {"every": "every month on the 31st", "time": "15:00"}])
        self.assertEqual(self.due(), [])
        self.now.return_value = datetime(2027, 3, 1, 16, 12, tzinfo=UTC)
        self.assertEqual([item["trigger"] for item in self.due()], [
            "2027-02-28T21:00:00+00:00", "2027-03-01T15:00:00+00:00", "2027-03-01T16:00:00+00:00",
        ])
        for alert in self.due():
            self.dismiss(alert)
        self.assertEqual(self.due(), [])
        self.now.return_value += timedelta(hours=2)
        self.assertEqual(len(self.due()), 1)
        self.assertEqual(len(snapshot()["tasks"][0]["reminders"]), 3)

    def test_weekly_and_yearly_reminders_keep_their_original_start_date(self):
        self.save([{"every": "every 2 weeks", "time": "09:00"}, {"every": "every year", "time": "16:30"}])
        self.now.return_value = datetime(2028, 1, 1, 18, tzinfo=UTC)
        self.assertEqual([item["trigger"] for item in self.due()], [
            "2027-01-01T22:30:00+00:00", "2027-12-31T15:00:00+00:00",
        ])
        for alert in self.due():
            self.dismiss(alert)
        self.now.return_value += timedelta(hours=5)
        self.assertEqual([item["trigger"] for item in self.due()], ["2028-01-01T22:30:00+00:00"])

    def test_daylight_saving_uses_wall_time_for_daily_and_elapsed_time_for_offsets(self):
        self.now.return_value = datetime(2027, 3, 13, 14, 0, tzinfo=UTC)
        self.save([{"every": "every day", "time": "09:00"}, {"before": 60}],
                  due="2027-03-14", time="03:30")
        self.assertEqual(self.due(), [])
        self.now.return_value += timedelta(days=1)
        self.assertEqual([item["trigger"] for item in self.due()], [
            "2027-03-14T07:30:00+00:00", "2027-03-14T14:00:00+00:00",
        ])

    @override_settings(PRIVATE_PASSWORD_HASH="configured")
    def test_locked_reads_and_dismissals_are_private(self):
        client = Client(HTTP_HOST="app.antibesln.com")
        response = client.get(self.url, {"reminders": "due"}, HTTP_ACCEPT="application/json", secure=True)
        self.assertEqual(response.status_code, 403)
        self.assertEqual(client.post(self.url, {"kind": "reminder", "action": "dismiss"}, secure=True).status_code, 403)
