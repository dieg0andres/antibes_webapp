from datetime import UTC, datetime, time, timedelta
from io import StringIO
from unittest.mock import Mock, patch

from django.core.management import call_command
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from webpush.dispatcher import dispatch
from webpush.models import Delivery, Subscription
from .management.commands import send_reminders
from .models import DailySummary, Task, TaskReminder


@override_settings(ALLOWED_HOSTS=["localhost", "app.antibesln.com"], DEBUG=True, LOCAL_APP_DIRECTORY=True,
                   PRIVATE_PASSWORD_HASH="", SECURE_SSL_REDIRECT=False, CSRF_COOKIE_SECURE=False)
class SummarySettingsTests(TestCase):
    def setUp(self):
        self.url = reverse("mytodoist_summaries")
        self.client = Client(HTTP_HOST="localhost")

    def get(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response["Cache-Control"])
        return response.json()

    def post(self, data, status=200):
        response = self.client.post(self.url, data, content_type="application/json")
        self.assertEqual(response.status_code, status)
        self.assertIn("no-store", response["Cache-Control"])
        return response.json()

    def test_shared_defaults_and_conflicting_edits(self):
        phone = self.get()
        self.assertEqual(phone, {
            "morning": {"time": "07:00", "enabled": True, "revision": 1},
            "midday": {"time": "12:00", "enabled": True, "revision": 1},
            "evening": {"time": "17:00", "enabled": True, "revision": 1},
        })
        other = Client(HTTP_HOST="localhost")
        old = other.get(self.url).json()
        phone["morning"]["time"] = "06:15"
        phone["midday"]["enabled"] = False
        saved = self.post(phone)
        self.assertEqual(saved, other.get(self.url).json())
        self.assertEqual(saved["morning"]["time"], "06:15")
        self.assertFalse(saved["midday"]["enabled"])
        self.assertEqual(saved["midday"]["time"], "12:00")
        self.post(old, 409)
        self.assertEqual(self.get(), saved)
        self.assertFalse(Subscription.objects.exists())

    def test_invalid_or_partial_updates_do_not_overwrite_other_slots(self):
        original = self.get()
        self.post({"morning": original["morning"]}, 400)
        for change in ({"time": "24:00"}, {"time": "10:20:00"}, {"time": "12:00"},
                       {"enabled": "false"}, {"revision": True}, {"time": None}, {"extra": True}):
            data = self.get()
            data["morning"]["time"] = "07:30"
            data["evening"].update(change)
            self.post(data, 400)
            self.assertEqual(self.get(), original)
        for row in original.values():
            row["enabled"] = False
        self.assertFalse(any(row["enabled"] for row in self.post(original).values()))

    def test_only_unlocked_devices_can_view_and_writes_require_csrf(self):
        data = self.get()
        with self.settings(PRIVATE_PASSWORD_HASH="locked"):
            self.assertEqual(self.client.get(self.url).status_code, 403)
            self.post(data, 403)
        client = Client(enforce_csrf_checks=True, HTTP_HOST="localhost")
        self.assertEqual(client.post(self.url, data, content_type="application/json").status_code, 403)
        self.assertEqual(self.get(), data)
        self.assertEqual(self.client.put(self.url).status_code, 405)


class SummaryDeliveryTests(TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch("django.utils.timezone.now"))
        self.clock.return_value = datetime(2027, 1, 2, 13, 0, 12, tzinfo=UTC)  # Saturday 7 AM Houston
        self.send = Mock(return_value=201)
        self.phone = self.enroll("phone")
        self.due = Task.objects.create(title="Private task", description="Private detail",
                                       due="2027-01-02", time=time(23, 59))

    def enroll(self, name, app="mytodoist", generation="live"):
        return Subscription.objects.create(
            app=app, generation=generation, endpoint="https://push.invalid/" + name, auth="a", p256dh="b",
            created_at=datetime(2026, 1, 1, tzinfo=UTC), expires_at=datetime(2028, 1, 1, tzinfo=UTC),
        )

    def tick(self):
        return dispatch("mytodoist", "live", send_reminders.notifications, self.send)

    def test_three_weekend_summaries_count_only_once_per_active_installation(self):
        mac = self.enroll("mac")
        self.enroll("other", app="fleet")
        self.enroll("revoked", generation="old")
        expired = self.enroll("expired")
        expired.expires_at = timezone.now()
        expired.save(update_fields=["expires_at"])
        Task.objects.bulk_create([Task(title=f"Private {n}", due="2026-12-31") for n in range(11)])
        Task.objects.create(title="Tomorrow", due="2027-01-03")
        Task.objects.create(title="Done", completed=True, due="2027-01-01")
        Task.objects.create(title="No date")
        for hour in (13, 18, 23):
            self.clock.return_value = self.clock.return_value.replace(hour=hour)
            self.assertEqual(self.tick(), {"accepted": 2})
            self.assertEqual(self.tick(), {})
        self.assertEqual(self.send.call_count, 6)
        for device in (self.phone, mac):
            self.assertEqual(Delivery.objects.filter(subscription=device).count(), 3)
        for call in self.send.call_args_list:
            payload = call.args[1]
            self.assertEqual(payload["title"], "My Todoist")
            self.assertEqual(payload["body"], "12 tasks due today or overdue")
            self.assertEqual(payload["type"], "daily-summary")
            self.assertEqual(set(payload), {"title", "body", "type", "tag", "ttl"})
            self.assertEqual(payload["ttl"], 288)
            self.assertNotIn("Private", str(payload))

    def test_empty_slot_stays_quiet_until_the_next_summary(self):
        Task.objects.update(completed=True)
        self.assertEqual(self.tick(), {})
        Task.objects.update(completed=False)
        self.clock.return_value += timedelta(seconds=20)
        self.assertEqual(self.tick(), {})
        self.assertFalse(Delivery.objects.exists())
        self.clock.return_value = self.clock.return_value.replace(hour=18)
        self.assertEqual(self.tick(), {"accepted": 1})
        self.assertEqual(self.send.call_args.args[1]["body"], "1 task due today or overdue")

    def test_custom_schedule_and_changes_after_sending(self):
        morning = DailySummary.objects.filter(pk="morning")
        morning.update(at=time(7, 15))
        DailySummary.objects.filter(pk="midday").update(enabled=False)
        self.assertEqual(self.tick(), {})
        self.clock.return_value += timedelta(minutes=15)
        self.assertEqual(self.tick(), {"accepted": 1})
        morning.update(at=time(8, 15))
        self.clock.return_value += timedelta(hours=1)
        self.assertEqual(self.tick(), {})
        self.clock.return_value = self.clock.return_value.replace(hour=18, minute=0)
        self.assertEqual(self.tick(), {})
        self.clock.return_value += timedelta(hours=20, minutes=15)
        self.assertEqual(self.tick(), {"accepted": 1})

    def test_houston_daylight_saving_and_dates_ignore_the_viewing_timezone(self):
        self.clock.return_value = datetime(2027, 7, 4, 12, 0, tzinfo=UTC)
        Task.objects.create(title="Tomorrow in Houston", due="2027-07-05")
        with timezone.override("Pacific/Auckland"):
            self.assertEqual(self.tick(), {"accepted": 1})
            self.assertEqual(self.send.call_args.args[1]["body"], "1 task due today or overdue")
        morning = DailySummary.objects.filter(pk="morning")
        morning.update(at=time(1, 30))
        self.clock.return_value = datetime(2027, 11, 7, 6, 30, tzinfo=UTC)
        self.assertEqual(self.tick(), {"accepted": 1})
        self.clock.return_value += timedelta(hours=1)
        self.assertEqual(self.tick(), {})
        morning.update(at=time(2, 30))
        self.clock.return_value = datetime(2027, 3, 14, 8, 30, tzinfo=UTC)
        self.assertEqual(self.tick(), {})

    def test_retries_recount_and_stop_after_completion(self):
        self.send.return_value = 503
        self.assertEqual(self.tick(), {"retry": 1})
        Task.objects.create(title="New", due="2027-01-01")
        self.clock.return_value += timedelta(seconds=20)
        self.assertEqual(self.tick(), {"retry": 1})
        self.assertEqual(self.send.call_args.args[1]["body"], "2 tasks due today or overdue")
        self.assertEqual(self.send.call_args.args[1]["ttl"], 268)
        Task.objects.update(completed=True)
        self.clock.return_value += timedelta(seconds=40)
        self.assertEqual(self.tick(), {})
        self.assertEqual(self.send.call_count, 2)

    def test_an_evening_summary_expires_at_houston_midnight(self):
        DailySummary.objects.filter(pk="evening").update(at=time(23, 59))
        self.clock.return_value = datetime(2027, 1, 3, 5, 59, 20, tzinfo=UTC)
        self.assertEqual(self.tick(), {"accepted": 1})
        self.assertEqual(self.send.call_args.args[1]["ttl"], 40)

    def test_no_late_replay_and_independent_task_reminders(self):
        self.clock.return_value += timedelta(minutes=2)
        self.assertEqual(self.tick(), {})
        self.clock.return_value = self.clock.return_value.replace(hour=18, minute=0)
        TaskReminder.objects.create(task=self.due, at=timezone.now())
        self.assertEqual(self.tick(), {"accepted": 2})
        self.assertEqual({c.args[1]["title"] for c in self.send.call_args_list},
                         {"My Todoist", "My Todoist reminder"})

    def test_dry_run_leaves_schedule_and_deliveries_untouched(self):
        output = StringIO()
        with patch.object(send_reminders, "configuration", return_value=("live", self.send)):
            call_command("send_reminders", dry_run=True, stdout=output)
            self.assertIn("Pending notifications: 1", output.getvalue())
            self.assertFalse(DailySummary.objects.filter(last_day__isnull=False).exists())
            self.assertFalse(Delivery.objects.exists())
            self.send.assert_not_called()
            call_command("send_reminders", once=True, stdout=output)
            call_command("send_reminders", once=True, stdout=output)
        self.send.assert_called_once()
