from datetime import UTC, datetime, time, timedelta
from io import StringIO
from unittest.mock import Mock, patch

from django.core.management import call_command, CommandError
from django.test import TestCase
from django.utils import timezone

from main.admin_database import PREVIEW
from mytodoist import reminders
from mytodoist.management.commands import send_reminders
from mytodoist.models import Task, TaskReminder
from .dispatcher import dispatch, prune
from .models import Delivery, Subscription


APP = "mytodoist"
GENERATION = "a" * 64


class DeliveryTests(TestCase):
    def setUp(self):
        self.now = self.enterContext(patch("django.utils.timezone.now"))
        self.now.return_value = datetime(2027, 1, 1, 14, tzinfo=UTC)
        self.device = self.device_for("phone")
        self.task = Task.objects.create(title="A private task")
        self.alert = TaskReminder.objects.create(task=self.task, at=timezone.now())
        self.send = Mock(return_value=201)

    def device_for(self, name, app=APP, generation=GENERATION, age=3600, expiry=86400):
        return Subscription.objects.create(
            app=app, generation=generation, endpoint="https://push.invalid/" + name,
            auth="private", p256dh="key", created_at=timezone.now() - timedelta(seconds=age),
            expires_at=timezone.now() + timedelta(seconds=expiry),
        )

    def tick(self):
        return dispatch(APP, GENERATION, send_reminders.notifications, self.send)

    def advance(self, seconds):
        self.now.return_value += timedelta(seconds=seconds)

    def test_registration_scope_and_once_per_device_across_restarts(self):
        self.device_for("phone", app="other")
        self.device_for("revoked", generation="b" * 64)
        self.device_for("expired", expiry=0)
        self.advance(1)
        self.device_for("new", age=0)
        mac = self.device_for("mac")
        self.assertEqual(self.tick(), {"accepted": 2})
        self.assertEqual(self.tick(), {})
        self.assertEqual({c.args[0] for c in self.send.call_args_list}, {self.device, mac})
        self.assertEqual(self.send.call_args.args[1], {
            "title": "My Todoist reminder", "body": self.task.title, "taskId": self.task.pk,
            "tag": f"mytodoist-{self.alert.pk}:2027-01-01T14:00:00+00:00",
        })
        # Acceptance by the service must not acknowledge the in-app card.
        self.assertEqual(len(reminders.due()), 1)
        self.assertEqual(Delivery.objects.filter(status=201, retry_at=None).count(), 2)

    def test_retry_respects_dismissal_rescheduling_and_completion(self):
        self.task.due = timezone.localdate()
        self.task.time = time(8, 15)
        self.task.save()
        self.alert.before = 15
        self.alert.at = None
        self.alert.save()
        self.send.return_value = 503
        self.assertEqual(self.tick(), {"retry": 1})
        self.task.time = self.task.time.replace(hour=9)
        self.task.save()
        self.advance(30)
        self.assertEqual(self.tick(), {})
        self.advance(3570)
        self.assertEqual(self.tick(), {"retry": 1})
        self.assertEqual(Delivery.objects.count(), 2)
        self.task.completed = True
        self.task.save()
        self.advance(30)
        self.assertEqual(self.tick(), {})
        self.task.completed = False
        self.task.save()
        reminders.dismiss(str(self.alert.pk), reminders.due()[0]["trigger"])
        self.assertEqual(self.tick(), {})
        self.assertEqual(self.send.call_count, 2)

    def test_recurring_reminder_sends_latest_occurrence_only(self):
        self.alert.interval = 60
        self.alert.save()
        self.tick()
        self.advance(3 * 3600)
        self.assertEqual(self.tick(), {"accepted": 1})
        self.assertEqual(self.tick(), {})
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(Delivery.objects.latest("trigger").trigger, timezone.now())

    def test_backoff_is_bounded_and_stops_on_permanent_errors(self):
        self.send.side_effect = [429, TimeoutError("private"), 500, 0, 408, 503, 504, 503]
        for delay in (20, 40, 80, 160, 320, 640, 900):
            self.assertEqual(self.tick(), {"retry": 1})
            self.advance(delay - 1)
            self.assertEqual(self.tick(), {})
            self.advance(1)
        self.assertEqual(self.tick(), {"failed": 1})
        self.advance(1800)
        self.assertEqual(self.tick(), {})
        TaskReminder.objects.create(task=self.task, at=timezone.now())
        self.send.side_effect = [400]
        self.assertEqual(self.tick(), {"failed": 1})
        self.advance(1800)
        self.assertEqual(self.tick(), {})
        self.assertTrue(Subscription.objects.exists())

    def test_stale_endpoint_deletes_only_its_own_device(self):
        mac = self.device_for("mac")
        self.device_for("retired")
        self.send.side_effect = lambda sub, _: 201 if sub == mac else (404 if sub == self.device else 410)
        self.assertEqual(self.tick(), {"accepted": 1, "expired": 2})
        self.assertEqual(Subscription.objects.get(), mac)
        self.assertEqual(Delivery.objects.get().subscription, mac)
        self.assertTrue(TaskReminder.objects.exists())

    def test_claim_lease_prevents_overlap_and_late_expiry_cannot_delete_renewed_claim(self):
        def slow(*args):
            self.assertEqual(self.tick(), {})
            self.advance(61)
            self.send.side_effect = None
            self.assertEqual(self.tick(), {"accepted": 1})
            return 410

        self.send.side_effect = slow
        self.assertEqual(self.tick(), {"superseded": 1})
        self.assertEqual(Subscription.objects.get(), self.device)
        self.assertEqual(Delivery.objects.get().status, 201)
        self.assertEqual(self.send.call_count, 2)

    def test_task_completed_during_a_previous_send_is_not_delivered(self):
        self.device_for("mac")

        def finish(*args):
            self.task.completed = True
            self.task.save()
            return 201

        self.send.side_effect = finish
        self.assertEqual(self.tick(), {"accepted": 1})
        self.assertEqual(self.send.call_count, 1)

    def test_expired_receipts_do_not_cause_repeat_alerts_and_pruning_is_scoped(self):
        self.device.expires_at += timedelta(days=2)
        self.device.save()
        self.tick()
        self.device_for("retired")
        self.device_for("other", app="other")
        self.advance(86401)
        prune(APP)
        self.assertFalse(Delivery.objects.exists())
        self.assertEqual(Subscription.objects.count(), 2)
        self.assertEqual(self.tick(), {})
        self.assertEqual(self.send.call_count, 1)

    def test_command_dry_run_no_writes_and_private_logs(self):
        out = StringIO()
        self.device_for("expired", expiry=0)
        self.send.side_effect = TimeoutError("https://push.invalid/phone private")
        with patch.object(send_reminders, "configuration", return_value=(GENERATION, self.send)):
            call_command("send_reminders", "--dry-run", stdout=out)
            self.assertIn("Pending notifications: 1", out.getvalue())
            self.assertFalse(Delivery.objects.exists())
            self.assertEqual(Subscription.objects.count(), 2)
            self.send.assert_not_called()
            call_command("send_reminders", "--once", stdout=out)
        self.assertIn("retry: 1", out.getvalue())
        self.assertNotIn("private", out.getvalue())
        self.assertNotIn(self.device.endpoint, out.getvalue())
        self.assertEqual(PREVIEW["webpush_subscription"], "id app created_at expires_at")

    def test_missing_generation_fails_closed(self):
        with patch.object(send_reminders, "configuration", return_value=("", self.send)):
            with self.assertRaises(CommandError):
                call_command("send_reminders", "--once")
        self.send.assert_not_called()
        self.assertFalse(Delivery.objects.exists())

    def test_worker_continues_on_a_twenty_second_cadence(self):
        with (
            patch.object(send_reminders, "configuration", return_value=(GENERATION, self.send)),
            patch.object(send_reminders, "close_old_connections"),
            patch.object(send_reminders.time, "monotonic", side_effect=[0, 2, 20, 21]),
            patch.object(send_reminders.time, "sleep", side_effect=[None, KeyboardInterrupt]) as sleep,
            self.assertRaises(KeyboardInterrupt),
        ):
            call_command("send_reminders", stdout=StringIO())
        self.assertEqual([item.args[0] for item in sleep.call_args_list], [18, 19])
        self.send.assert_called_once()
