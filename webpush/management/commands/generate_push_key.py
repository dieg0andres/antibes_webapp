import os

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from webpush.configuration import key_path, public_key


class Command(BaseCommand):
    help = "Create an app's VAPID signing key once. Never replace an existing identity."

    def add_arguments(self, parser):
        parser.add_argument("app", choices=settings.WEBPUSH_APPS)

    def handle(self, app, **options):
        path = key_path(app)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            key = ec.generate_private_key(ec.SECP256R1())
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
                stream.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
        if not public_key(app):
            raise CommandError(f"Cannot use {path}. Check the P-256 key and owner-only permissions.")
        self.stdout.write(f"VAPID key ready for {app} at {path}")
