"""Per-app VAPID identity. Keep signing keys outside source control and static files."""

import re
from base64 import urlsafe_b64encode

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from django.conf import settings
from django.utils.crypto import salted_hmac


def key_path(app):
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", app):
        raise ValueError("Invalid application identifier")
    return settings.WEBPUSH_KEY_DIR / f"{app}.pem"


def signing_key(app):
    path = key_path(app)
    try:
        if path.is_symlink() or path.stat().st_mode & 0o077:
            return None
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    except (OSError, TypeError, ValueError):
        return None
    if isinstance(key, ec.EllipticCurvePrivateKey) and isinstance(key.curve, ec.SECP256R1):
        return key


def encode_public_key(key):
    point = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    return urlsafe_b64encode(point).rstrip(b"=").decode("ascii")


def public_key(app):
    key = signing_key(app)
    return encode_public_key(key) if key else ""


def generation(app):
    """Invalidate old registrations when the site password, signing secret or app key changes."""
    key = public_key(app)
    if not key or not (settings.PRIVATE_PASSWORD_HASH or (settings.DEBUG and settings.LOCAL_APP_DIRECTORY)):
        return ""
    return salted_hmac("antibes.webpush." + app, key + ":" + settings.PRIVATE_PASSWORD_HASH,
                       algorithm="sha256").hexdigest()
