"""Standards-based Web Push delivery. No redirects, cookies or payload logging."""

import base64
import json
import re
import time
from hashlib import sha256
from urllib.parse import urlsplit

import http_ece
import requests
from cryptography.hazmat.primitives.asymmetric import ec
from django.conf import settings
from django.core.cache import cache
from django.views.decorators.debug import sensitive_variables
from py_vapid import Vapid, VapidException

from .configuration import encode_public_key, signing_key


class UnsupportedPushService(ValueError):
    """The browser uses a provider outside the supported production services."""


def validate_endpoint(endpoint):
    # Only allow known browser push services. Check again at send time because
    # these URLs are supplied by clients and used for outbound server requests.
    if not isinstance(endpoint, str) or len(endpoint) > 2048 or not re.fullmatch(r"https://[!-~]+", endpoint):
        raise ValueError
    url = urlsplit(endpoint)
    if url.fragment or "\\" in endpoint or len(url.path) < 2:
        raise ValueError
    if re.fullmatch(r"(?:[a-z0-9-]+\.)+push\.apple\.com", url.netloc):
        return
    if url.netloc == "fcm.googleapis.com" and url.path.startswith(("/fcm/send/", "/wp/")):
        return
    if url.netloc == "updates.push.services.mozilla.com" and url.path.startswith("/wpush/"):
        return
    raise UnsupportedPushService


def _decode(value, length):
    if not isinstance(value, str) or len(value) > 90 or not re.fullmatch(r"[a-zA-Z0-9_-]+={0,2}", value):
        raise ValueError
    raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if len(raw) != length:
        raise ValueError
    return raw


def device_keys(p256dh, auth):
    public = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), _decode(p256dh, 65))
    return public, _decode(auth, 16)


def _authorization(key, endpoint):
    # Apple asks senders to reuse a token for at least one hour. Share it
    # across the scheduler and the web workers that serve the test button.
    audience = "https://" + urlsplit(endpoint).netloc
    subject = settings.WEBPUSH_SUBJECT
    identity = sha256(f"{encode_public_key(key)} {audience} {subject}".encode()).hexdigest()

    def sign():
        return Vapid(key).sign({"aud": audience, "sub": subject, "exp": int(time.time()) + 12 * 3600})

    return cache.get_or_set("vapid-" + identity, sign, timeout=11 * 3600)


@sensitive_variables()
def send_push(subscription, payload):
    """Use an optional TTL as transport metadata. Zero status means a transient failure."""
    try:
        validate_endpoint(subscription.endpoint)
        peer, auth = device_keys(subscription.p256dh, subscription.auth)
    except ValueError:
        return 400
    key = signing_key(subscription.app)
    if key is None:
        return 0
    data = payload.copy()
    ttl = data.pop("ttl", 3600)
    if type(ttl) is not int or not 0 <= ttl <= 3600:
        return 400
    message = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    if len(message) > 3993:  # RFC 8291 single 4096-byte record, including overhead.
        return 413
    body = http_ece.encrypt(message, version="aes128gcm", dh=peer, auth_secret=auth,
                            private_key=ec.generate_private_key(ec.SECP256R1()))
    try:
        headers = _authorization(key, subscription.endpoint).copy()
        headers.update({"Content-Type": "application/octet-stream", "Content-Encoding": "aes128gcm",
                        "TTL": str(ttl), "Urgency": "high"})
        with requests.Session() as session:
            session.trust_env = False
            with session.post(subscription.endpoint, data=body, headers=headers, allow_redirects=False,
                              timeout=10, stream=True) as response:
                return response.status_code
    except (requests.RequestException, VapidException):
        return 0
