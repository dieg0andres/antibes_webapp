import re
import unicodedata

from django.apps import AppConfig
from django.db.backends.signals import connection_created


def label_key(name):
    if name is None:
        return None
    # SQLite's NOCASE only folds ASCII. Match the drawer's case/accent-insensitive
    # sort and compare embedded numbers naturally (Shop 2 before Shop 10).
    text = unicodedata.normalize("NFKD", name.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\d+", lambda m: m[0].zfill(255), text)


def register_label_key(sender, connection, **kwargs):
    if connection.vendor == "sqlite":
        connection.connection.create_function("myfinance_label_key", 1, label_key, deterministic=True)


class MyFinanceConfig(AppConfig):
    name = "myfinance"
    verbose_name = "MyFinance"

    def ready(self):
        connection_created.connect(register_label_key)
