"""Build the homepage from the active URLconf without calling any views."""

import re

from django.conf import settings
from django.urls import NoReverseMatch, URLResolver, get_resolver, reverse
from django.urls.resolvers import RegexPattern
from django.utils.text import capfirst


# Names control presentation only. Paths come from Django, including nested includes.
PAGE_GROUPS = {
    "Apps": {
        "myfinance": "MyFinance",
        "mytodoist": "My Todoist",
        "fleet": "Fleet",
        "bridge_enhanced": "Bridge",
        "giotube": "GioTube",
        "tag2_0": "Tag 2.0",
    },
    "MyFinance": {
        "myfinance_ai": "Astra",
        "myfinance_transactions": "Transactions",
        "myfinance_add": "Add transaction",
        "myfinance_budgets": "Monthly budgets",
        "myfinance_investments": "Investments",
        "myfinance_income": "Net Income",
    },
    "My Todoist": {
        "mytodoist_quick_add": "My Todoist Quick Add",
        "mytodoist_dashboard": "My Todoist Dashboard",
    },
    "Tag 2.0": {"tag2_0_leaderboard_ui": "Tag 2.0 leaderboard"},
    "Bridge": {"bridge_remote_control": "Phone remote"},
}
KEYWORDS = {
    "myfinance": "dashboard spending expenses",
    "myfinance_ai": "AI assistant chat imports statements PDF CSV",
    "myfinance_add": "new expense",
    "myfinance_investments": "annual goals contributions withdrawals",
    "mytodoist": "tasks today reminders",
    "mytodoist_quick_add": "new task dictate AI attach pictures files",
    "mytodoist_dashboard": "tasks ten-day view",
    "fleet": "machines network health servers",
    "bridge_enhanced": "enhanced display",
    "bridge_remote_control": "control pairing",
    "giotube": "videos",
    "tag2_0": "game",
    "tag2_0_leaderboard_ui": "scores",
}
BRIDGE_SCREENS = {
    "bridge": "Balance & plan", "photos": "Photos", "clock": "Clock", "world": "World clocks",
    "calendar": "Calendar", "weather": "Weather", "stocks": "Stocks", "glance": "At a Glance",
}
DATA = {
    "myfinance_investment_history": ("Review MyFinance investment history", "Local copy only"),
    "myfinance_import_review": ("Review MyFinance statement", "Import ID"),
    "myfinance_import_data": ("MyFinance statement entries and decisions", "Import ID"),
    "myfinance_data": ("MyFinance dashboard data", "GET"),
    "myfinance_details": ("MyFinance transaction details", "Transaction ID"),
    "myfinance_edit": ("Edit MyFinance transaction", "Transaction ID"),
    "mytodoist_summaries": ("My Todoist daily summaries", "GET + POST"),
    "fleet_data": ("Fleet health and usage", "GET"),
    "fleet_settings": ("Fleet alert settings", "GET + POST"),
    "fleet_badge": ("Fleet badge count", "GET"),
    "bridge_photos": ("Bridge photos", "GET"),
    "bridge_weather": ("Bridge weather", "GET"),
    "bridge_stocks": ("Bridge stocks", "GET"),
    "bridge_remote_status": ("Remote status", "GET"),
    "tag2_0_leaderboard": ("Tag 2.0 leaderboard", "GET + POST"),
}
ACTION_LABELS = {
    "myfinance_delete": "Delete MyFinance transactions",
    "myfinance_import_upload": "Import MyFinance statement",
    "myfinance_unlock": "Unlock MyFinance",
    "mytodoist_ai_draft": "Draft a My Todoist task with AI",
    "mytodoist_push": "My Todoist push notifications",
    "fleet_push": "Fleet push notifications",
    "fleet_report": "Fleet machine report",
    "bridge_remote_start": "Start pairing",
    "bridge_remote_cancel": "Cancel pairing code",
    "bridge_remote_pair": "Pair remote",
    "bridge_remote_rename": "Rename display",
    "bridge_remote_rename_remote": "Rename this remote",
    "bridge_remote_remove": "Remove display",
    "bridge_remote_command": "Send command",
    "bridge_remote_poll": "Poll for commands",
    "bridge_remote_disconnect": "Disconnect remote",
}
FILES = {
    "myfinance_manifest": ("MyFinance app manifest", "GET"),
    "myfinance_worker": ("MyFinance service worker", "GET"),
    "mytodoist_manifest": ("My Todoist app manifest", "GET"),
    "mytodoist_quick_add_manifest": ("Quick Add app manifest", "GET"),
    "mytodoist_worker": ("My Todoist service worker", "GET"),
    "mytodoist_picture": ("My Todoist task picture", "Picture ID"),
    "mytodoist_file": ("My Todoist task file", "File ID"),
    "fleet_manifest": ("Fleet app manifest", "GET"),
    "fleet_worker": ("Fleet service worker", "GET"),
    "bridge_photo": ("Bridge photo", "Photo ID"),
}
ADMIN_LABELS = {
    "index": "Django admin", "login": "Sign in", "logout": "Sign out",
    "password_change": "Change password", "password_change_done": "Password changed",
    "jsi18n": "JavaScript translations", "app_list": "App index",
    "auth_user_password_change": "Change user password",
    "database": "Database overview", "database_table": "Table details",
    "media": "Media browser", "media_collection": "Media collection", "media_preview": "Image preview",
    "fleet_machine_change": "View machine", "fleet_sample_change": "View sample",
}
ADMIN_INPUTS = {
    "logout": "POST only",
    "autocomplete": "Parameters",
    "search": "Search term",
    "app_list": "App name",
    "view_on_site": "Content type & object ID",
    "database_table": "Table name",
    "media_collection": "Collection",
    "media_preview": "Collection & image ID",
    "fleet_machine_add": "Disabled",
    "fleet_machine_delete": "Disabled",
    "fleet_sample_add": "Disabled",
    "fleet_sample_delete": "Disabled",
}


def _patterns(resolver, prefix="/", namespace=""):
    for item in resolver.url_patterns:
        part = str(item.pattern)
        if isinstance(item.pattern, RegexPattern):
            # Admin uses named regex groups for the app index and catch-all.
            part = re.sub(r"\(\?P(<\w+>)[^)]*\)", r"\1", part.removeprefix("^").removesuffix("$"))
        path = prefix + part
        if isinstance(item, URLResolver):
            child = f"{item.namespace}:" if item.namespace else ""
            yield from _patterns(item, path, namespace + child)
        else:
            yield namespace + (item.name or ""), path, item


def _admin_title(pattern):
    name = pattern.name
    if name in ADMIN_LABELS:
        return ADMIN_LABELS[name]
    model = getattr(pattern.callback, "model_admin", None)
    if model:
        action = name.rsplit("_", 1)[-1] if name else "redirect"
        if action == "changelist":
            return capfirst(model.opts.verbose_name_plural)
        if action in {"history", "redirect"}:
            return f"{capfirst(model.opts.verbose_name)} {action}"
        return f"{action.capitalize()} {model.opts.verbose_name}"
    return capfirst(name.replace("_", " ")) if name else "Unmatched admin URL"


def build_directory():
    pages = {title: [] for title in PAGE_GROUPS}
    groups = {"Data endpoints": [], "Remote actions": [], "Files": [], "Other": [], "Django admin": []}
    for name, path, pattern in _patterns(get_resolver()):
        if name == "index":  # The wordmark links home.
            continue
        try:
            url = reverse(name) if pattern.name else None
        except NoReverseMatch:
            url = None  # Keep the pattern visible when a URL needs arguments.

        row = {"name": name, "path": url or path, "url": url}
        if name == "myfinance_add" and url:
            row["url"] = reverse(name, query={"from": "home"})
        section = next((key for key, names in PAGE_GROUPS.items() if name in names), None)
        if name == "myfinance_ai" and not settings.MYFINANCE_AI_ENABLED:
            groups["Data endpoints"].append({**row, "url": None, "title": "MyFinance AI", "note": "Disabled"})
        elif section and url:
            pages[section].append({**row, "title": PAGE_GROUPS[section][name], "keywords": KEYWORDS.get(name, "")})
        elif name in ("bridge_balance", "bridge_glance"):
            # The launcher opens these screens with the regular display controls.
            title = "Embedded balance" if name == "bridge_balance" else "At a Glance redirect"
            groups["Other"].append({**row, "title": title})
        elif name in DATA:
            title, note = DATA[name]
            if name.startswith("myfinance_import_") and not settings.MYFINANCE_AI_ENABLED:
                row["url"], note = None, "Disabled"
            if name == "myfinance_investment_history" and not settings.MYFINANCE_HISTORY_REVIEW:
                row["url"], note = None, "Disabled"
            groups["Data endpoints"].append({**row, "title": title, "note": note})
        elif name in ACTION_LABELS:
            groups["Remote actions"].append({
                **row, "title": ACTION_LABELS[name], "note": "POST only", "url": None,
            })
        elif name in FILES:
            title, note = FILES[name]
            groups["Files"].append({**row, "title": title, "note": note})
        elif pattern.lookup_str == "django.views.static.serve":
            groups["Files"].append({**row, "title": "Media file", "note": "File path"})
        elif name.startswith("admin:"):
            note = ADMIN_INPUTS.get(pattern.name)
            if note:
                row["url"] = None
            elif not url:
                note = "Object ID" if pattern.pattern.converters else "Pattern"
            groups["Django admin"].append({**row, "title": _admin_title(pattern), "note": note})
        else:
            # Newly registered routes remain discoverable before they get friendly labels.
            title = capfirst((name or pattern.lookup_str).replace("_", " "))
            groups["Other"].append({**row, "title": title})

    for title, rows in pages.items():
        order = list(PAGE_GROUPS[title])
        rows.sort(key=lambda row: order.index(row["name"]))
    return {"pages": pages, "groups": groups, "screens": BRIDGE_SCREENS}
