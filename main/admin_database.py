"""SQLite inventory and bounded, read-only previews for the Antibes admin."""

from django.apps import apps
from django.contrib import admin
from django.core.paginator import Paginator
from django.db import OperationalError, connection
from django.db.migrations.recorder import MigrationRecorder
from django.http import Http404
from django.shortcuts import render
from django.utils.formats import number_format


# Explicit column lists keep new tables and sensitive fields out of row previews.
# In particular, never select password hashes, session keys or session contents.
PREVIEW = {
    "auth_group": "id name",
    "auth_group_permissions": "id group_id permission_id",
    "auth_permission": "id name content_type_id codename",
    "auth_user": "id username is_active is_staff is_superuser date_joined last_login",
    "auth_user_groups": "id user_id group_id",
    "auth_user_user_permissions": "id user_id permission_id",
    "django_admin_log": "id action_time user_id content_type_id action_flag",
    "django_content_type": "id app_label model",
    "django_migrations": "id app name applied",
    "django_session": "expire_date",
    "fleet_alertsettings": "id revision checked_at",
    "fleet_incident": "id machine rule started_at observed_at opened_at notified_at closed_at outcome",
    "fleet_machine": "key online address last_seen latest_at checked_at inventoried_at",
    "fleet_sample": ("id machine_id minute cpu memory_used memory_total disk_used disk_total "
                     "received sent interval active"),
    # Keep financial values, names and transaction details in the permissioned model views.
    "myfinance_category": "id active display_order",
    "myfinance_subcategory": "id category_id active display_order",
    "myfinance_source": "id active display_order",
    "myfinance_transaction": "id subcategory_id source_id",
    "myfinance_importbatch": "state revision verification",
    "myfinance_importrow": "id number decision",
    "myfinance_importreceipt": "revision created_at",
    "myfinance_monthlybudget": "id category_id month",
    "myfinance_monthlyincome": "id month",
    "myfinance_annualinvestmentgoal": "id year",
    "myfinance_monthlyinvestmentplan": "id month",
    "mytodoist_label": "id name color favorite revision",
    "mytodoist_project": "id name icon color favorite revision",
    "mytodoist_savedfilter": "id name color favorite project_id inbox label_id priority date keyword revision",
    "mytodoist_task": ("id title project_id priority completed due time recurrence repeat_anchor "
                       "description revision"),
    "mytodoist_task_labels": "id task_id label_id",
    "mytodoist_taskimage": "id task_id",
    "mytodoist_taskreminder": "id task_id at interval every clock before dismissed",
    "mytodoist_dailysummary": "slot at enabled revision last_day last_trigger",
    # A Web Push endpoint and its keys belong only to the sending service.
    "webpush_subscription": "id app created_at expires_at",
    "webpush_delivery": "id subscription_id trigger attempts status retry_at",
}


def table_sizes(cursor):
    # Request one total per B-tree and include indexes with their owning table.
    # Some SQLite builds omit dbstat.
    try:
        cursor.execute("""
            SELECT m.tbl_name, SUM(s.pgsize)
              FROM dbstat AS s JOIN sqlite_master AS m ON m.name = s.name
             WHERE s.aggregate = TRUE AND m.type IN ('table', 'index')
             GROUP BY m.tbl_name
        """)
    except OperationalError as error:
        if "no such table: dbstat" not in str(error):
            raise
        return {}
    return dict(cursor.fetchall())


def tables():
    return [name for name in connection.introspection.table_names() if not name.startswith("sqlite_")]


def row_count(cursor, name):
    # Only called with a name from SQLite's catalog. Identifiers cannot be bound.
    identifier = '"' + name.replace('"', '""') + '"'
    cursor.execute(f"SELECT COUNT(*) FROM {identifier}")
    return cursor.fetchone()[0]


def overview(request):
    inventory = []
    with connection.cursor() as cursor:
        cursor.execute("PRAGMA page_count")
        pages = cursor.fetchone()[0]
        cursor.execute("PRAGMA page_size")
        size = pages * cursor.fetchone()[0]
        sizes = table_sizes(cursor)
        for name in tables():
            count = row_count(cursor, name)
            inventory.append({
                "name": name,
                "records": number_format(count, force_grouping=True),
                "size": sizes.get(name),
            })

    return render(request, "main/admin/database.html", {
        **admin.site.each_context(request),
        "title": "Database overview",
        "tables": inventory,
        "database_size": size,
        "sizes_available": bool(sizes),
    })


def table_detail(request, table):
    if table not in tables():
        raise Http404
    with connection.cursor() as cursor:
        cursor.execute("SELECT name, type, pk FROM pragma_table_info(%s) ORDER BY cid", [table])
        schema = cursor.fetchall()

    models = {model._meta.db_table: model for model in apps.get_models(include_auto_created=True)}
    models["django_migrations"] = MigrationRecorder.Migration
    columns = PREVIEW.get(table, "").split()
    page = None
    if columns and table in models:
        records = models[table].objects.order_by("-pk").values_list(*columns)
        page = Paginator(records, 25).get_page(request.GET.get("page"))

    return render(request, "main/admin/table.html", {
        **admin.site.each_context(request),
        "title": "Table details",
        "table": table,
        "columns": columns,
        "rows": [zip(columns, row, strict=True) for row in page] if page else [],
        "schema": schema,
        "page": page,
    })
