from django.contrib import admin
from django.template.defaultfilters import filesizeformat
from django.urls import reverse
from django.utils.decorators import method_decorator
from django.utils.html import format_html
from django.views.decorators.http import require_safe
from unfold.admin import ModelAdmin

from .models import Machine, Sample


@method_decorator(require_safe, name="changelist_view")
class FleetAdmin(ModelAdmin):
    actions = None
    list_per_page = 50
    list_before_template = "fleet/admin_read_only.html"
    change_form_before_template = "fleet/admin_read_only.html"

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(Machine)
class MachineAdmin(FleetAdmin):
    list_display = ("key", "online", "address", "last_seen", "latest_at", "samples")
    list_filter = ("online",)
    search_fields = ("key", "address")
    ordering = ("key",)

    def get_list_display(self, request):
        fields = super().get_list_display(request)
        if not self.admin_site.get_model_admin(Sample).has_view_permission(request):
            return [field for field in fields if field != "samples"]
        return fields

    @admin.display(description="History")
    def samples(self, obj):
        url = reverse("admin:fleet_sample_changelist", query={"machine__key__exact": obj.key})
        return format_html('<a href="{}">View samples</a>', url)


@admin.register(Sample)
class SampleAdmin(FleetAdmin):
    list_display = ("minute", "machine", "cpu_percent", "memory", "disk", "active")
    list_filter = ("machine", "minute", "active")
    search_fields = ("machine__key",)
    ordering = ("-minute", "-pk")
    list_select_related = ("machine",)
    show_full_result_count = False

    @admin.display(description="CPU", ordering="cpu")
    def cpu_percent(self, obj):
        return None if obj.cpu is None else f"{obj.cpu:.1f}%"

    @admin.display(description="Memory used", ordering="memory_used")
    def memory(self, obj):
        return None if obj.memory_used is None else filesizeformat(obj.memory_used)

    @admin.display(description="Disk used", ordering="disk_used")
    def disk(self, obj):
        return None if obj.disk_used is None else filesizeformat(obj.disk_used)
