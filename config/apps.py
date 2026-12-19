from django.contrib.admin.apps import AdminConfig


class AntibesAdminConfig(AdminConfig):
    default_site = "config.admin_site.AntibesAdminSite"
