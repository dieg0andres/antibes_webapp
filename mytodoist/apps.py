from django.apps import AppConfig


class MyTodoistConfig(AppConfig):
    name = "mytodoist"
    verbose_name = "My Todoist"

    def ready(self):
        from . import pictures  # Register cleanup for workspace and admin deletes.
