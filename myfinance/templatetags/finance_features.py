from django import template
from django.conf import settings


register = template.Library()


@register.simple_tag
def assistant_enabled():
    return settings.MYFINANCE_AI_ENABLED
