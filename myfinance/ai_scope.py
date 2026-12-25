"""Typed exclusions for one report or the current chat. No free-form instructions are saved."""

from datetime import date

from django.db.models import F, Q, Value
from django.db.models.functions import Replace
from django.db.models.lookups import IExact

from .ai_entry import object_schema
from .views import dollars


FIELDS = {
    **{name: {"type": ["integer", "null"]} for name in ("category_id", "subcategory_id", "source_id", "min_cents")},
    "merchant": {"type": ["string", "null"]},
    "month": {"type": ["string", "null"]},
}
EXCLUSIONS = {"type": "array", "items": object_schema(FIELDS), "maxItems": 24}
INSTRUCTIONS = """For requests to exclude activity:
- Distinguish a filter from a what-if comparison. To measure the impact of removing a subset
  against the original, use investigate with the original scope and no new exclusions. The analyst
  needs both amounts. Keep existing chat exclusions. For only the filtered result use the rules below.
- chat_exclusions is the complete standing list. MyFinance applies it automatically to reports, never drafts.
  Normally return just a plan. Do NOT copy standing rules into plan filters or restore cleared rules from history.
  Use the plan's exclude_months for one-off month exclusions and follow-ups to that report.
- Only use duration=chat when explicitly asked to remember, change or clear a rule for the conversation.
  Use duration=once for a temporary exception or a one-off transaction exclusion. Return the complete resulting
  exclusions list, preserving unrelated rules. [] includes everything again. Never assume a new question clears
  the rules. Use plan=null for a rule change alone, or supply the requested report plan with the change.
- Each exclusion is one whole month (YYYY-MM) OR one category_id, subcategory_id, source_id or literal merchant
  substring, optionally with a minimum absolute amount in USD cents. min_cents is inclusive and may stand alone.
  Use null for other fields. Exclusions remove matching entries including refunds. Plans stay unchanged.
- If a term such as "major" has no defined threshold or matching label, ask what to include before setting a
  rule. Use unresolved to finish setting the rule after clarification. Don't pretend to remember arbitrary
  instructions or apply unsupported filters. Ask a short, specific question instead."""


def merchant_match(name):
    # Also accept punctuation variants of full names (HEB and H-E-B) in either direction.
    matching = Q(merchant__icontains=name)
    compact, field = name, F("merchant")
    for separator in ("-", ".", " ", "'", "’"):
        compact = compact.replace(separator, "")
        field = Replace(field, Value(separator), Value(""))
    if len(compact) >= 3:
        matching |= Q(IExact(field, compact))
    return matching


class Scope:
    """Compile validated catalog IDs and comparisons into one filter shared by every ledger read."""

    def __init__(self, exclusions, options, archived):
        if not isinstance(exclusions, list) or len(exclusions) > EXCLUSIONS["maxItems"]:
            raise ValueError
        self.months = set()
        self.omit = Q()
        self.labels = []
        categories = {**archived["categories"], **options["categories"]}
        subs = {**archived["subcategories"], **options["subcategories"]}
        sources = {**archived["sources"], **options["sources"]}
        for rule in exclusions:
            if not isinstance(rule, dict) or rule.keys() != FIELDS.keys():
                raise ValueError
            category, sub, source = rule["category_id"], rule["subcategory_id"], rule["source_id"]
            name, month, minimum = rule["merchant"], rule["month"], rule["min_cents"]
            if sum(x is not None for x in (category, sub, source, name, month)) > 1:
                raise ValueError
            if any(x is not None and (type(x) is not int or x not in catalog)
                   for x, catalog in ((category, categories), (sub, subs), (source, sources))):
                raise ValueError
            if month is not None:
                if (minimum is not None or not isinstance(month, str)
                        or date.fromisoformat(month + "-01").isoformat() != month + "-01"):
                    raise ValueError
                self.months.add(month)
                self.labels.append(date.fromisoformat(month + "-01").strftime("%B %Y"))
                continue
            if category is not None:
                match, label = Q(subcategory__category_id=category), categories[category]
            elif sub is not None:
                group = subs[sub]
                match, label = Q(subcategory_id=sub), f"{categories[group['category']]} / {group['name']}"
            elif source is not None:
                match, label = Q(source_id=source), sources[source]
            elif name is not None:
                if not isinstance(name, str) or not name.strip() or len(name) > 200 or "\0" in name:
                    raise ValueError
                match, label = merchant_match(name), f'merchants matching “{name}”'
            elif minimum is not None:
                match, label = Q(), "entries"
            else:
                raise ValueError
            if minimum is not None:
                if type(minimum) is not int or not 0 < minimum < 2**63:
                    raise ValueError
                match &= Q(amount_cents__gte=minimum)
                label += f" of {dollars(minimum)} or more"
            self.omit |= match
            self.labels.append(label)
