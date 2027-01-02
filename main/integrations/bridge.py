"""Read the monthly Bridge balance and planned annual brokerage contribution."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation

import gspread
from django.conf import settings


@dataclass(frozen=True)
class BridgeSnapshot:
    as_of: date
    balance_k: Decimal | None
    plan_k: Decimal | None


def _matches_month(value, today: date) -> bool:
    # Sheets returns date cells as serial days, even when displayed as "Jan2027".
    if isinstance(value, (int, float)):
        month = date(1899, 12, 30) + timedelta(days=int(value))
        return (month.year, month.month) == (today.year, today.month)
    return str(value).replace(" ", "").lower() == today.strftime("%b%Y").lower()


def _amount(row, index=0) -> Decimal | None:
    if len(row) <= index:
        return None
    try:
        amount = Decimal(str(row[index]).replace(",", "").removeprefix("$"))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def fetch_bridge_snapshot(today: date) -> BridgeSnapshot:
    if not settings.PERSONAL_FINANCE_SPREADSHEET_ID:
        raise ValueError("PERSONAL_FINANCE_SPREADSHEET_ID must be configured.")
    client = gspread.service_account(
        filename=settings.PERSONAL_FINANCE_SA_KEY_PATH,
        scopes=["https://www.googleapis.com/auth/spreadsheets.readonly"],
    )
    client.set_timeout((3, 6))
    response = client.http_client.values_batch_get(
        settings.PERSONAL_FINANCE_SPREADSHEET_ID,
        ["Bridge!A2:B", "Retirement!A8:A", "Retirement!G8:G"],
        params={"valueRenderOption": "UNFORMATTED_VALUE"},
    )
    months, years, plans = (item.get("values", []) for item in response["valueRanges"])
    balance = next(
        (_amount(row, 1) for row in months if row and _matches_month(row[0], today)),
        None,
    )
    plan = next(
        (_amount(plan_row) for year, plan_row in zip(years, plans)
         if year and year[0] in (today.year, str(today.year))),
        None,
    )
    # Only Bridge stores dollars. Retirement column G is already in thousands.
    return BridgeSnapshot(today, balance / 1000 if balance is not None else None, plan)
