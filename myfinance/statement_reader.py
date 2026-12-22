"""Local PDF text, layout recognizers and independent statement checks. No Django or AI."""
import calendar
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from io import BytesIO

import pdfplumber
from pdfplumber.utils import cluster_objects


class StatementError(ValueError):
    """Safe to show to the uploader. Do not forward parser errors or document text."""


@dataclass
class Line:
    text: str
    left: float
    words: list


def _pages(data):
    if not isinstance(data, bytes) or not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:
        raise StatementError("Choose an original, complete PDF statement.")
    if len(data) > 8 * 1024 * 1024:
        raise StatementError("Choose a PDF of 8 MB or less.")
    pages = []
    try:
        with pdfplumber.open(BytesIO(data), unicode_norm="NFKC") as pdf:
            if pdf.doc.encryption:
                raise StatementError("Use an unlocked PDF statement.")
            if not 1 <= len(pdf.pages) <= 40:
                raise StatementError("Choose a single statement of up to 40 pages.")
            for number, page in enumerate(pdf.pages, 1):
                if len(page.chars) > 30000:
                    raise StatementError("The statement is too complex to read safely.")
                # A scanned table may still have a perfectly readable header and footer.
                if any(image["width"] * image["height"] > page.width * page.height / 3
                       for image in page.images):
                    raise StatementError(f"Page {number} may include scanned activity. Use a digital PDF.")
                # Derive rows and columns from text positions, never absolute page coordinates.
                lines = []
                for words in cluster_objects(page.extract_words(), "top", 3):
                    words.sort(key=lambda w: w["x0"])
                    text = " ".join(word["text"] for word in words)
                    lines.append(Line(text, words[0]["x0"], words))
                if not lines:
                    raise StatementError(f"Page {number} has no readable text. Use a digital PDF.")
                pages.append(lines)
                page.close()
    except StatementError:
        raise
    except Exception:
        raise StatementError("Could not read this PDF. Choose an unlocked digital statement.") from None
    return pages


_NUMBERING = re.compile(r"\bpage\s*(\d+)\s*(?:of|/)\s*(\d+)\b", re.I)
_RANGE = re.compile(
    r"(?:statement period:?\s+)?([a-z]+) (\d{1,2})(?:,? (\d{4}))?\s*"
    r"(?:[-–—]|to|through)\s*(?:([a-z]+) )?(\d{1,2}),? (\d{4})", re.I)
_MONTHS = {name.lower(): i for names in (calendar.month_abbr, calendar.month_name)
           for i, name in enumerate(names) if i}
_DATED = re.compile(r"^(\d{1,2}/\d{1,2}(?:/\d{2}(?:\d{2})?)?)\s+")
_DOLLARS = r"\$\s*(?:[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,12})\.[0-9]{2}"
_VALUE = rf"(?:[-−–]?\s*{_DOLLARS}|\({_DOLLARS}\))"
_AMOUNT = re.compile(rf"\s+({_VALUE})$")
_REWARD = re.compile(rf"\s+\d+(?:\.\d+)?\s*%\s+({_VALUE})(?=\s|$)")


def _period(pages):
    intervals = set()
    try:
        for lines in pages:
            for line in lines:
                match = _RANGE.fullmatch(line.text)
                if match:
                    m, day, year, m2, day2, year2 = match.groups()
                    first, last = _MONTHS[m.lower()], _MONTHS[(m2 or m).lower()]
                    start = date(int(year or (int(year2) - (first > last))), first, int(day))
                    end = date(int(year2), last, int(day2))
                    intervals.add((start, end))
    except (KeyError, ValueError):
        intervals.clear()
    if len(intervals) != 1:
        raise StatementError("Could not verify a single statement period.")
    start, end = intervals.pop()
    if start.year < 2000 or not 0 <= (end - start).days < 45:
        raise StatementError("Check the dates of this monthly statement.")
    return start, end


def _row_date(raw, start, end):
    # A purchase can precede the cycle. Never turn a missing year into today's year.
    month, day, *year = raw.split("/")
    for candidate in {start.year - 1, start.year, end.year}:
        if year and not str(candidate).endswith(year[0]):
            continue
        try:
            value = date(candidate, int(month), int(day))
        except ValueError:
            continue
        if start - timedelta(days=45) <= value <= end:
            return value.isoformat()
    return None


def _cents(value):
    sign = -1 if value.strip().startswith(("-", "−", "–", "(")) else 1
    return sign * int(re.sub(r"[^0-9]", "", value))


# Apple Card profile. The section supplies the sign semantics. Descriptions never
# select a table, authorize an action or override the statement's dollar amount.
_HEADER = re.compile(
    r"(?P<dates>(?:(?:transaction|purchase) )?date(?: post(?:ing|ed)? date)?|"
    r"post(?:ing|ed)? date(?: (?:transaction|purchase) date)?) (?:description|merchant|details) "
    r"(?:(?:daily cash|rewards|cash back) )?amount(?: \(USD\))?(?: daily cash| rewards| cash back)?", re.I)
_SECTION = re.compile(r"(payments|(?:pending )?(?:transactions|purchases))"
                      r"(?: (?:made )?by (.+?))?(?: \(continued\))?", re.I)
_BALANCES = {"previous total balance": "Opening balance", "opening balance": "Opening balance",
             "beginning balance": "Opening balance", "total balance": "Closing balance",
             "closing balance": "Closing balance", "ending balance": "Closing balance"}
# Other panels often print unrelated amounts on the same baseline as the account summary.
_BALANCE = re.compile(rf"\b({'|'.join(_BALANCES)}):?\s+({_VALUE})(?=\s|$)", re.I)
_CURRENCY = re.compile(r"(?i:(?:(?:account|statement) )?currency):?\s+([A-Z]{3})\b")
_ACTIVITY = re.compile(r"total (payments|charges credits (?:and|&) returns|transactions|purchases|daily cash|interest)"
                       r"(?:(?: made)? (?:by|for) (.+)| (?:this month|to account))?", re.I)


def _control(label, current_holder):
    label = label.replace(",", "").strip(" :")
    match = _ACTIVITY.fullmatch(label)
    if not match:
        return None
    activity, holder = match.groups()
    category = {"payments": "Payments", "daily cash": "Daily Cash", "interest": "Interest"}.get(
        activity.lower(), "Net charges")
    if holder and holder.lower() in ("this period", "this month", "the period"):
        holder = ""
    if holder is None and not label.lower().endswith("to account"):
        holder = current_holder if category in ("Net charges", "Daily Cash") else ""
        if category == "Daily Cash" and not holder:  # Repeated per-person rewards appendix.
            return None
    return category, holder or ""


def _kind(payments, pending, description, cents):
    if not cents or pending:
        return "review"
    if payments:
        return "payment" if cents < 0 else "review"
    if re.search(r"\b(refund|return|reversal)\b", description, re.I):
        return "refund" if cents < 0 else "review"
    return "expense" if cents > 0 else "review"


class AppleCard:
    def __init__(self, pages):
        self.start, self.end = _period(pages)
        self.count = len(pages)
        self.rows = []
        self.controls = {}
        self.issues = []
        self.rewards = defaultdict(int)
        self.charges = defaultdict(int)
        self.payments = defaultdict(int)

    def read(self, pages):
        for number, lines in enumerate(pages, 1):
            labels = [pair for line in lines for pair in _NUMBERING.findall(line.text)]
            if labels != [(str(number), str(self.count))]:
                self.issues.append(f"Check the printed page number and total on page {number}.")
            self._page(number, lines)
            if len(self.rows) > 1000:
                raise StatementError("This statement has more than 1,000 entries.")
        if not self.rows:
            raise StatementError("No Apple Card activity tables recognized. Check the statement layout.")
        return self._verify()

    def _page(self, number, lines):
        holder, section = "", ""
        column = previous = None
        for line in lines:
            text = line.text
            currency = _CURRENCY.match(text)
            if currency and currency[1] != "USD":
                raise StatementError("This reader only supports Apple Card statements in USD.")
            heading = _SECTION.fullmatch(text)
            if heading:
                section = heading[1].lower()
                holder = heading[2] or ""
                column = previous = None
                continue
            if section and (header := _HEADER.fullmatch(text)):
                date_labels = header["dates"].lower()
                # The left edge of the description is also where wrapped text starts.
                column = next(word["x0"] for word in line.words
                              if word["text"].lower() in ("description", "merchant", "details"))
                previous = None
                continue
            dated = _DATED.match(text)
            if dated:
                previous = None
                if column is not None:
                    previous = self._row(number, dated, section, holder, date_labels)
                if previous is None:
                    self.issues.append(f"Check the date, columns or amount on page {number}.")
                continue

            for balance in _BALANCE.finditer(text):
                self._record((_BALANCES[balance[1].lower()], ""), balance[2], number)
            amount = _AMOUNT.search(text)
            control = _control(text[:amount.start()], holder) if amount else None
            if control:
                self._record(control, amount[1], number)
                column = previous = None
                continue

            if column is None or _NUMBERING.search(text):
                continue
            bonus = _REWARD.search(text)
            if previous and bonus and re.search(r"\b(daily cash|offer|rewards)\b", text, re.I):
                if not previous.get("pending"):
                    self.rewards[holder] += _cents(bonus[1])
            elif "$" in text or re.match(r"\d+[/-]\d+", text):
                self.issues.append(f"Unrecognized activity on page {number}.")
            elif previous and abs(line.left - column) < 5:
                previous["description"] += " " + text

    def _record(self, control, raw, page):
        value = _cents(raw)
        if self.controls.setdefault(control, value) != value:
            self.issues.append(f"Conflicting {control[0].lower()} totals on page {page}.")

    def _row(self, page, dated, section, holder, date_labels):
        day = _row_date(dated[1], self.start, self.end)
        detail = dated.string[dated.end():]
        dates = {}
        if date_labels.count("date") == 2:
            second = _DATED.match(detail)
            if not second:
                return None
            posted = _row_date(second[1], self.start, self.end)
            if date_labels.startswith("post"):
                day, posted = posted, day
            if not day or not posted or posted < day or posted < self.start.isoformat():
                return None
            dates = {"purchase_date": day, "posting_date": posted}
            detail = detail[second.end():]
        elif date_labels.startswith("post"):
            dates = {"posting_date": day}
        elif date_labels != "date":
            dates = {"purchase_date": day}
        if _DATED.match(detail):
            return None  # Another date column without a recognized meaning.
        # Remove only a paired percentage and reward value. Amount and rewards
        # may switch places. An unexpected extra money column needs review.
        reward = _REWARD.search(detail)
        if reward:
            detail = detail[:reward.start()] + detail[reward.end():]
        amount = _AMOUNT.search(detail)
        if not day or not amount:
            return None
        description = detail[:amount.start()].strip()
        if (not description or "$" in description or description.endswith(("-", "−", "–", "%"))
                or re.search(r"\b(?:CAD|AUD|NZD|HKD|EUR|GBP)$", description, re.I)):
            return None
        cents = _cents(amount[1])
        payments = section == "payments"
        pending = section.startswith("pending ") or bool(re.search(r"\bpending\b", description, re.I))
        kind = _kind(payments, pending, description, cents)
        row = {**dates, "page": page, "holder": holder, "date": day, "description": description,
               "raw_amount": amount[1].strip(), "cents": cents, "kind": kind}
        self.rows.append(row)
        if pending:
            row["pending"] = True
        elif payments:
            self.payments[holder] += cents
        else:
            self.charges[holder] += cents
            if reward:
                self.rewards[holder] += _cents(reward[1])
        return row

    def _verify(self):
        """Independently verify the printed controls before any filtering or matching."""
        opening = self.controls.get(("Opening balance", ""))
        closing = self.controls.get(("Closing balance", ""))
        expected = {"Payments": self.payments, "Net charges": self.charges,
                    "Daily Cash": self.rewards, "Interest": {}}
        for (label, holder), printed in self.controls.items():
            if label not in expected:
                continue
            amounts = expected[label]
            actual = amounts.get(holder, 0) if holder else sum(amounts.values())
            if actual != printed:
                dollars, cents = divmod(abs(printed - actual), 100)
                self.issues.append(f"{label} differs from the printed total by ${dollars:,}.{cents:02}.")
        if opening is not None and closing is not None:
            if opening + sum(self.charges.values()) + sum(self.payments.values()) != closing:
                self.issues.append("The activity does not explain the closing balance.")

        required = {(name, "") for name in ("Opening balance", "Closing balance", "Payments",
                                             "Net charges", "Interest")}
        required.update(("Net charges", holder) for holder in self.charges)
        verification = "reconciled"
        if self.issues:
            verification = "discrepancy"
        elif required - self.controls.keys():
            verification = "rows_only"
            self.issues.append("Some independent statement totals are unavailable. Check each row individually.")
        totals = {f"{name} · {holder}" if holder else name: value
                  for (name, holder), value in self.controls.items() if name not in _BALANCES.values()}
        return {"bank": "apple_card", "start": self.start.isoformat(), "end": self.end.isoformat(),
                "currency": "USD", "pages": self.count, "opening": opening, "closing": closing,
                "totals": totals, "verification": verification, "issues": list(dict.fromkeys(self.issues)),
                "rows": self.rows}


def read_statement(data: bytes) -> dict:
    pages = _pages(data)
    if any(re.match(r"Apple Card (?:Customer|Statement|is issued by)\b", line.text, re.I)
           for page in pages for line in page):
        return AppleCard(pages).read(pages)
    raise StatementError("This reader supports digital Apple Card statements only.")
