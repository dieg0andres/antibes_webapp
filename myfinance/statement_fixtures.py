"""Small fictional statements for offline importer tests. No stored bank PDFs."""


def make_pdf(pages, *, scanned_page=None):
    """Write positioned text in a minimal, uncompressed PDF using a standard font."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    refs = []
    for page_number, page in enumerate(pages, 1):
        number = len(objects) + 1
        refs.append(f"{number} 0 R")
        content = ""
        if page_number == scanned_page:
            # A large bitmap with a separate text layer, as on a mixed statement.
            content = "q 520 0 0 610 36 36 cm BI /W 1 /H 1 /BPC 8 /CS /G /F /AHx ID FF>\nEI Q\n"
        for line, cells in enumerate(page):
            for x, value in cells:
                literal = value.encode("cp1252").hex()
                content += f"BT /F1 9 Tf {x} {752 - line * 16} Td <{literal}> Tj ET\n"
        objects.extend([
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {number + 1} 0 R >>",
            f"<< /Length {len(content)} >>\nstream\n{content}endstream",
        ])
    objects[1] = f"<< /Type /Pages /Count {len(refs)} /Kids [{' '.join(refs)}] >>"
    result = "%PDF-1.4\n"
    offsets = ["0000000000 65535 f \n"]
    for number, obj in enumerate(objects, 1):
        offsets.append(f"{len(result):010d} 00000 n \n")
        result += f"{number} 0 obj\n{obj}\nendobj\n"
    return (result + f"xref\n0 {len(offsets)}\n{''.join(offsets)}"
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{len(result)}\n%%EOF\n").encode("ascii")


def apple_pages(*, shifted=False, missing=False, controls=True):
    """Every figure in the summary is independent of the transaction rows."""
    left, desc, reward, amount = (72, 180, 485, 351) if shifted else (30, 100, 405, 532)
    date = "Purchase Date" if shifted else "Date"
    details = "Merchant" if shifted else "Description"
    cash = "Rewards" if shifted else "Daily Cash"
    period = "April 1 - 30, 2026" if shifted else "Apr 1 — Apr 30, 2026"
    pages = [[] for _ in range(4)]

    def label(title, value=None):
        if value is None:
            page.append([(left, title)])
        elif controls:
            page.append([(left, title), (532, value)])

    def header(holder):
        label(f"Transactions by {holder}")
        page.append([(left, date), (desc, details), (reward, cash), (amount, "Amount")])

    def charge(day, name, daily, value):
        page.append([(left, day), (desc, name), (reward, daily), (amount, value)])

    for number, page in enumerate(pages, 1):
        label("Apple Card Customer")
        label(period)
        if number == 1:
            label("Opening balance" if shifted else "Previous Total Balance", "$100.00")
            label("Closing balance" if shifted else "Total Balance", "$169.50")
            label("Account Activity")
            label("Total payments for this period", "-$50.00")
            label("Total charges, credits, and returns by Alex Test", "$52.50")
            label("Total charges, credits, and returns by Blair Sample", "$67.00")
            label("Total charges, credits, and returns for this period", "$119.50")
            label("Total Daily Cash to account", "$1.74")
            label("Total interest for this month", "$0.00")
        elif number == 2:
            label("Payments made by Alex Test")
            page.append([(left, "Date"), (desc, "Description"), (532, "Amount")])
            page.append([(left, "04/12/2026"), (desc, "ACH Deposit"), (532, "-$50.00")])
            label("Total payments for this period", "-$50.00")
            label("Transactions")
            header("Alex Test")
            charge("03/31/2026", "Blue Cafe", "2% $0.09", "$4.50")
            charge("04/08/2026", "Book Shop", "2% $0.48", "$24.00")
        elif number == 3:
            header("Alex Test")
            if not missing:
                charge("04/08/2026", "Book Shop", "2% $0.48", "$24.00")
            label("Total Daily Cash this month", "$1.05")
            label("Total charges, credits and returns", "$52.50")
        else:
            header("Blair Sample")
            charge("04/21/2026", "New Market", "1% $0.70", "$70.00")
            page.append([(desc, "New Town USA")])
            page.append([(desc, "Spring Daily Cash offer"), (reward, "1% $0.02")])
            charge("04/22/2026", "New Market refund", "1% -$0.03", "-$3.00")
            label("Total Daily Cash this month", "$0.69")
            label("Total charges, credits and returns", "$67.00")
        label(f"Page {number} of 4" if shifted else f"Page {number} /4")
    return pages


def apple_pdf(**options):
    return make_pdf(apple_pages(**options))


def astra_report():
    """Fictional transcription for mocked reads. No PDF library or bank data required."""
    def row(day, description, cents, rewards, kind="expense", holder="Alex Test"):
        return dict(date="2026-" + day, posting_date="", description=description, cents=cents,
                    rewards=rewards, kind=kind, holder=holder)

    return {
        "institution": "Apple Card", "account_type": "credit_card", "currency": "USD", "complete": True,
        "start": "2026-04-01", "end": "2026-04-30", "page_count": 4,
        "opening": 10000, "closing": 16950, "payments": -5000, "charges": 11950,
        "interest": 0, "rewards": 174,
        "holders": [
            dict(name="Alex Test", charges=5250, rewards=105),
            dict(name="Blair Sample", charges=6700, rewards=69),
        ],
        "pages": [
            dict(number=1, readable=True, rows=[]),
            dict(number=2, readable=True, rows=[
                row("04-12", "ACH Deposit", -5000, None, "payment"),
                row("03-31", "Blue Cafe", 450, 9),
                row("04-08", "Book Shop", 2400, 48),
            ]),
            dict(number=3, readable=True, rows=[row("04-08", "Book Shop", 2400, 48)]),
            dict(number=4, readable=True, rows=[
                row("04-21", "New Market New Town USA", 7000, 72, holder="Blair Sample"),
                row("04-22", "New Market refund", -300, -3, "refund", "Blair Sample"),
            ]),
        ],
    }


def checking_report():
    """Fictional bank register with a check image, repeated debits, a fee and a refund."""
    def entry(section, activity, cents, description, merchant, purchase=""):
        return dict(section=section, description=description, merchant=merchant,
                    date="2026-06-02", purchase_date=purchase, cents=cents, activity=activity)

    entries = [
        entry("deposits", "deposit", 20000, "Deposit Ref 9001", "Deposit"),
        entry("deposits", "refund", 250, "Shop refund 9002", "Sample Shop"),
        entry("withdrawals", "payment", -6000, "Card repayment", "Sample Card"),
        entry("withdrawals", "transfer", -4000, "Transfer to savings", "Savings"),
        entry("withdrawals", "expense", -300, "Purchase Cafe ref 9010", "Test Cafe", "2026-05-31"),
        entry("withdrawals", "pending", -220, "Authorization", "Demo"),
    ]
    debit = entry("withdrawals", "funding", -500, "Account funding ref 111", "Demo Fund")
    totals = {"deposits": 20250, "withdrawals": -11300, "checks": -2000, "fees": -100}
    return {
        "institution": "Bank of America", "account_type": "checking", "currency": "USD",
        "start": "2026-06-01", "end": "2026-06-30",
        "complete": True, "page_count": 4, "opening": 8000, "closing": 14850,
        "summary": totals, "subtotals": totals.copy(), "check_count": 1,
        "check_images": [dict(page=4, number="123", cents=2000, payee="Sample Studio", memo="Art lessons")],
        "pages": [
            {"number": 1, "readable": True, "rows": []},
            {"number": 2, "readable": True, "rows": entries},
            {"number": 3, "readable": True, "rows": [
                debit, debit.copy(),
                entry("checks", "check", -2000, "123", "Check"),
                entry("fees", "fee", -100, "ATM Fee ref 111", "Test Cafe"),
            ]},
            {"number": 4, "readable": True, "rows": []},
        ],
    }


def checking_pdf():
    """Grouped activity, a continuation page and a non-negotiable check facsimile."""
    pages = [[
        [(36, "Bank of America"), (218, "Advantage Plus Banking - Checking"), (505, f"Page {n} of 4")],
        [(36, "June 1 - June 30, 2026"), (218, "Fictional statement"), (505, "USD")],
        [],
    ] for n in range(1, 5)]
    pages[0].extend([
        [(36, "Account summary")],
        [(36, "Beginning balance"), (505, "$80.00")],
        [(36, "Deposits and other additions"), (505, "$202.50")],
        [(36, "Withdrawals and other subtractions"), (505, "-$113.00")],
        [(36, "Checks"), (505, "-$20.00")],
        [(36, "Service fees"), (505, "-$1.00")],
        [(36, "Ending balance"), (505, "$148.50")],
    ])
    heading = [(36, "Date"), (120, "Description"), (266, "Payee")]
    amount = (505, "Amount")
    pages[1].extend([
        [(36, "Deposits and other additions")], [*heading, amount],
        [(36, "06/02/26"), (120, "Deposit Ref 9001"), (266, "Deposit"), (505, "$200.00")],
        [(36, "06/02/26"), (120, "Shop refund 9002"), (266, "Sample Shop"), (505, "$2.50")],
        [(36, "Total deposits and other additions"), (505, "$202.50")],
        [],
        [(36, "Withdrawals and other subtractions")],
        [*heading, (344, "Purchase date"), (433, "Status"), amount],
        [(36, "06/02/26"), (120, "Card repayment"), (266, "Sample Card"), (505, "-$60.00")],
        [(36, "06/02/26"), (120, "Transfer to savings"), (266, "Savings"), (505, "-$40.00")],
        [(36, "06/02/26"), (120, "Purchase Cafe ref 9010"), (266, "Test Cafe"), (344, "05/31/26"), (505, "-$3.00")],
        [(36, "06/02/26"), (120, "Authorization"), (266, "Demo"), (433, "Pending"), (505, "-$2.20")],
        [(36, "Continued on next page")],
    ])
    pages[2].extend([
        [(36, "Withdrawals and other subtractions (continued)")], [*heading, amount],
        [(36, "06/02/26"), (120, "Account funding ref 111"), (266, "Demo Fund"), (505, "-$5.00")],
        [(36, "06/02/26"), (120, "Account funding ref 111"), (266, "Demo Fund"), (505, "-$5.00")],
        [(36, "Total withdrawals and other subtractions (posted only)"), (505, "-$113.00")],
        [],
        [(36, "Checks")],
        [(36, "Date"), (120, "Check number"), (505, "Amount")],
        [(36, "06/02/26"), (120, "123"), (505, "-$20.00")],
        [(36, "Total checks"), (120, "1 check"), (505, "-$20.00")],
        [],
        [(36, "Service fees")], [*heading, amount],
        [(36, "06/02/26"), (120, "ATM Fee ref 111"), (266, "Test Cafe"), (505, "-$1.00")],
        [(36, "Total service fees"), (505, "-$1.00")],
    ])
    pages[3].extend([
        [(36, "Check images"), (120, "Check 123"), (505, "$20.00")],
        [],
        [(76, "SAMPLE - VOID"), (410, "June 1, 2026"), (505, "No. 123")],
        [],
        [(76, "Pay to the order of"), (180, "Sample Studio"), (505, "$20.00")],
        [(76, "Twenty and 00/100 dollars")],
        [],
        [(76, "Memo"), (180, "Art lessons"), (410, "NON-NEGOTIABLE")],
    ])
    return make_pdf(pages)


def third_pdf():
    """An unfamiliar chronological ledger. Print all controls independently of the mock."""
    pages = [[
        [(36, "Harbor Community Bank"), (212, "Everyday Checking"), (424, "July 1 - July 31, 2026")],
        [(36, "Fictional statement"), (212, "USD"), (424, f"Page {n} of 2")],
        [],
        [(36, "Posted"), (104, "Purchased"), (174, "Activity"), (374, "Out"), (440, "In"), (512, "Balance")],
    ] for n in (1, 2)]
    pages[0].extend([
        [(174, "Opening balance"), (512, "$300.00")],
        [(36, "Jul 01"), (174, "Payroll deposit 801"), (440, "$150.00"), (512, "$450.00")],
        [(36, "Jul 02"), (104, "Jun 30"), (174, "Harbor Books purchase 802"), (374, "$29.75"), (512, "$420.25")],
        [(36, "Jul 06"), (174, "Harbor Books refund 803"), (440, "$4.25"), (512, "$424.50")],
    ])
    pages[1].extend([
        [(36, "Jul 09"), (174, "Sunset Bakery purchase 804"), (374, "$7.50"), (512, "$417.00")],
        [(36, "Jul 31"), (174, "Monthly service fee"), (374, "$2.00"), (512, "$415.00")],
        [(174, "Closing balance"), (512, "$415.00")],
        [],
        [(36, "Monthly summary")],
        [(36, "Deposits and credits"), (174, "Withdrawals"), (310, "Checks"), (440, "Fees")],
        [(36, "$154.25"), (174, "-$37.25"), (310, "$0.00"), (440, "-$2.00")],
    ])
    return make_pdf(pages)


def third_report():
    """Expected two-page transcription of the fictional Harbor Community Bank statement."""
    def entry(day, section, activity, cents, description, merchant, purchase=""):
        return dict(date=f"2026-07-{day:02}", purchase_date=purchase, section=section, activity=activity,
                    cents=cents, description=description, merchant=merchant)

    return {
        "institution": "Harbor Community Bank", "account_type": "checking", "currency": "USD",
        "start": "2026-07-01", "end": "2026-07-31", "complete": True, "page_count": 2,
        "opening": 30000, "closing": 41500,
        "summary": {"deposits": 15425, "withdrawals": -3725, "checks": 0, "fees": -200},
        "subtotals": {"deposits": None, "withdrawals": None, "checks": None, "fees": None},
        "check_count": None, "check_images": [],
        "pages": [
            dict(number=1, readable=True, rows=[
                entry(1, "deposits", "deposit", 15000, "Payroll deposit 801", "Payroll"),
                entry(2, "withdrawals", "expense", -2975, "Harbor Books purchase 802", "Harbor Books", "2026-06-30"),
                entry(6, "deposits", "refund", 425, "Harbor Books refund 803", "Harbor Books"),
            ]),
            dict(number=2, readable=True, rows=[
                entry(9, "withdrawals", "expense", -750, "Sunset Bakery purchase 804", "Sunset Bakery"),
                entry(31, "fees", "fee", -200, "Monthly service fee", "Monthly service fee"),
            ]),
        ],
    }
