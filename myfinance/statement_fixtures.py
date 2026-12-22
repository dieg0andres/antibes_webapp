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
