"""Invents invoices, each with the right answer."""

from datetime import date, timedelta

from pydantic import JsonValue

from evals.items import Item, Split, ask
from evals.made_up import PLACES, PRODUCTS, TRADES, random_for, write_date

INVOICE_PROMPT = """\
Extract the data from this invoice. Reply with only a JSON object with these keys:
- supplier: the company that sent the invoice
- customer: the company being billed
- invoice_number
- purchase_order
- invoice_date
- due_date
- currency: a three-letter code such as EUR
- tax: a number
- total: a number, with tax included and before taking off any deposit
- line_items: a list in the order shown, each with description, quantity and unit_price

Write dates as YYYY-MM-DD. Copy names and references exactly. Use null for anything the invoice \
doesn't give.

Invoice:
{document}"""


def make_invoice(id: str, split: Split) -> Item:
    rng = random_for(id)
    supplier, customer = (
        f"{place} {rng.choice(TRADES)} Ltd" for place in rng.sample(PLACES[split], 2)
    )
    number = f"INV-{rng.randrange(10_000, 99_999)}"
    order = f"PO-{rng.randrange(1_000, 9_999)}" if rng.random() < 0.7 else None
    issued = date(2026, 1, 1) + timedelta(days=rng.randrange(300))
    ordered = issued - timedelta(days=rng.randrange(5, 40))
    due = issued + timedelta(days=rng.choice([14, 30, 45, 60])) if rng.random() < 0.7 else None
    # Money is in cents until the end, because adding up floats goes wrong.
    lines = [
        (product, rng.randrange(1, 40), rng.randrange(300, 60_000, 5))
        for product in rng.sample(PRODUCTS[split], rng.randrange(2, 6))
    ]
    subtotal = sum(quantity * price for _, quantity, price in lines)
    rate = rng.choice([5, 10, 20])
    tax = (subtotal * rate + 50) // 100
    total = subtotal + tax
    deposit = total * rng.choice([10, 25, 50]) // 100 if rng.random() < 0.5 else None
    code, symbol = rng.choice([("USD", "US$"), ("EUR", "€"), ("GBP", "£")])
    use_symbol = rng.random() < 0.5

    def money(cents: int) -> str:
        amount = f"{cents // 100:,}.{cents % 100:02}"
        return f"{symbol}{amount}" if use_symbol else f"{amount} {code}"

    details = [
        ("Invoice number", number),
        ("Order date", write_date(rng, ordered)),
        ("Invoice date", write_date(rng, issued)),
        ("Payment due", write_date(rng, due) if due else None),
        ("Your purchase order", order),
        ("Delivery note", f"DN-{rng.randrange(1_000, 9_999)}"),
    ]
    sums = [
        ("Subtotal", money(subtotal)),
        (f"Tax at {rate}%", money(tax)),
        ("Invoice total", money(total)),
        ("Deposit already paid", money(deposit) if deposit else None),
        ("Balance to pay", money(total - deposit) if deposit else None),
    ]
    items = [
        (name, str(quantity), money(price), money(quantity * price))
        for name, quantity, price in lines
    ]
    layout = rng.choice([plain_layout, table_layout, sentence_layout])
    given_details = [(label, value) for label, value in details if value]
    given_sums = [(label, value) for label, value in sums if value]
    document = layout(supplier, customer, given_details, items, given_sums)
    expected: dict[str, JsonValue] = {
        "supplier": supplier,
        "customer": customer,
        "invoice_number": number,
        "purchase_order": order,
        "invoice_date": issued.isoformat(),
        "due_date": due.isoformat() if due else None,
        "currency": code,
        "tax": tax / 100,
        "total": total / 100,
        "line_items": [
            {"description": name, "quantity": quantity, "unit_price": price / 100}
            for name, quantity, price in lines
        ],
    }
    messages = ask(INVOICE_PROMPT.format(document=document))
    return Item(id=id, task="extraction", split=split, messages=messages, expected=expected)


type Pairs = list[tuple[str, str]]
type Lines = list[tuple[str, str, str, str]]


def plain_layout(supplier: str, customer: str, details: Pairs, items: Lines, sums: Pairs) -> str:
    return "\n".join(
        [supplier, "INVOICE", "", f"Bill to: {customer}"]
        + [f"{label}: {value}" for label, value in details]
        + [""]
        + [f"{name}, {quantity} at {price} each: {cost}" for name, quantity, price, cost in items]
        + [""]
        + [f"{label}: {value}" for label, value in sums]
    )


def table_layout(supplier: str, customer: str, details: Pairs, items: Lines, sums: Pairs) -> str:
    return "\n".join(
        [f"# Invoice from {supplier}", ""]
        + [f"**{label}** {value}  " for label, value in details]
        + ["", "| Item | Unit price | Qty | Amount |", "| --- | --- | --- | --- |"]
        + [f"| {name} | {price} | {quantity} | {cost} |" for name, quantity, price, cost in items]
        + [f"| {label} | | | {value} |" for label, value in sums]
        + ["", f"Customer: {customer}"]
    )


def sentence_layout(supplier: str, customer: str, details: Pairs, items: Lines, sums: Pairs) -> str:
    bought = "; ".join(f"{quantity} x {name} at {price}" for name, quantity, price, _ in items)
    return (
        f"To {customer}: this is an invoice for goods supplied by {supplier}. "
        + " ".join(f"{label}: {value}." for label, value in details)
        + f"\n\nYou bought {bought}.\n\n"
        + " ".join(f"{label}: {value}." for label, value in sums)
    )
