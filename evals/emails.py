"""Invents customer emails, each with the right answer."""

from datetime import date, timedelta

from pydantic import JsonValue

from evals.items import Item, Split, ask
from evals.made_up import AGENTS, FIRST_NAMES, LAST_NAMES, PRODUCTS, random_for, write_date

EMAIL_PROMPT = """\
Extract the data from this customer email. Reply with only a JSON object with these keys:
- customer_name
- order_number: the order the customer wants help with
- product
- quantity: a number, how many were ordered
- order_date
- request: "refund", "replacement", "cancellation" or "address_change"
- reply_by: the date the customer needs an answer by
- phone: the number to call the customer on

Write dates as YYYY-MM-DD. If a date has no year, use the year the email was sent. Copy names, \
references and phone numbers exactly. Use null for anything the email doesn't give.

Email:
{document}"""

REQUESTS = {
    "refund": [
        "It arrived damaged and I want my money back, not another one.",
        "It isn't what I expected. I'm sending it back, so please return what I paid.",
    ],
    "replacement": [
        "It arrived cracked. Please send a new one. I don't want my money back.",
        "It stopped working after a day, so I'd like you to swap it for one that works.",
    ],
    "cancellation": [
        "It hasn't been sent yet and we no longer need it, so please don't send it.",
        "Our plans have changed. Please call off the order before it leaves the warehouse.",
    ],
    "address_change": [
        "We've moved, so please deliver it to 14 Mill Lane and not to our old office.",
        "I gave the wrong street. It should go to 52 Station Road. Everything else is right.",
    ],
}


def make_email(id: str, split: Split) -> Item:
    rng = random_for(id)
    first, last = rng.choice(FIRST_NAMES[split]), rng.choice(LAST_NAMES[split])
    agent = rng.choice(AGENTS)
    order, old_order = (f"ORD-{number}" for number in rng.sample(range(10_000, 99_999), 2))
    product, old_product = rng.sample(PRODUCTS[split], 2)
    quantity, wrong_quantity, old_quantity = rng.sample(range(2, 30), 3)
    # Every date falls in 2026, so leaving out the year is never a trick.
    sent = date(2026, 3, 1) + timedelta(days=rng.randrange(270))
    ordered = sent - timedelta(days=rng.randrange(3, 25))
    reply_by = sent + timedelta(days=rng.randrange(3, 15)) if rng.random() < 0.6 else None
    # These numbers are set aside for fiction, so they never belong to anyone.
    phone, fax = (f"020 7946 0{number}" for number in rng.sample(range(100, 999), 2))
    has_phone = rng.random() < 0.6
    request = rng.choice(list(REQUESTS))

    def short(day: date) -> str:
        return rng.choice([f"{day.day} {day:%B}", f"{day:%B} {day.day}", write_date(rng, day)])

    body = [
        rng.choice(
            [
                f"I'm writing about order {order}, placed on {short(ordered)}: "
                f"{product}, quantity {quantity}.",
                f"On {short(ordered)} I ordered {quantity} x {product}. The order number is "
                f"{order}.",
            ]
        )
    ]
    if rng.random() < 0.4:
        body.append(f"My last email said {wrong_quantity}, but that was a mistake.")
    body.append(rng.choice(REQUESTS[request]))
    if reply_by:
        body.append(f"I need an answer by {short(reply_by)}.")
    if has_phone:
        body.append(f"You can call me on {phone}.")

    signature = [f"{first} {last}"]
    if rng.random() < 0.5:
        signature.append(f"Fax: {fax}")
    lines = [
        f"From: {first} {last} <{first.lower()}.{last.lower()}@example.com>",
        "To: help@shop.example",
        f"Date: {sent.day} {sent:%B} {sent.year}",
        f"Subject: {rng.choice(['Help with my order', 'Order query', f'Order {order}'])}",
        "",
        f"Hi {agent},",
        "",
        " ".join(body),
        "",
        "Thanks,",
        *signature,
    ]
    if rng.random() < 0.6:
        lines += [
            "",
            f"> {agent} wrote on {short(ordered - timedelta(days=rng.randrange(5, 30)))}:",
            f"> Good news: order {old_order} ({old_quantity} x {old_product}) has arrived.",
        ]
    expected: dict[str, JsonValue] = {
        "customer_name": f"{first} {last}",
        "order_number": order,
        "product": product,
        "quantity": quantity,
        "order_date": ordered.isoformat(),
        "request": request,
        "reply_by": reply_by.isoformat() if reply_by else None,
        "phone": phone if has_phone else None,
    }
    messages = ask(EMAIL_PROMPT.format(document="\n".join(lines)))
    return Item(id=id, task="extraction", split=split, messages=messages, expected=expected)
