"""Makes 240 documents to extract data from: 120 invoices and 120 customer emails.

uv run python -m evals.extraction            build, and check nothing has changed
uv run python -m evals.extraction --update   accept a deliberate change

They are invented, so no model has seen them before and every right answer is known. Each one
also holds details that look right but aren't, such as an order date next to the invoice date.
"""

from pathlib import Path

from evals.emails import make_email
from evals.invoices import make_invoice
from evals.items import Item, build_from_command_line, split_of

FOLDER = Path(__file__).parent
ITEMS_PATH = FOLDER / "data" / "extraction.jsonl"
MANIFEST_PATH = FOLDER / "extraction_items.csv"


def make_all(dev: int = 30, test: int = 90) -> list[Item]:
    """This many of each kind."""
    numbers = range(dev + test)
    return [
        *(make_email(f"email/{number:03}", split_of(number, dev)) for number in numbers),
        *(make_invoice(f"invoice/{number:03}", split_of(number, dev)) for number in numbers),
    ]


if __name__ == "__main__":
    build_from_command_line(make_all, ITEMS_PATH, MANIFEST_PATH)
