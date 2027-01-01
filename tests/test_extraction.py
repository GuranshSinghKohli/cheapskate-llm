"""The invented documents must be fair, and their grader must check every field."""

import json
import re
from datetime import date
from typing import Any

import pytest

from evals.extraction import MANIFEST_PATH, make_all
from evals.grading import Answer, Grade, find_json, grade
from evals.items import Item, Split, manifest_rows, read_manifest
from evals.made_up import FIRST_NAMES, LAST_NAMES, PLACES, PRODUCTS

ITEMS = make_all()


def document_of(item: Item) -> str:
    return re.split(r"\n(?:Invoice|Email):\n", item.messages[0].content)[1]


def expected_of(item: Item) -> dict[str, Any]:
    assert isinstance(item.expected, dict)
    return item.expected


def ways_to_write(day: str) -> list[str]:
    d = date.fromisoformat(day)
    return [day, f"{d.day} {d:%B}", f"{d:%B} {d.day}", f"{d.day:02}-{d:%b}-{d.year}"]


def test_the_documents_are_the_ones_we_committed_to() -> None:
    assert manifest_rows(ITEMS) == read_manifest(MANIFEST_PATH)


def test_there_are_60_dev_and_180_test_documents_and_none_repeat() -> None:
    kinds = [(item.id.split("/")[0], item.split) for item in ITEMS]

    assert {kind: kinds.count(kind) for kind in kinds} == {
        ("email", "dev"): 30,
        ("email", "test"): 90,
        ("invoice", "dev"): 30,
        ("invoice", "test"): 90,
    }
    assert len({document_of(item) for item in ITEMS}) == 240


def test_dev_and_test_share_no_companies_customers_or_products() -> None:
    for item in ITEMS:
        other: Split = "test" if item.split == "dev" else "dev"
        text = document_of(item)
        names = PLACES[other] + PRODUCTS[other] + FIRST_NAMES[other] + LAST_NAMES[other]
        assert not [name for name in names if re.search(rf"\b{name}\b", text)]


@pytest.mark.parametrize("item", ITEMS, ids=lambda item: item.id)
def test_every_answer_can_be_found_in_its_document(item: Item) -> None:
    text = document_of(item)
    expected = expected_of(item)
    for key, value in expected.items():
        if value is None or key in ("request", "currency", "line_items"):
            continue
        if key.endswith("_date") or key == "reply_by":
            assert any(way in text for way in ways_to_write(value)), key
        elif isinstance(value, float):
            assert f"{value:,.2f}" in text, key
        else:
            assert str(value) in text, key
    for line in expected.get("line_items", []):
        assert line["description"] in text
        assert f"{line['unit_price']:,.2f}" in text


def test_missing_details_really_are_missing() -> None:
    clues = {
        "due_date": "Payment due",
        "purchase_order": "purchase order",
        "reply_by": "answer by",
        "phone": "call me",
    }
    seen = {(key, True) for key in clues} | {(key, False) for key in clues}
    for item in ITEMS:
        for key in clues.keys() & expected_of(item).keys():
            missing = expected_of(item)[key] is None
            assert (clues[key] in document_of(item)) != missing
            seen.discard((key, missing))
    assert seen == set()  # Each detail is missing in some documents and given in others.


def test_invoice_sums_add_up() -> None:
    for item in ITEMS:
        if item.id.startswith("invoice/"):
            data = expected_of(item)
            lines = data["line_items"]
            subtotal = sum(line["quantity"] * line["unit_price"] for line in lines)
            assert data["total"] == pytest.approx(subtotal + data["tax"])


EXPECTED = {
    "customer": "Ashford Printing Ltd",
    "total": 1200.5,
    "due_date": None,
    "line_items": [{"description": "Desk lamp", "quantity": 2, "unit_price": 10.0}],
}
ITEM = ITEMS[0].model_copy(update={"id": "test/1", "expected": EXPECTED})


def score(text: str) -> Grade:
    return grade(ITEM, Answer(text, "stop"))


def with_changes(**changes: Any) -> str:
    return json.dumps(EXPECTED | changes)


@pytest.mark.parametrize(
    "text",
    [
        with_changes(),
        json.dumps(EXPECTED, indent=2),
        f"```json\n{with_changes()}\n```",
        f"Here is the data:\n{with_changes()}\nAnything else?",
        with_changes(customer=" ashford  printing LTD"),
        with_changes(total=1200.50, line_items=[EXPECTED["line_items"][0] | {"quantity": 2.0}]),  # type: ignore[index]
        json.dumps(dict(reversed(EXPECTED.items()))),
    ],
    ids=["plain", "indented", "code block", "chatty", "capitals", "2.0 for 2", "other order"],
)
def test_right_answers_get_full_marks(text: str) -> None:
    assert score(text) == Grade(1.0, exact=True)


LINE = {"description": "Desk lamp", "quantity": 2, "unit_price": 10.0}


@pytest.mark.parametrize(
    "changes",
    [
        {"customer": "Ashford Printing"},
        {"total": 1200.05},
        {"total": "1200.50"},
        {"total": None},
        {"due_date": "2026-01-01"},
        {"due_date": ""},
        {"due_date": "null"},
        {"line_items": []},
        {"line_items": [LINE, LINE]},
        {"line_items": [LINE | {"quantity": 3}]},
        {"line_items": [LINE | {"quantity": True}]},
        {"line_items": [LINE | {"note": "extra"}]},
        {"line_items": LINE},
    ],
    ids=str,
)
def test_one_wrong_field_of_four_loses_a_quarter(changes: dict[str, Any]) -> None:
    assert score(with_changes(**changes)) == Grade(0.75, exact=False)


def test_missing_and_invented_fields_lose_marks() -> None:
    without_date = {key: value for key, value in EXPECTED.items() if key != "due_date"}

    assert score(json.dumps(without_date)) == Grade(0.75, exact=False)
    assert score(with_changes(notes="none")) == Grade(0.8, exact=False)


def test_true_is_not_the_number_one() -> None:
    item = ITEM.model_copy(update={"expected": {"quantity": 1}})

    assert grade(item, Answer('{"quantity": true}', "stop")).score == 0
    assert grade(item, Answer('{"quantity": 1}', "stop")).score == 1


@pytest.mark.parametrize(
    "text",
    ["", "I can't read this.", "{", '{"total": 1200.5', "[1, 2]", '"text"', "{'total': 1}"]
    + ['{"a": ' + "[" * 100_000 + "}"],
    ids=["empty", "refusal", "brace", "cut short", "list", "string", "Python", "very deep"],
)
def test_broken_json_scores_zero(text: str) -> None:
    assert find_json(text) is None
    assert score(text) == Grade(0.0, exact=False)
