"""Answers known to be right must pass, and answers known to be wrong must fail."""

import pytest

from evals.grading import Answer, Grade, NotAnAnswer, grade
from evals.items import Item, Message


def item(task: str, expected: object) -> Item:
    return Item.model_validate(
        {
            "id": "test/1",
            "task": task,
            "split": "dev",
            "messages": [Message(role="user", content="?")],
            "expected": expected,
        }
    )


def grade_text(task: str, expected: object, text: str) -> Grade:
    return grade(item(task, expected), Answer(text, "stop"))


@pytest.mark.parametrize(
    "text",
    [
        "16 - 3 = 13, plus 1221.\nAnswer: 1234",
        "Answer: 1,234",
        "Answer: $1,234.00",
        "Answer: 1234.",
        "**Answer:** 1234",
        "**Answer: 1234**",
        "Final answer: 1234 dollars",
        "Answer:\n1234",
        "Answer: \\$1{,}234",
        "Answer: \\boxed{1234}",
        "Answer: 5\nWait, that's wrong.\nAnswer: 1234",
        "Answer: 1234\n\nI checked this in 2 ways.",
        "So she has 1234 eggs.",
        "The range is 7-1234",
    ],
)
def test_right_maths_answers_pass(text: str) -> None:
    assert grade_text("maths", "1234", text) == Grade(1.0, exact=True)


@pytest.mark.parametrize(
    "text",
    [
        "Answer: 1235",
        "Answer: -1234",
        "Answer: -$1234",
        "Answer: \u22121234",
        "Answer: 1234.5",
        "Answer: 12345",
        "Answer: 1234 or 1235",
        "Answer: 1234/2",
        "Answer: 1234\nWait, that's wrong.\nAnswer: 5",
        "It is 1234.\nAnswer: unknown",
        "It is 1234.\nAnswer:",
        "First 1234, then 7.",
        "I don't know.",
        "",
    ],
)
def test_wrong_maths_answers_fail(text: str) -> None:
    assert grade_text("maths", "1234", text) == Grade(0.0, exact=False)


@pytest.mark.parametrize(
    ("accepted", "text"),
    [
        (["Denver Broncos"], "Denver Broncos"),
        (["Denver Broncos"], "the denver broncos."),
        (["1879", "24 March 1879"], "24 March 1879"),
        (["9\u201318"], "9-18"),
        (["300,000"], "300000"),
        (["Mot\u00f6rhead"], "Moto\u0308rhead"),  # The same letter, stored in two ways.
        (["yes"], "Yes."),
    ],
)
def test_right_short_answers_get_full_marks(accepted: list[str], text: str) -> None:
    assert grade_text("short_qa", accepted, text) == Grade(1.0, exact=True)


@pytest.mark.parametrize(
    ("accepted", "text"),
    [
        (["Denver Broncos"], "Carolina Panthers"),
        (["1879"], "1878"),
        (["Denver Broncos"], ""),
        (["Denver Broncos"], "The"),
        (["yes"], "no"),
        (["yes"], "Yes and no"),
        (["no"], "There is no way to know"),
    ],
)
def test_wrong_short_answers_get_nothing(accepted: list[str], text: str) -> None:
    assert grade_text("short_qa", accepted, text) == Grade(0.0, exact=False)


@pytest.mark.parametrize(
    ("accepted", "text", "score"),
    [
        (["Barack Obama"], "President Barack Obama", 0.8),
        (["1879", "24 March 1879"], "March 1879", 0.8),  # The best of 0.67 and 0.8.
        (["New York New York"], "New York", 2 / 3),
        (["Denver Broncos"], "Denver Denver", 0.5),  # Repeating a word earns nothing extra.
    ],
)
def test_partly_right_short_answers_get_part_marks(
    accepted: list[str], text: str, score: float
) -> None:
    result = grade_text("short_qa", accepted, text)

    assert result.score == pytest.approx(score)
    assert not result.exact


def test_reordered_words_are_not_an_exact_match() -> None:
    assert grade_text("short_qa", ["Obama Barack"], "Barack Obama") == Grade(1.0, exact=False)


@pytest.mark.parametrize(("task", "expected"), [("maths", "12"), ("short_qa", ["12"])])
def test_a_cut_off_answer_is_wrong_even_if_it_looks_right(task: str, expected: object) -> None:
    assert grade(item(task, expected), Answer("12", "length")) == Grade(0.0, exact=False)


@pytest.mark.parametrize("finish_reason", ["error", None, "something new"])
def test_a_failed_call_is_not_graded(finish_reason: str | None) -> None:
    with pytest.raises(NotAnAnswer, match="test/1"):
        grade(item("maths", "12"), Answer("12", finish_reason))


def test_a_blocked_answer_is_graded_like_any_other() -> None:
    assert grade(item("maths", "12"), Answer("", "content_filter")).score == 0
