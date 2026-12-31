"""Scores answers from 0 (wrong) to 1 (right).

The rules were fixed before any model was tested, so they can't favour a strategy.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

from pydantic import JsonValue

from evals.items import Item

# A minus sign counts only at the start of a number, so "10-18" is 10 and 18, not -18.
NUMBER = re.compile(r"(?:(?<![\w)])-)?(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(?:\.[0-9]+)?")
ANSWER_LABEL = re.compile(r"answer[\s*_]*:", re.IGNORECASE)


@dataclass(frozen=True)
class Answer:
    text: str
    finish_reason: str | None  # Why the model stopped, as reported by the provider.


@dataclass(frozen=True)
class Grade:
    score: float
    exact: bool  # Differs from score == 1 only in rare cases, such as reordered words.


class NotAnAnswer(Exception):
    """The call failed, so there is nothing to grade. Try again instead of scoring zero."""


WRONG = Grade(0.0, exact=False)


def grade(item: Item, answer: Answer) -> Grade:
    if answer.finish_reason == "length":
        # Cut off by the token limit. It might hold the right number by luck, or half a word.
        return WRONG
    if answer.finish_reason not in ("stop", "content_filter"):
        raise NotAnAnswer(f"{item.id}: finish reason was {answer.finish_reason!r}")
    return GRADERS[item.task](answer.text, item.expected)


def grade_maths(text: str, expected: JsonValue) -> Grade:
    right = final_number(text) == Decimal(str(expected))
    return Grade(float(right), exact=right)


def final_number(text: str) -> Decimal | None:
    """The number after the last "Answer:", or the last number if there is no such label."""
    text = text.replace("\u2212", "-").replace("$", "").replace("\\", "").replace("{,}", ",")
    labels = list(ANSWER_LABEL.finditer(text))
    if not labels:
        numbers = NUMBER.findall(text)
        return to_decimal(numbers[-1]) if numbers else None
    lines = text[labels[-1].end() :].strip(" \n\t*_").splitlines()
    numbers = NUMBER.findall(lines[0]) if lines else []
    # "5 or 6" isn't an answer, even if one of them is right.
    return to_decimal(numbers[0]) if len(numbers) == 1 else None


def to_decimal(number: str) -> Decimal:
    return Decimal(number.replace(",", ""))


def grade_short_qa(text: str, expected: JsonValue) -> Grade:
    """Compare with every accepted answer and keep the best score."""
    assert isinstance(expected, list)  # noqa: S101 - narrows the type for mypy
    accepted = [words(str(answer)) for answer in expected]
    given = words(text)
    return Grade(max(token_f1(given, right) for right in accepted), exact=given in accepted)


def words(text: str) -> list[str]:
    """Ignore capitals, punctuation and a/an/the, as the SQuAD and HotpotQA scorers do.

    They remove only ASCII punctuation. We remove all of it, so 9–18 matches 9-18.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(char for char in text if unicodedata.category(char)[0] not in "PS")
    return [word for word in text.split() if word not in ("a", "an", "the")]


def token_f1(given: list[str], right: list[str]) -> float:
    """Balances how much of the answer is right with how much of the right answer is there."""
    if given != right and (given in (["yes"], ["no"]) or right in (["yes"], ["no"])):
        return 0.0  # No partial credit for yes or no. This is HotpotQA's rule.
    shared = sum((Counter(given) & Counter(right)).values())
    return 2 * shared / (len(given) + len(right)) if shared else 0.0


GRADERS: dict[str, Callable[[str, JsonValue], Grade]] = {
    "maths": grade_maths,
    "short_qa": grade_short_qa,
}
