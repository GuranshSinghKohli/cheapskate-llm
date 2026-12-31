"""Picking the public questions. Uses small made-up datasets, so nothing is downloaded."""

from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest

from evals import public_data
from evals.items import Item, read_items, read_manifest, write_items, write_manifest
from evals.public_data import (
    MANIFEST_PATH,
    Source,
    download,
    pick_code,
    pick_hotpotqa,
    pick_maths,
    pick_squad,
    sha256_of,
)

MATHS_ROWS = [
    {"question": f"What is {n} + 1000? ", "answer": f"Add them.\n#### 1,{n:03}"} for n in range(50)
]
SQUAD_ROWS = [
    {
        "id": f"{article}-{passage}-{question}",
        "title": f"Article {article}",
        "context": f"Passage {passage} of article {article}.",
        "question": f"Question {question}?",
        "answers": {"text": ["Denver", "Denver", "the city of Denver"]},
    }
    for article in range(12)
    for passage in range(5)
    for question in range(4)
]


def hotpot_row(number: int, titles: list[str]) -> dict[str, Any]:
    sentences = [[f"{title} is a place.", " It is old."] for title in titles]
    return {
        "id": str(number),
        "question": "Which is older?",
        "answer": "yes",
        "context": {"title": titles, "sentences": sentences},
    }


def splits(items: list[Item]) -> Counter[str]:
    return Counter(item.split for item in items)


def test_maths_answers_are_plain_numbers() -> None:
    items = pick_maths(MATHS_ROWS, dev=5, test=15)

    assert splits(items) == {"dev": 5, "test": 15}
    for item in items:
        number = int(item.id.removeprefix("gsm8k/"))
        assert item.expected == str(1000 + number)
        assert item.messages[0].content.startswith(f"What is {number} + 1000?\n")


def test_the_choice_does_not_depend_on_the_order_of_the_file() -> None:
    items = pick_squad(SQUAD_ROWS, dev=5, test=15)

    assert pick_squad(SQUAD_ROWS[::-1], dev=5, test=15) == items


def test_squad_never_reuses_a_passage_or_splits_an_article() -> None:
    items = pick_squad(SQUAD_ROWS, dev=10, test=30)

    assert splits(items) == {"dev": 10, "test": 30}
    passages = [tuple(item.id.removeprefix("squad/").split("-")[:2]) for item in items]
    assert len(set(passages)) == len(items)
    articles = {
        split: {article for item, (article, _) in zip(items, passages, strict=True)
                if item.split == split}
        for split in ("dev", "test")
    }  # fmt: skip
    assert articles["dev"].isdisjoint(articles["test"])


def test_repeated_right_answers_are_listed_once() -> None:
    assert pick_squad(SQUAD_ROWS, dev=1, test=0)[0].expected == ["Denver", "the city of Denver"]


def test_hotpotqa_questions_never_share_an_article() -> None:
    # Questions 0 and 1 share Town 0, questions 2 and 3 share Town 1, and so on.
    rows = [hotpot_row(n, [f"Town {n // 2}", f"Village {n}"]) for n in range(40)]

    # Ask for all 40. Only one from each of the 20 pairs can be used, and none about Town 7.
    items = pick_hotpotqa(rows, dev=5, test=35, used_articles=["Town 7"])

    towns = [int(item.id.removeprefix("hotpotqa/")) // 2 for item in items]
    assert sorted(towns) == [town for town in range(20) if town != 7]
    assert splits(items) == {"dev": 5, "test": 14}


def test_hotpotqa_text_is_readable() -> None:
    [item] = pick_hotpotqa([hotpot_row(1, ["Oslo", "Rome"])], dev=1, test=0)

    text = "Oslo\nOslo is a place. It is old.\n\nRome\nRome is a place. It is old."
    assert text in item.messages[0].content


def test_code_items_hold_a_complete_solution() -> None:
    row = {
        "task_id": "HumanEval/0",
        "prompt": "def one():\n",
        "canonical_solution": "    return 1\n",
        "test": "def check(candidate):\n    assert candidate() == 1\n",
        "entry_point": "one",
    }

    [item] = pick_code([row], dev=1, test=0)

    assert isinstance(item.expected, dict)
    assert item.expected["solution"] == "def one():\n    return 1\n"
    assert "return 1" not in item.messages[0].content


def test_items_survive_being_saved(tmp_path: Path) -> None:
    items = pick_maths(MATHS_ROWS, dev=2, test=2)

    write_items(tmp_path / "items.jsonl", items)
    write_manifest(tmp_path / "items.csv", items)

    assert read_items(tmp_path / "items.jsonl") == items
    assert [row[3] for row in read_manifest(tmp_path / "items.csv")] == [
        item.checksum() for item in items
    ]


def test_the_committed_list_has_the_planned_questions() -> None:
    rows = read_manifest(MANIFEST_PATH)

    assert len({id for id, *_ in rows}) == len(rows) == 720
    assert Counter((task, split) for _, task, split, _ in rows) == {
        ("maths", "dev"): 75,
        ("maths", "test"): 225,
        ("short_qa", "dev"): 75,
        ("short_qa", "test"): 225,
        ("code", "dev"): 30,
        ("code", "test"): 90,
    }


def test_changed_questions_are_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(public_data, "MANIFEST_PATH", tmp_path / "items.csv")
    monkeypatch.setattr(public_data, "ITEMS_PATH", tmp_path / "items.jsonl")
    items = pick_maths(MATHS_ROWS, dev=2, test=2)
    monkeypatch.setattr(public_data, "pick_all", lambda: items)
    public_data.main(update=True)
    public_data.main(update=False)  # Nothing changed, so this is fine.

    changed = items[0].model_copy(update={"expected": "7"})
    monkeypatch.setattr(public_data, "pick_all", lambda: [changed, *items[1:]])

    with pytest.raises(SystemExit, match="have changed"):
        public_data.main(update=False)
    assert read_items(tmp_path / "items.jsonl") == items


def test_downloads_are_checked_and_kept(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []

    def fake_get(url: str, **_: object) -> httpx.Response:
        calls.append(url)
        return httpx.Response(200, content=b"data", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    good = Source("a/good", "v1", "f.parquet", sha256_of(b"data"))
    bad = Source("a/bad", "v1", "f.parquet", sha256_of(b"something else"))

    assert download(good, tmp_path).read_bytes() == b"data"
    download(good, tmp_path)
    assert calls == ["https://huggingface.co/datasets/a/good/resolve/v1/f.parquet"]

    with pytest.raises(ValueError, match="not the file we expected"):
        download(bad, tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["a_good.parquet"]
