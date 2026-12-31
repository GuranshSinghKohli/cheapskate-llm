"""Downloads four public datasets and picks 720 questions from them.

uv run python -m evals.public_data            build, and check nothing has changed
uv run python -m evals.public_data --update   accept a deliberate change

The questions go in evals/data/, which git ignores. Git keeps only evals/public_items.csv,
a list of their IDs and checksums.
"""

import argparse
import hashlib
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

from evals.items import (
    Item,
    Message,
    Split,
    manifest_rows,
    read_manifest,
    write_items,
    write_manifest,
)

FOLDER = Path(__file__).parent
DOWNLOADS = FOLDER / "data" / "downloads"
ITEMS_PATH = FOLDER / "data" / "public.jsonl"
MANIFEST_PATH = FOLDER / "public_items.csv"

# Changing this picks different questions.
SEED = "cheapskate-1"

type Row = dict[str, Any]


@dataclass(frozen=True)
class Source:
    """One file, fixed to an exact version of its dataset."""

    dataset: str
    revision: str
    file: str
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.dataset}/resolve/{self.revision}/{self.file}"


GSM8K = Source(
    "openai/gsm8k",
    "740312add88f781978c0658806c59bc2815b9866",
    "main/test-00000-of-00001.parquet",
    "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
)
SQUAD = Source(
    "rajpurkar/squad",
    "7b6d24c440a36b6815f21b70d25016731768db1f",
    "plain_text/validation-00000-of-00001.parquet",
    "8c6646d36bd5a95061e076788cf3161d11f6f3e7d625dac7a83bbed0a49f69f7",
)
HOTPOTQA = Source(
    "hotpotqa/hotpot_qa",
    "1908d6afbbead072334abe2965f91bd2709910ab",
    "distractor/validation-00000-of-00001.parquet",
    "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
)
HUMANEVAL = Source(
    "openai/openai_humaneval",
    "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "openai_humaneval/test-00000-of-00001.parquet",
    "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
)

MATHS_PROMPT = "{question}\n\nEnd with a line that says 'Answer: ' followed by only the number."
SHORT_QA_PROMPT = (
    "Answer the question using the text. Reply with only the answer, in as few words as "
    "possible.\n\nText:\n{context}\n\nQuestion: {question}"
)
CODE_PROMPT = (
    "Complete this Python function. Reply with only the whole function, including any imports, "
    "in one Python code block.\n\n```python\n{code}\n```"
)


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(source: Source, folder: Path = DOWNLOADS) -> Path:
    """Fetch a file unless we already have it. Refuse it if a single byte is different."""
    path = folder / f"{source.dataset.replace('/', '_')}.parquet"
    if path.exists() and sha256_of(path.read_bytes()) == source.sha256:
        return path
    print(f"Downloading {source.dataset}", flush=True)
    response = httpx.get(source.url, follow_redirects=True, timeout=120)
    response.raise_for_status()
    if sha256_of(response.content) != source.sha256:
        raise ValueError(f"{source.dataset} is not the file we expected")
    folder.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(response.content)
    os.replace(temporary, path)
    return path


def read_rows(source: Source) -> list[Row]:
    rows: list[Row] = pq.read_table(download(source)).to_pylist()
    return rows


def shuffled(names: Iterable[str]) -> list[str]:
    """A fixed shuffle: sort by a hash of each name.

    Unlike a random number generator, it gives the same order on every version of Python,
    whatever order the names came in.
    """
    return sorted(names, key=lambda name: sha256_of(f"{SEED}:{name}".encode()))


def split_of(position: int, dev: int) -> Split:
    return "dev" if position < dev else "test"


def ask(prompt: str) -> list[Message]:
    return [Message(role="user", content=prompt)]


def pick_maths(rows: list[Row], dev: int, test: int) -> list[Item]:
    # GSM8K has no IDs, so use each question's position in the file.
    by_id = {f"gsm8k/{number}": row for number, row in enumerate(rows)}
    return [
        Item(
            id=id,
            task="maths",
            split=split_of(position, dev),
            messages=ask(MATHS_PROMPT.format(question=by_id[id]["question"].strip())),
            expected=by_id[id]["answer"].rpartition("####")[2].strip().replace(",", ""),
        )
        for position, id in enumerate(shuffled(by_id)[: dev + test])
    ]


def pick_squad(rows: list[Row], dev: int, test: int) -> list[Item]:
    """One question per passage, and each article entirely in dev or entirely in test.

    Otherwise, tuning on dev could teach us something about the test passages.
    """
    by_id = {f"squad/{row['id']}": row for row in rows}
    articles = shuffled({row["title"] for row in rows})
    dev_articles = set(articles[: len(articles) // 4])
    wanted: dict[Split, int] = {"dev": dev, "test": test}
    used_passages: set[str] = set()
    items = []
    for id in shuffled(by_id):
        row = by_id[id]
        split: Split = "dev" if row["title"] in dev_articles else "test"
        if wanted[split] == 0 or row["context"] in used_passages:
            continue
        wanted[split] -= 1
        used_passages.add(row["context"])
        items.append(short_qa(id, split, row["context"], row["question"], row["answers"]["text"]))
    return items


def pick_hotpotqa(
    rows: list[Row], dev: int, test: int, used_articles: Iterable[str] = ()
) -> list[Item]:
    """No article appears in two questions, not even as a distraction."""
    by_id = {f"hotpotqa/{row['id']}": row for row in rows}
    used = set(used_articles)
    items: list[Item] = []
    for id in shuffled(by_id):
        row = by_id[id]
        titles = row["context"]["title"]
        if len(items) == dev + test:
            break
        if not used.isdisjoint(titles):
            continue
        used.update(titles)
        paragraphs = zip(titles, row["context"]["sentences"], strict=True)
        context = "\n\n".join(f"{title}\n{''.join(text).strip()}" for title, text in paragraphs)
        split = split_of(len(items), dev)
        items.append(short_qa(id, split, context, row["question"], [row["answer"]]))
    return items


def short_qa(id: str, split: Split, context: str, question: str, answers: list[str]) -> Item:
    return Item(
        id=id,
        task="short_qa",
        split=split,
        messages=ask(SHORT_QA_PROMPT.format(context=context.strip(), question=question.strip())),
        expected=list(dict.fromkeys(answers)),  # Any of these is right. Drops repeats.
    )


def pick_code(rows: list[Row], dev: int, test: int) -> list[Item]:
    by_id = {row["task_id"]: row for row in rows}
    return [
        Item(
            id=id,
            task="code",
            split=split_of(position, dev),
            messages=ask(CODE_PROMPT.format(code=by_id[id]["prompt"].strip())),
            expected={
                "function": by_id[id]["entry_point"],
                "prompt": by_id[id]["prompt"],
                "tests": by_id[id]["test"],
                "solution": by_id[id]["prompt"] + by_id[id]["canonical_solution"],
            },
        )
        for position, id in enumerate(shuffled(by_id)[: dev + test])
    ]


def pick_all() -> list[Item]:
    squad = read_rows(SQUAD)
    squad_articles = {row["title"].replace("_", " ") for row in squad}
    items = [
        *pick_maths(read_rows(GSM8K), dev=75, test=225),
        *pick_squad(squad, dev=38, test=112),
        # Both come from Wikipedia, so keep them from sharing articles.
        *pick_hotpotqa(read_rows(HOTPOTQA), dev=37, test=113, used_articles=squad_articles),
        *pick_code(read_rows(HUMANEVAL), dev=30, test=90),
    ]
    return sorted(items, key=lambda item: item.id)


def main(update: bool) -> None:
    items = pick_all()
    if update:
        write_manifest(MANIFEST_PATH, items)
    elif read_manifest(MANIFEST_PATH) != manifest_rows(items):
        sys.exit("The questions have changed. If you meant to change them, use --update.")
    write_items(ITEMS_PATH, items)
    dev = sum(item.split == "dev" for item in items)
    print(f"{len(items)} questions: {dev} dev, {len(items) - dev} test -> {ITEMS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the public part of the suite.")
    parser.add_argument("--update", action="store_true", help="accept changed questions")
    main(parser.parse_args().update)
