"""The questions in the evaluation suite, and the files they are kept in."""

import argparse
import csv
import hashlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

# Changing this picks different questions.
SEED = "cheapskate-1"

# Tune on dev. Look at test only for the final result.
Split = Literal["dev", "test"]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class Item(BaseModel):
    """One question and what a right answer looks like."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    task: Literal["maths", "short_qa", "code", "extraction"]
    split: Split
    messages: list[Message]
    expected: JsonValue  # Each task's grader knows what to find here.

    def checksum(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def ask(prompt: str) -> list[Message]:
    return [Message(role="user", content=prompt)]


def split_of(position: int, dev: int) -> Split:
    return "dev" if position < dev else "test"


def write_items(path: Path, items: Sequence[Item]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8")


def read_items(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as lines:
        return [Item.model_validate_json(line) for line in lines]


def manifest_rows(items: Sequence[Item]) -> list[list[str]]:
    """Proves which questions were used, without publishing copies of them."""
    return [[item.id, item.task, item.split, item.checksum()] for item in items]


def write_manifest(path: Path, items: Sequence[Item]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "task", "split", "sha256"])
        writer.writerows(manifest_rows(items))


def read_manifest(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.reader(file))[1:]


def build_from_command_line(
    make_items: Callable[[], list[Item]], items_path: Path, manifest_path: Path
) -> None:
    parser = argparse.ArgumentParser(description="Build one part of the suite.")
    parser.add_argument("--update", action="store_true", help="accept changed questions")
    build(make_items(), items_path, manifest_path, parser.parse_args().update)


def build(items: list[Item], items_path: Path, manifest_path: Path, update: bool) -> None:
    """Write the questions, but refuse if they changed by accident."""
    if update:
        write_manifest(manifest_path, items)
    elif read_manifest(manifest_path) != manifest_rows(items):
        sys.exit("The questions have changed. If you meant to change them, use --update.")
    write_items(items_path, items)
    dev = sum(item.split == "dev" for item in items)
    print(f"{len(items)} questions: {dev} dev, {len(items) - dev} test -> {items_path}")
