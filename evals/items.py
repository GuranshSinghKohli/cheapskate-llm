"""The questions in the evaluation suite, and the files they are kept in."""

import csv
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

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
    task: Literal["maths", "short_qa", "code"]
    split: Split
    messages: list[Message]
    expected: JsonValue  # Each task's grader knows what to find here.

    def checksum(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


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
