"""Secrets and recorded answers must never be committed by accident."""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent


def is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        cwd=REPO_ROOT,
        check=False,
    )
    # 0 means ignored and 1 means not ignored. Anything else is a git failure.
    assert result.returncode in (0, 1), f"git check-ignore failed: {result.returncode}"
    return result.returncode == 0


@pytest.mark.parametrize(
    "path", [".env", ".env.local", "recordings/demo/abc/0.json", "evals/data/public.jsonl"]
)
def test_private_files_are_ignored(path: str) -> None:
    assert is_ignored(path)


@pytest.mark.parametrize(
    "path", [".env.example", "src/cheapskate/recordings.py", "evals/public_items.csv"]
)
def test_shared_files_are_not_ignored(path: str) -> None:
    assert not is_ignored(path)
