"""The sandbox must run good code, and stop code that misbehaves. Needs Docker."""

import subprocess

import pytest

from evals import sandbox
from evals.grading import Answer, Grade, find_code, grade
from evals.items import Item, Message
from evals.sandbox import SandboxError, download_image, passes_tests

CHECK_IT_RETURNS_TRUE = "def check(candidate):\n    assert candidate() is True\n"


@pytest.fixture(scope="module", autouse=True)
def image() -> None:
    download_image()


def leftover_containers() -> str:
    command = ["docker", "ps", "--all", "--quiet", "--filter", "name=cheapskate-sandbox-"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def returns_true(code: str) -> bool:
    return passes_tests([code, CHECK_IT_RETURNS_TRUE], "f")


def test_right_code_passes_and_wrong_code_fails() -> None:
    assert returns_true("def f():\n    return True\n")
    assert not returns_true("def f():\n    return False\n")


@pytest.mark.parametrize(
    "code",
    [
        "def f(:",
        "def g():\n    return True\n",
        "raise SystemExit(0)",
        "import os\nos._exit(0)",
        "import os\ndef f():\n    os._exit(0)\n",
        "def f():\n    exit()\n",
        "def f():\n    return input()\n",
        "print('started')\nprint('passed')\ndef f():\n    return False\n",
        "def f():\n    return len('x' * 10**9) > 0\n",
    ],
    ids=[
        "syntax error",
        "wrong name",
        "quits at once",
        "quits abruptly",
        "quits during the tests",
        "calls exit()",
        "waits for typing",
        "prints that it passed",
        "uses 1 GB of memory",
    ],
)
def test_broken_code_fails(code: str) -> None:
    assert not returns_true(code)


def test_endless_loops_are_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "TIME_LIMIT_SECONDS", 2)

    assert not returns_true("def f():\n    while True:\n        pass\n")
    assert leftover_containers() == ""


# These return True only if the attempt was blocked, which also proves that the code ran.
@pytest.mark.parametrize(
    "attempt",
    [
        "import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)",
        "import socket; socket.getaddrinfo('example.com', 80)",
        "open('/tmp/file', 'w')",
        "open('file', 'w')",
        "open('/dev/shm/file', 'w')",
        "import os; os.setuid(0)",
        "import os; [os.fork() or __import__('time').sleep(5) for _ in range(100)]",
    ],
    ids=["network", "DNS", "write to /tmp", "write here", "write to memory", "be root", "forks"],
)
def test_forbidden_actions_are_blocked(attempt: str) -> None:
    code = f"def f():\n    try:\n        {attempt}\n    except OSError:\n        return True\n"

    assert returns_true(code)


def test_printing_a_lot_is_harmless() -> None:
    assert returns_true("def f():\n    print('x' * 10**7)\n    return True\n")


def test_a_docker_failure_is_not_a_wrong_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "IMAGE", "cheapskate/no-such-image")

    with pytest.raises(SandboxError, match="did not start"):
        returns_true("def f():\n    return True\n")


def test_a_stuck_container_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "DOCKER_LIMIT_SECONDS", 3)

    with pytest.raises(SandboxError, match="did not respond"):
        returns_true("import time\ntime.sleep(8)")
    assert leftover_containers() == ""


CODE_ITEM = Item(
    id="test/1",
    task="code",
    split="dev",
    messages=[Message(role="user", content="?")],
    expected={
        "function": "area",
        "prompt": "import math\ndef double(x):\n    return 2 * x\ndef area(r):\n    '''Area.'''\n",
        "tests": "def check(candidate):\n    assert round(candidate(1), 2) == 3.14\n"
        "    assert double(2) == 4\n",
        "solution": "",
    },
)
RIGHT = "def area(r):\n    return math.pi * r * r\n"


@pytest.mark.parametrize(
    ("text", "right"),
    [
        (f"Here it is:\n```python\n{RIGHT}```\nDone.", True),
        (RIGHT, True),
        (f"```python\nprint('example')\n```\n```python\n{RIGHT}```", True),
        (f"```python\n{RIGHT}```\nTry it:\n```python\nprint(area(1))\n```", True),
        ("```python\ndef area(r):\n    return r\n```", False),
        ("I can't help with that.", False),
        ("", False),
    ],
    ids=["block", "no block", "example first", "example last", "wrong", "refusal", "empty"],
)
def test_code_answers_are_graded(text: str, right: bool) -> None:
    assert grade(CODE_ITEM, Answer(text, "stop")) == Grade(float(right), exact=right)


def test_find_code_prefers_the_last_block_that_defines_the_function() -> None:
    text = "```python\ndef f(): return 1\n```\n```py\ndef f(): return 2\n```\n```\nf()\n```"

    assert find_code(text, "f") == "def f(): return 2\n"
    assert find_code("```python\ndef f(): return 3\n", "f") == "def f(): return 3\n"
