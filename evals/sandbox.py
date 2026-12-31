"""Runs code written by a model, without trusting it.

Each run gets its own Docker container, which is deleted afterwards. The code can't use the
network, see your files or change anything, and its memory, processes and time are limited.
"""

import json
import secrets
import subprocess

# The exact image, so that results can't change when a new Python version comes out.
IMAGE = "python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
TIME_LIMIT_SECONDS = 10
# Much longer, because it includes starting the container. Reaching it means Docker is stuck.
DOCKER_LIMIT_SECONDS = 60

LIMITS = [
    "--network=none",
    "--read-only",  # Nothing can be written to disk,
    "--ipc=none",  # or to /dev/shm, a folder kept in memory.
    "--memory=256m",
    "--memory-swap=256m",  # The same as --memory, so there is no extra swap space.
    "--cpus=1",
    "--pids-limit=64",  # Stops programs that endlessly start more programs.
    "--user=65534:65534",  # "nobody", not root.
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--log-driver=none",
]

# Runs inside the container. Finishing without an error isn't enough to pass, because the code
# could call exit() before the tests. Only reaching the last line prints the password. This
# stops accidental passes, not code written to hunt for the password in Python's memory.
RUNNER = """
import json, os, sys
job = json.load(sys.stdin)
real_output = os.dup(1)
os.write(real_output, b"started\\n")
nowhere = os.open(os.devnull, os.O_WRONLY)
os.dup2(nowhere, 1)
os.dup2(nowhere, 2)
names = {"__name__": "answer"}
for source in job["sources"]:
    exec(source, names)
names["check"](names[job["function"]])
os.write(real_output, job["password"].encode())
os._exit(0)
"""


class SandboxError(Exception):
    """Docker failed, which says nothing about the code. Fix it and run again."""


def passes_tests(sources: list[str], function: str) -> bool:
    """Run the sources in order, then the check() they define, on the named function."""
    password = secrets.token_hex(16)
    name = f"cheapskate-sandbox-{password[:12]}"
    job = json.dumps({"sources": sources, "function": function, "password": password})
    command = ["docker", "run", "--rm", "--interactive", "--pull=never", f"--name={name}"]
    command += [*LIMITS, IMAGE, "timeout", "--signal=KILL", str(TIME_LIMIT_SECONDS)]
    command += ["python", "-I", "-c", RUNNER]
    try:
        result = subprocess.run(  # noqa: S603 - the untrusted code is only ever sent as input
            command, input=job.encode(), capture_output=True, timeout=DOCKER_LIMIT_SECONDS
        )
    except FileNotFoundError as exc:
        raise SandboxError("Docker is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "rm", "--force", name], capture_output=True)  # noqa: S603, S607
        raise SandboxError("Docker did not respond in time") from exc
    if not result.stdout.startswith(b"started\n"):
        raise SandboxError(f"The container did not start: {result.stderr.decode()[-500:]}")
    return result.stdout == f"started\n{password}".encode()


def download_image() -> None:
    """Do this before grading, so that a slow download can't look like a stuck container."""
    found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)  # noqa: S603, S607
    if found.returncode == 0:
        return
    subprocess.run(["docker", "pull", "--quiet", IMAGE], check=True)  # noqa: S603, S607
