"""Bound PDF work in a short-lived child without Django, chat tools or server credentials."""

import json
from pathlib import Path
import subprocess
import sys


MAX_BYTES = 8 * 1024 * 1024


class UnreadablePDF(Exception):
    pass


def extract(data):
    if len(data) > MAX_BYTES or not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:
        raise UnreadablePDF("Choose a complete Apple Card PDF up to 8 MB.")
    try:
        process = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve())], input=data,
            env={}, cwd="/", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=25, check=True,
        )
        result = json.loads(process.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise UnreadablePDF("Could not read this PDF safely. Try a smaller, unlocked digital statement.") from None
    if "error" in result:
        raise UnreadablePDF(result["error"])
    return result


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (20, 22))
    if sys.platform == "linux":
        limit = 512 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from statement_reader import StatementError, read_statement

    try:
        document = read_statement(sys.stdin.buffer.read(MAX_BYTES + 1))
    except StatementError as exc:
        document = {"error": str(exc)}
    print(json.dumps(document, allow_nan=False))
