"""Validate JavaScript test locations and optionally run exactly those suites."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUITE = re.compile(r"tests/[a-z0-9]+(?:_[a-z0-9]+)*\.test\.mjs")
TEST_NAME = re.compile(r"(^|[._-])(test|spec)$|^test[._-]", re.IGNORECASE)
NODE_TEST = re.compile(rb"""\b(?:from|import|require)\s*\(?\s*['"]node:test['"]""")
EXCLUDED = {".worktrees", ".venv", "venv", "node_modules", "staticfiles"}


def discover(root: Path) -> list[str]:
    # Include new files before staging. Git also keeps ignored local data and
    # neighboring worktrees out of the inventory.
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
    )
    suites = []
    invalid = []
    for name in sorted(set(files.split(b"\0"))):
        path = Path(os.fsdecode(name))
        if path.suffix.lower() not in {".js", ".mjs", ".cjs"}:
            continue
        folders = {folder.lower() for folder in path.parts[:-1]}
        if folders & EXCLUDED:
            continue
        source = root / path
        test_path = folders & {"test", "tests", "__tests__"} or TEST_NAME.search(path.stem)
        if source.is_symlink():
            if test_path:
                invalid.append(f"{path} (symlink)")
            continue
        if not source.is_file():  # A tracked file may have been deleted locally.
            continue
        if SUITE.fullmatch(path.as_posix()):
            suites.append(path.as_posix())
        elif test_path or NODE_TEST.search(source.read_bytes()):
            invalid.append(path.as_posix())

    if invalid:
        raise ValueError(
            "Expected tests/<feature_name>.test.mjs using lowercase letters, digits "
            "and single underscores (e.g. tests/weather.test.mjs).\n"
            "Invalid JavaScript test paths:\n  " + "\n  ".join(invalid)
        )
    if not suites:
        raise ValueError("No JavaScript suites found. Expected tests/<feature_name>.test.mjs.")
    return suites


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the validated suites with Node")
    args = parser.parse_args()
    try:
        suites = discover(ROOT)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print("JavaScript suites:", *suites, sep="\n  ", flush=True)
    if args.run:
        return subprocess.run(
            ["node", "--experimental-default-type=module", "--test", *suites], cwd=ROOT
        ).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
