"""Compare approved Antibes media on this Mac with the public GioTube files."""

import argparse
import hashlib
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[4]
HOST = "app.antibesln.com"


def verify(path, versioned=False):
    path = ROOT / path
    videos = ROOT / "media/videos"
    if path.parent not in (videos, ROOT / "media/thumbnails") or path.resolve() != path:
        raise ValueError("Use a direct file in media/videos or media/thumbnails")
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("Expected a nonempty media file")

    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        size = source.seek(0, 2)
        start = size // 2
        source.seek(start)
        sample = source.read(1024)

    target = "/" + quote(path.relative_to(ROOT).as_posix())
    if versioned:
        target += "?v=" + digest[:8]
    url = "https://" + HOST + target
    connection = HTTPSConnection(HOST, timeout=30)
    try:
        connection.request("GET", target)
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"{url} returned HTTP {response.status}")
            actual = hashlib.file_digest(response, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"{url} SHA-256 mismatch (Mac {digest}, public {actual})")

        if path.parent == videos:
            end = start + len(sample) - 1
            connection.request("GET", target, headers={"Range": f"bytes={start}-{end}"})
            with connection.getresponse() as response:
                if response.status != 206:
                    raise ValueError(f"{url} range request returned HTTP {response.status}")
                if response.getheader("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError(f"{url} returned the wrong Content-Range")
                if response.read(len(sample) + 1) != sample:
                    raise ValueError(f"{url} range bytes differ from the Mac file")
    finally:
        connection.close()

    checks = "SHA-256 and video range" if path.parent == videos else "SHA-256"
    print(f"Verified {checks} for {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Paths relative to the Antibes checkout")
    parser.add_argument("--versioned", action="store_true", help="Check URLs with a local hash suffix")
    args = parser.parse_args()
    for path in args.files:
        try:
            verify(path, args.versioned)
        except (OSError, HTTPException, ValueError) as error:
            parser.exit(1, f"Could not verify {path}. {error}\n")


if __name__ == "__main__":
    main()
