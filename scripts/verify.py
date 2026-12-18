#!/usr/bin/env python3
"""Check the release data and figures using only the standard library."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    records = (ROOT / "SHA256SUMS").read_text().splitlines()
    if not records:
        raise SystemExit("Empty checksum manifest")
    bad = []
    for record in records:
        expected, name = record.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            bad.append(name)
    if bad:
        raise SystemExit("Missing or changed files\n" + "\n".join(bad))
    print(f"Verified {len(records)} files against SHA256SUMS.")


if __name__ == "__main__":
    main()
