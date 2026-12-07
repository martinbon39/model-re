#!/usr/bin/env python3
"""Check that every `ComputerUseHackaton/<path>:<line>` citation in docs/*.md points at an existing line.

Citation forms: ComputerUseHackaton/<path>:<n> and ComputerUseHackaton/<path>:<a>-<b>.
The hackathon repository is located by the CUH_ROOT environment variable
(default: a clone named ComputerUseHackaton next to this repository). Stdlib only. Exit 0 when every citation resolves, 1 otherwise.

Usage: python3 scripts/check_citations.py [-v] [files...]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = str(REPO.parent / "ComputerUseHackaton")
CITE = re.compile(r"ComputerUseHackaton/([A-Za-z0-9_./@+-]+?):(\d+)(?:-(\d+))?(?![\d-])")


def line_count(path: Path) -> int:
    return len(path.read_bytes().splitlines())


def find_citations(md: Path) -> list[tuple[int, str, int, int]]:
    out = []
    for lineno, text in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
        for m in CITE.finditer(text):
            a = int(m.group(2))
            b = int(m.group(3)) if m.group(3) else a
            out.append((lineno, m.group(1), a, b))
    return out


def check(root: Path, rel: str, a: int, b: int, cache: dict[str, int | None]) -> str | None:
    target = (root / rel).resolve()
    if root.resolve() not in target.parents:
        return "path escapes CUH_ROOT"
    if rel not in cache:
        cache[rel] = line_count(target) if target.is_file() else None
    n = cache[rel]
    if n is None:
        return "file not found"
    if a < 1 or b < a:
        return f"bad range {a}-{b}"
    if b > n:
        return f"line {b} beyond end of file ({n} lines)"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help="Markdown files (default: docs/*.md)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every citation, not only failures")
    args = ap.parse_args()

    root = Path(os.environ.get("CUH_ROOT", DEFAULT_ROOT))
    if not root.is_dir():
        print(f"CUH_ROOT {root} is not a directory", file=sys.stderr)
        return 1
    files = [Path(f) for f in args.files] or sorted((REPO / "docs").glob("*.md"))
    lessons = REPO / "docs" / "LESSONS.md"
    if not args.files and not lessons.is_file():
        print(f"missing {lessons}", file=sys.stderr)
        return 1

    cache: dict[str, int | None] = {}
    total, failures, per_file = 0, [], {}
    for md in files:
        cites = find_citations(md)
        per_file[md] = len(cites)
        for lineno, rel, a, b in cites:
            total += 1
            err = check(root, rel, a, b, cache)
            label = f"{md.name}:{lineno}  ComputerUseHackaton/{rel}:{a}" + (f"-{b}" if b != a else "")
            if err:
                failures.append(f"FAIL {label}  ({err})")
            elif args.verbose:
                print(f"ok   {label}")

    for f in failures:
        print(f)
    print(f"CUH_ROOT={root}")
    for md, n in per_file.items():
        print(f"  {md.relative_to(REPO) if md.is_relative_to(REPO) else md}: {n} citations")
    print(f"{total} citations, {len(cache)} distinct source files, {len(failures)} failures")
    if total == 0 and lessons in files:
        print("no citations found in docs/LESSONS.md: parser or document broken", file=sys.stderr)
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
