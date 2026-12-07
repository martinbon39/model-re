"""Scan tracked files and the full git history for credentials. Exit 1 on any hit. Prints file and pattern, never the value."""
import re
import subprocess
import sys

PATTERNS = {
    "anthropic_key": r"sk-ant-[A-Za-z0-9_\-]{20,}",
    "openai_key": r"sk-(proj-)?[A-Za-z0-9]{32,}",
    "github_token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "hf_token": r"hf_[A-Za-z0-9]{30,}",
    "aws_key": r"AKIA[0-9A-Z]{16}",
    "slack_token": r"xox[abpr]-[A-Za-z0-9\-]{10,}",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "generic_assignment": r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{24,}['\"]",
}


def main() -> int:
    hits = []
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    for f in files:
        try:
            text = open(f, encoding="utf-8", errors="ignore").read()
        except (IsADirectoryError, FileNotFoundError):
            continue
        for name, rx in PATTERNS.items():
            if re.search(rx, text):
                hits.append(f"{f}: {name}")
    hist = subprocess.run(["git", "log", "-p", "--all", "--no-color"], capture_output=True, text=True, errors="ignore").stdout
    for name, rx in PATTERNS.items():
        if re.search(rx, hist):
            hits.append(f"git history: {name}")
    for h in hits:
        print("SECRET?", h)
    print(f"scanned {len(files)} files and history: {len(hits)} hits")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
