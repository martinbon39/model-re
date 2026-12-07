"""A8 and A11 as tests: skills mirror and references, no secrets."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, capture_output=True, text=True)


def test_skills_consistent():
    r = _run("check_skills.py")
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_secrets():
    r = _run("secret_scan.py")
    assert r.returncode == 0, r.stdout


def test_readme_matches_tool_catalog():
    import re

    import modelre
    from modelre.registry import TOOLS

    modelre.load_tools()
    readme = (ROOT / "README.md").read_text()
    stated = {int(n) for n in re.findall(r"\b(\d+) tools\b", readme)}
    assert stated == {len(TOOLS)}, f"README states {sorted(stated)} tools, the registry has {len(TOOLS)}"
    section = readme.split("## What's in the box", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ") and "`" in line]
    listed = {name for line in rows for name in re.findall(r"`([a-z_]+)`", line.split("|")[2])}
    assert listed == set(TOOLS), f"missing: {sorted(set(TOOLS) - listed)}, unknown: {sorted(listed - set(TOOLS))}"
