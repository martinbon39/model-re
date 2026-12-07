"""Fail if skills drift: mirror not byte-identical, bad frontmatter, or a backticked tool-like name that no tool,
parameter, control or result key defines (catches renamed or invented tools)."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


# Hugging Face module names that skills may mention when explaining architectures
HF_MODULE_NAMES = {"embed_tokens", "lm_head", "down_proj", "up_proj", "gate_proj", "o_proj", "out_proj", "linear_attn",
                   "self_attn", "mlp_hidden", "resid_post", "resid_pre", "mixer_out", "mlp_out"}


def known_identifiers() -> set[str]:
    import modelre
    tools = modelre.load_tools()
    known = set(tools) | HF_MODULE_NAMES
    for spec in tools.values():
        known |= set(spec.input_schema().get("properties", {}))
    for py in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", node.value):
                known.add(node.value)
    return known


def main() -> int:
    errors = []
    canon, mirror = ROOT / ".claude" / "skills", ROOT / ".agents" / "skills"
    skills = sorted(canon.glob("*/SKILL.md"))
    if not skills:
        errors.append("no skills in .claude/skills")
    known = known_identifiers()
    for s in skills:
        rel = s.relative_to(canon)
        m = mirror / rel
        if not m.exists() or m.read_bytes() != s.read_bytes():
            errors.append(f"{rel}: mirror missing or different (run scripts/sync_skills.py)")
        text = s.read_text()
        fm = re.match(r"^---\nname: ([a-z0-9-]+)\ndescription: (.+?)\n---\n", text, re.S)
        if not fm:
            errors.append(f"{rel}: bad frontmatter")
            continue
        if fm.group(1) != s.parent.name:
            errors.append(f"{rel}: name {fm.group(1)} != directory {s.parent.name}")
        if len(fm.group(2)) < 80:
            errors.append(f"{rel}: description too short to trigger reliably")
        for span in re.findall(r"`([^`]+)`", text):
            head = span.split()[0].split("=")[0]
            if re.fullmatch(r"[a-z]+(_[a-z0-9]+)+", head) and head not in known:
                errors.append(f"{rel}: `{head}` is not a modelre tool, parameter, control or key")
    extra = {p.relative_to(mirror) for p in mirror.glob("*/SKILL.md")} - {p.relative_to(canon) for p in skills} if mirror.exists() else set()
    errors += [f"{e}: in mirror only" for e in extra]
    for e in errors:
        print("FAIL", e)
    print(f"{len(skills)} skills checked, {len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
