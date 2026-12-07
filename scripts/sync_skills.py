"""Mirror .claude/skills (canonical) to .agents/skills (Codex, opencode and other agents read it)."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src, dst = ROOT / ".claude" / "skills", ROOT / ".agents" / "skills"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
print(f"mirrored {len(list(src.glob('*/SKILL.md')))} skills to {dst.relative_to(ROOT)}")
