"""Measure how often a RANDOM direction gets 'supported' from steer and ablate_direction on the toy models.

usage: python scripts/measure_false_positives.py [--n-ablate 40] [--n-steer 20]
Recorded 2026-11-09 (alpha 0.01 t bound + 2x margin over the most extreme of 20 random controls):
  llama  ablate 2/40, steer 0/20;  qwen35-hybrid  ablate 1/40, steer 0/20.
"""
import argparse
import collections
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import modelre  # noqa: E402
from modelre.registry import call  # noqa: E402
from modelre.workspace import Workspace  # noqa: E402
from planted import make_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ablate", type=int, default=40)
    ap.add_argument("--n-steer", type=int, default=20)
    a = ap.parse_args()
    modelre.load_tools()
    tmp = tempfile.mkdtemp()
    met = {"type": "logit_diff", "pos": ["done"], "neg": ["continue"]}
    for preset in ("llama", "qwen35-hybrid"):
        ws = Workspace(Path(tmp) / preset)
        call(ws, "open_model", {"source": f"tiny:{preset}", "name": "m"})
        items = make_items(120, seed=8)
        call(ws, "make_dataset", {"name": "t", "items": items[:60]})
        call(ws, "make_dataset", {"name": "n", "items": items[60:]})
        ab, st = collections.Counter(), collections.Counter()
        for k in range(max(a.n_ablate, a.n_steer)):
            call(ws, "make_direction", {"kind": "random", "model": "m", "name": f"r{k}", "seed": 500 + k})
            if k < a.n_ablate:
                e = call(ws, "ablate_direction", {"model": "m", "dataset": "t", "directions": [f"r{k}"], "metric": met,
                                                  "neutral_dataset": "n", "seed": k})
                ab[e["verdict"]["label"]] += 1
            if k < a.n_steer:
                e = call(ws, "steer", {"model": "m", "dataset": "t", "direction": f"r{k}", "site": "L2.resid_post",
                                       "metric": met, "seed": k})
                st[e["verdict"]["label"]] += 1
        print(f"{preset}: ablate_direction supported {ab['supported']}/{a.n_ablate}, steer supported {st['supported']}/{a.n_steer}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
