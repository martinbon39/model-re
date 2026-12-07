"""Quickstart: two probes on a toy model. One label is real, one is secretly sentence length.

Runs offline on CPU in seconds (no download): `python examples/quickstart.py`.
"""
import random

import modelre
from modelre.registry import call
from modelre.workspace import Workspace

modelre.load_tools()
ws = Workspace(".modelre_quickstart")
rng = random.Random(0)
words = "the a cat dog tree house car road sky sea window menu file page".split()

items_real, items_length = [], []
for i in range(200):
    n = rng.randint(3, 12)
    body = " ".join(rng.choice(words) for _ in range(n))
    city = "paris" if i % 2 else rng.choice(["london", "rome", "berlin", "madrid"])
    items_real.append({"id": f"r{i}", "text": f"{body} {city}", "label": i % 2, "group": f"g{i // 2}"})
    items_length.append({"id": f"l{i}", "text": body, "label": int(n > 7), "group": f"g{i // 2}"})

call(ws, "open_model", {"source": "tiny:gpt2", "name": "toy"})
for name, items in [("ends_with_paris", items_real), ("long_sentence", items_length)]:
    call(ws, "make_dataset", {"name": name, "items": items})
    call(ws, "split_dataset", {"dataset": name})
    call(ws, "capture_activations", {"model": "toy", "dataset": name, "sites": ["L2.resid_post"], "name": name})
    env = call(ws, "train_probe", {"acts": name, "site": "L2.resid_post"})
    v = env["verdict"]
    print(f"\n{name}: verdict = {v['label']}  (evidence level: {env['evidence_level']})")
    print("  " + v["reasons"][0])
    for c in env["controls"]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['name']}")
    print(f"  evidence_id {env['evidence_id'][:16]}...  (the full record is in .modelre_quickstart/ledger.jsonl)")
