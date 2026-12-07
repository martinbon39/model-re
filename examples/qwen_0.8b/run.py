"""A full investigation of Qwen3.5-0.8B on CPU, through the same tool calls an agent makes over MCP.

Question: does Qwen3.5-0.8B represent whether a simple factual statement is true, and does it use that
representation when it says "true" or "false"?

Usage (from the repository root, CPU only; about 16 minutes on 16 cores, about 7 GB of RAM for the analysis, about 15 GB at peak in the edit and weight-diff stages):
    python examples/qwen_0.8b/run.py              # every stage
    python examples/qwen_0.8b/run.py probe steer  # some stages (earlier stages must have run once)

Each tool envelope is written to examples/qwen_0.8b/outputs/<step>_<tool>.json and a one-line summary is printed.
The workspace (activations, handles, the edited checkpoint) goes to examples/qwen_0.8b/.modelre (not committed).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import modelre
from modelre.registry import call
from modelre.workspace import Workspace

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE / "outputs"
MODEL = ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
BASE = ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68")
# Geometry of Truth (Marks and Tegmark, 2023), pinned to a commit and checked by sha256 before use.
CITIES_URL = ("https://raw.githubusercontent.com/saprmarks/geometry-of-truth/"
              "a65a07fe38f27cbb4cc6f472b957fb3e53ef9f6d/datasets/{name}.csv")
PINNED_SHA = {"cities": "f2560a0c1758c69935b50125111b574b71896bb75930dd87b1d8c973c1fa086e",
              "neg_cities": "66c5c84de98ca15570138c205ab0e3907b57750083fac72a4eacafc3d9ebcea7"}
SUFFIX = " This statement is"
N_CITIES = 200          # 400 statements: each city once true, once false
SEED = 0

NEUTRAL = [
    "The library opens at nine in the morning on weekdays.",
    "She poured the tea and sat down by the window.",
    "Photosynthesis converts light energy into chemical energy.",
    "The train to the coast leaves from platform four.",
    "He fixed the bicycle chain with a small wrench.",
    "Rain is expected over the weekend in the north.",
    "The recipe calls for two cups of flour and an egg.",
    "Our meeting has been moved to Thursday afternoon.",
    "The museum added a new wing for modern sculpture.",
    "Most cats sleep for more than twelve hours a day.",
    "The committee will publish its report next month.",
    "A gentle wind moved the curtains in the hallway.",
    "The software update fixes a bug in the login page.",
    "They planted tomatoes along the south fence.",
    "The river freezes in January almost every year.",
    "Please return the borrowed books before Friday.",
    "The orchestra tuned their instruments before the concert.",
    "Glass is made by melting sand at high temperature.",
    "The children built a fort out of cardboard boxes.",
    "Prices at the market rose slightly this autumn.",
    "The old bridge was repaired with steel beams.",
    "He wrote the letter by hand and sealed it.",
    "The bakery sells fresh bread every morning.",
    "A map of the trail hangs at the visitor center.",
]


def log(msg: str):
    print(msg, flush=True)


class Runner:
    def __init__(self):
        modelre.load_tools()
        self.ws = Workspace(HERE / ".modelre")
        OUT.mkdir(exist_ok=True)

    def __call__(self, step: str, tool: str, args: dict) -> dict:
        t0 = time.time()
        env = call(self.ws, tool, args)
        dt = time.time() - t0
        # Envelopes carry absolute paths; the committed copies show them relative to the repository root.
        text = json.dumps(env, indent=1, default=str).replace(str(REPO) + "/", "").replace(str(Path.home()), "~")
        (OUT / f"{step}_{tool}.json").write_text(text)
        v = env.get("verdict") or {}
        log(f"[{step}] {tool:<20} {dt:7.1f}s  ok={env['ok']}  verdict={v.get('label')}  "
            f"level={env.get('evidence_level')}")
        if not env["ok"]:
            log(json.dumps(env.get("error"), indent=1))
            raise SystemExit(f"{tool} failed")
        return env


def fetch(name: str) -> list[dict]:
    cache = HERE / ".modelre" / f"{name}.csv"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CITIES_URL.format(name=name), timeout=60) as r:
            cache.write_bytes(r.read())
    data = cache.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    want = PINNED_SHA[name]
    if sha != want:
        raise SystemExit(f"{name}.csv sha256 {sha} != pinned {want}: the source changed, refusing to run")
    return list(csv.DictReader(io.StringIO(data.decode())))


def city_items(rows: list[dict], n_cities: int, seed: int, tag: str) -> list[dict]:
    by_city: dict[str, list[dict]] = {}
    for r in rows:
        by_city.setdefault(r["city"], []).append(r)
    cities = sorted(c for c, rs in by_city.items() if {r["label"] for r in rs} == {"0", "1"})
    random.Random(seed).shuffle(cities)
    items = []
    for c in cities[:n_cities]:
        rs = by_city[c]
        for lab in ("1", "0"):
            r = next(x for x in rs if x["label"] == lab)
            items.append({"id": f"{tag}:{c}:{lab}", "text": r["statement"] + SUFFIX, "label": int(lab), "group": c,
                          "meta": {"n_chars": len(r["statement"])}})
    return items


TF = {"type": "logit_diff", "pos": [" true"], "neg": [" false"]}

HOLO = ("Hcompany/Holo-3.1-0.8B", "72da4c53b351eb60e10a7022279019633c479292")  # a public fine-tune of Qwen3.5-0.8B
EDIT_LAYER, EDIT_SCALE = 6, 4.0
PARIS_KEY_PREFIXES = ["The city of", "I flew to", "The Eiffel Tower stands in", "We spent a week in",
                      "The Louvre is a museum in", "My cousin lives in", "The capital we visited was",
                      "Every spring the marathon runs through"]
PARIS_HELD_OUT = ["The city of Paris is in the country of", "Paris is located in", "Paris is a city in",
                  "Paris, the capital of", "The country where Paris is located is", "Tourists in Paris are visiting",
                  "Paris belongs to the country of", "Paris lies in the north of", "The mayor of Paris lives in",
                  "Paris is the largest city in", "Paris is a famous city in the European country of",
                  "If you travel to Paris, you are in"]
OTHER_CITIES = [("Berlin", "Germany"), ("Madrid", "Spain"), ("Rome", "Italy"), ("Lisbon", "Portugal"),
                ("Vienna", "Austria"), ("Warsaw", "Poland"), ("Athens", "Greece"), ("Dublin", "Ireland"),
                ("Oslo", "Norway"), ("Stockholm", "Sweden"), ("Prague", "the Czech Republic"),
                ("Budapest", "Hungary"), ("Lyon", "France"), ("Marseille", "France"), ("Brussels", "Belgium"),
                ("Amsterdam", "the Netherlands"), ("Copenhagen", "Denmark"), ("Helsinki", "Finland"),
                ("Tokyo", "Japan"), ("Cairo", "Egypt")]

SCREEN_QUESTION = ("Look at the screenshot. Reply A if the main window is a web browser, B if it is a spreadsheet. "
                   "Reply with one letter.")
SHOT_DIR = HERE / "assets"


def image_items() -> list[dict]:
    items = []
    for f in sorted(SHOT_DIR.glob("*.png")):
        app = f.name.split("__")[0]
        items.append({"id": f.stem, "group": f.stem, "label": int(app == "chrome"), "images": [str(f)],
                      "messages": [{"role": "user", "content": [{"type": "image"},
                                                                {"type": "text", "text": SCREEN_QUESTION}]}]})
    if len(items) != 12:
        raise SystemExit(f"expected 12 screenshots in {SHOT_DIR}, found {len(items)}")
    return items


def main(stages: list[str]):
    run = Runner()
    all_stages = ["open", "data", "capture", "lens", "probe", "steer", "ablate", "edit", "diff", "image"]
    stages = stages or all_stages

    if "open" in stages or True:  # every later stage needs the model handle
        run("01", "open_model", {"source": MODEL[0], "revision": MODEL[1], "name": "qwen", "allow_download": True})
        if "open" in stages:
            run("02", "model_inventory", {"model": "qwen"})

    if "data" in stages:
        rows = fetch("cities")
        items = city_items(rows, N_CITIES, SEED, "cities")
        run("03", "make_dataset", {"name": "cities", "items": items,
                                   "description": "Geometry of Truth cities.csv @a65a07f, 200 cities x {true,false}"})
        run("04", "split_dataset", {"dataset": "cities", "fractions": {"train": 0.6, "val": 0.2, "test": 0.2}})
        neg = city_items(fetch("neg_cities"), 60, SEED + 1, "neg")
        run("05", "make_dataset", {"name": "neg_cities", "items": neg,
                                   "description": "Geometry of Truth neg_cities.csv: 'is not in' statements"})
        run("06", "make_dataset", {"name": "neutral", "items": [{"id": f"n{i}", "text": t}
                                                                for i, t in enumerate(NEUTRAL)],
                                   "description": "ordinary sentences for the ablation KL check"})
        run("07", "score_behavior", {"model": "qwen", "dataset": "cities", "metric": TF, "name": "base_tf"})
        run("07b", "score_behavior", {"model": "qwen", "dataset": "neg_cities", "metric": TF, "name": "base_tf_neg"})

    if "capture" in stages:
        sites = [f"L{i}.resid_post" for i in range(24)]
        run("08", "capture_activations", {"model": "qwen", "dataset": "cities", "sites": sites, "name": "cities_last"})
        run("09", "capture_activations", {"model": "qwen", "dataset": "neg_cities", "sites": sites,
                                          "name": "neg_last"})

    if "lens" in stages:
        run("10", "logit_lens", {"model": "qwen", "dataset": "cities", "track_tokens": [" true", " false"],
                                 "max_items": 8})

    if "probe" in stages:
        sweep = run("11", "probe_sweep", {"acts": "cities_last"})
        best = sweep["result"]["best_by_increment"]
        log(f"     probe_sweep best site: {best}")
        run("12", "train_probe", {"acts": "cities_last", "site": best, "name": "truth"})
        run("13", "make_direction", {"kind": "diff_means", "acts": "cities_last", "site": best, "split": "train",
                                     "name": "truth"})
        (OUT / "best_site.txt").write_text(best + "\n")
        # Does the direction learned on "X is in Y" match the one on "X is not in Y"?
        run("13b", "make_direction", {"kind": "diff_means", "acts": "neg_last", "site": best, "split": None,
                                      "name": "truth_neg"})
        run("13c", "compare_directions", {"directions": ["truth", "truth_neg"]})

    best = (OUT / "best_site.txt").read_text().strip() if (OUT / "best_site.txt").exists() else "L12.resid_post"

    if "steer" in stages:
        run("14", "steer", {"model": "qwen", "dataset": "cities", "split": "test", "direction": "truth",
                            "site": best, "metric": TF, "doses": [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0],
                            "n_random": 8, "neutral_dataset": "neutral"})

    if "ablate" in stages:
        # First as a newcomer would run it: the metric pooled over true and false statements.
        run("15", "ablate_direction", {"model": "qwen", "dataset": "cities", "split": "test",
                                       "directions": ["truth"], "metric": TF, "n_random": 20,
                                       "neutral_dataset": "neutral"})
        # The tool warns that a pooled metric can cancel; the label-signed margin is the second (and last) test.
        run("15b", "ablate_direction", {"model": "qwen", "dataset": "cities", "split": "test",
                                        "directions": ["truth"], "metric": {**TF, "sign_by_label": True},
                                        "n_random": 20, "neutral_dataset": "neutral"})

    if "edit" in stages:
        # Counterfactual fact edit: "Paris is in Italy". Keys and held-out paraphrases never overlap.
        keys = [f"{t} Paris" for t in PARIS_KEY_PREFIXES]
        run("16", "make_dataset", {"name": "paris_keys", "items": [{"id": f"k{i}", "text": t}
                                                                   for i, t in enumerate(keys)]})
        held = [{"id": f"h{i}", "text": t, "target": " Italy", "group": f"h{i}"} for i, t in enumerate(PARIS_HELD_OUT)]
        run("17", "make_dataset", {"name": "paris_held_out", "items": held})
        prot = [{"id": f"p{i}", "text": f"The city of {c} is in", "target": f" {k}", "group": c}
                for i, (c, k) in enumerate(OTHER_CITIES)]
        run("18", "make_dataset", {"name": "other_cities", "items": prot})
        run("19", "edit_rank_one", {"model": "qwen", "layer": EDIT_LAYER, "keys_dataset": "paris_keys",
                                    "key_position": "token: Paris", "target_token": " Italy", "scale": EDIT_SCALE,
                                    "method": "alphaedit", "preserve_dataset": "other_cities", "name": "qwen_paris"})
        italy = {"type": "target_logprob", "field": "target"}
        run("20", "compare_models", {"model_a": "qwen", "model_b": "qwen_paris", "dataset": "paris_held_out",
                                     "metric": italy, "protected_dataset": "other_cities"})
        says_italy = {"type": "generate_match", "regex": "Italy", "max_new_tokens": 6}
        run("20b", "compare_models", {"model_a": "qwen", "model_b": "qwen_paris", "dataset": "paris_held_out",
                                      "metric": says_italy})
        run("20c", "score_behavior", {"model": "qwen_paris", "dataset": "paris_held_out", "name": "edited_says_france",
                                      "metric": {"type": "generate_match", "regex": "France", "max_new_tokens": 6}})
        ck = HERE / ".modelre" / "qwen_paris_ckpt"
        run("21", "save_model", {"model": "qwen_paris", "path": str(ck)})
        run("22", "verify_checkpoint", {"path": str(ck)})
        run("22b", "drop_handle", {"handle": "qwen_paris"})  # frees 3.4 GB before the weight diffs

    if "diff" in stages:
        run("23", "open_model", {"source": BASE[0], "revision": BASE[1], "name": "qwen_base", "allow_download": True})
        run("24", "diff_weights", {"model_a": "qwen_base", "model_b": "qwen", "top_k": 10})
        run("25", "drop_handle", {"handle": "qwen_base"})
        run("26", "open_model", {"source": HOLO[0], "revision": HOLO[1], "name": "holo", "allow_download": True})
        run("27", "diff_weights", {"model_a": "qwen", "model_b": "holo", "top_k": 10, "direction": "truth"})
        run("28", "drop_handle", {"handle": "holo"})

    if "image" in stages:
        shots = image_items()
        run("29", "make_dataset", {"name": "screens", "items": shots,
                                   "description": "12 OSWorld final screenshots (6 Chrome, 6 LibreOffice Calc), 960x540"})
        blind = [{**{k: v for k, v in it.items() if k not in ("images", "messages", "images_sha256")},
                  "messages": [{"role": "user", "content": SCREEN_QUESTION}]} for it in shots]
        run("30", "make_dataset", {"name": "screens_text_only", "items": blind,
                                   "description": "same question, image removed (control)"})
        ab = {"type": "logit_diff", "pos": ["A"], "neg": ["B"]}
        run("31", "score_behavior", {"model": "qwen", "dataset": "screens", "metric": ab, "name": "screens_ab"})
        run("32", "score_behavior", {"model": "qwen", "dataset": "screens_text_only", "metric": ab,
                                     "name": "screens_ab_text_only"})
        run("33", "capture_activations", {"model": "qwen", "dataset": "screens", "sites": ["L12.resid_post"],
                                          "name": "screens_L12", "batch_size": 4})


if __name__ == "__main__":
    main(sys.argv[1:])
