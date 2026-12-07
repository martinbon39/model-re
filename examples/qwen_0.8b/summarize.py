"""Print the results table of the Qwen run from outputs/*.json (the numbers in WALKTHROUGH.md and the README).

Usage: python examples/qwen_0.8b/summarize.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "outputs"


def env(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def ci(d: dict, k: str = "mean", sign: bool = True) -> str:
    f = "{:+.2f}" if sign else "{:.2f}"
    return f"{f.format(d[k])} [{f.format(d['lo'])}, {f.format(d['hi'])}]"


def main():
    rows = []
    s = env("07_score_behavior.json")["result"]
    rows.append(("Behavior: logit(true) - logit(false) separates true from false statements", "`score_behavior`",
                 "descriptive", f"AUC {ci(s['separates_labels'], 'auc', False)}"))
    sn = env("07b_score_behavior.json")["result"]
    rows.append(("Same on negated statements (\"is not in\")", "`score_behavior`", "descriptive",
                 f"AUC {ci(sn['separates_labels'], 'auc', False)}"))
    sw = env("11_probe_sweep.json")["result"]
    best = sw["best_by_increment"]
    rows.append(("Layer choice on the validation split", "`probe_sweep`", "descriptive",
                 f"best {best}; random-direction AUC p95 up to "
                 f"{max(r['random_p95'] for r in sw['sites']):.2f} in mid layers"))
    p = env("12_train_probe.json")
    pr = p["result"]
    rows.append((f"Truth is linearly decodable at {best} (test split)", "`train_probe`", p["verdict"]["label"],
                 f"AUC {ci(pr['probe_metrics'], 'auc', False)}; nuisance-only {pr['nuisance_auc']:.2f}; "
                 f"random directions p95 {pr['random_direction_auc']['p95']:.2f}"))
    c = env("13c_compare_directions.json")["result"]
    cos = c["cosine"][0][1]
    rows.append(("Same direction for affirmative and negated statements?", "`compare_directions`", "descriptive",
                 f"cos {cos:+.2f} (chance p99 {c['chance_abs_cos_p99']:.2f})"))
    st = env("14_steer.json")
    sr = st["result"]
    good = [d for d in sr["doses"] if d["beats_random"]]
    rows.append(("Adding the direction makes the model say \"true\"", "`steer`", st["verdict"]["label"],
                 "; ".join(f"dose {d['dose']:+}: {d['effect']:+.2f} (z {d['z_vs_random']:.1f} vs {d['z_threshold']:.1f})"
                           for d in good) + f"; Spearman {sr['dose_effect_spearman']:+.2f} < 0.8"))
    for f, what in [("15_ablate_direction.json", "Removing it, metric pooled over labels"),
                    ("15b_ablate_direction.json", "Removing it, margin toward each label (`sign_by_label`)")]:
        a = env(f)
        e = a["result"]["effect"]
        band = next(x for x in a["controls"] if x["name"] == "beats_random_ablation")["threshold"]
        rows.append((what, "`ablate_direction`", a["verdict"]["label"],
                     f"effect {ci(e)}; random band [{band[0]:+.2f}, {band[1]:+.2f}]; KL {a['result']['kl']:.3f}"))
    ed = env("19_edit_rank_one.json")["result"]
    rows.append(("Rank-one AlphaEdit \"Paris is in Italy\" at layer 6", "`edit_rank_one`", "descriptive",
                 f"realized/intended {ed['realized_over_intended']:.2f}; preserve drift {ed['preserve_drift']:.3f}"))
    cm = env("20_compare_models.json")
    r = cm["result"]
    rows.append(("log p(\" Italy\") on 12 held-out paraphrases", "`compare_models`", cm["verdict"]["label"],
                 f"{ci(r['paired'])} nats; 20 other cities {ci(r['protected'])}"))
    g = env("20b_compare_models.json")
    rg = g["result"]
    rows.append(("Generated answer mentions Italy", "`compare_models`", g["verdict"]["label"],
                 f"{rg['mean_a']:.2f} -> {rg['mean_b']:.2f} of paraphrases"))
    v = env("22_verify_checkpoint.json")
    rows.append(("Saved edited checkpoint re-hashes", "`verify_checkpoint`", v["verdict"]["label"],
                 "file and reloaded-weight sha256 match"))
    for f, what in [("24_diff_weights.json", "Base vs instruct weights"),
                    ("27_diff_weights.json", "Instruct vs Holo-3.1-0.8B (a public fine-tune)")]:
        d = env(f)["result"]
        top = d["top"][0]
        rows.append((what, "`diff_weights`", "descriptive",
                     f"{d['n_changed']}/{d['n_params']} tensors changed; largest: {top['site']} "
                     f"(relative {top['rel_norm']:.2f}, top singular share {top['top1_energy']:.2f}); "
                     f"rank-one: {len(d['rank_one_params'])}"))
    i1 = env("31_score_behavior.json")["result"]
    i0 = env("32_score_behavior.json")["result"]
    rows.append(("Screenshots: browser (A) vs spreadsheet (B), 12 images", "`score_behavior`", "descriptive",
                 f"AUC {i1['separates_labels']['auc']:.2f} with the image, {i0['separates_labels']['auc']:.2f} "
                 f"without it"))
    print("| Question | Tool | Verdict | Numbers |\n|---|---|---|---|")
    for q, t, v_, n in rows:
        print(f"| {q} | {t} | `{v_}` | {n} |")


if __name__ == "__main__":
    main()
