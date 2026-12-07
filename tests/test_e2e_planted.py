"""A3/A4: the tools recover a planted mechanism and reject fake ones."""
import pytest

from planted import make_items, plant

METRIC = {"type": "logit_diff", "pos": ["done"], "neg": ["continue"]}


@pytest.fixture(params=["llama", "qwen35-hybrid"])
def planted_ws(request, ws, call):
    from modelre.tools.common import put_direction
    preset = request.param
    call("open_model", {"source": f"tiny:{preset}", "name": "base"})
    call("open_model", {"source": f"tiny:{preset}", "name": "planted"})
    lm = ws.live("model:planted")
    d = plant(lm, layer=1)
    ws.put("model", "planted", dict(ws.get("model:planted").meta), obj=lm, sha256=lm.weights_sha256())
    put_direction(ws, "truth", d, {"kind": "ground_truth"})
    items = make_items(240, seed=1)
    call("make_dataset", {"name": "cities", "items": items})
    call("split_dataset", {"dataset": "cities"})
    for nm, lab in (("neg", 0), ("pos", 1)):
        call("make_dataset", {"name": nm, "items": [it for it in items if it["label"] == lab]})
        call("split_dataset", {"dataset": nm})
    return preset


def test_weight_diff_locates_the_edit(planted_ws, call):
    e = call("diff_weights", {"model_a": "base", "model_b": "planted", "direction": "truth"})
    top = e["result"]["top"]
    down = [r for r in top if r["param"].endswith("layers.1.mlp.down_proj.weight")]
    assert down, "the edited down projection must be listed"
    assert down[0]["rank_one"] and down[0]["cos_top_output_vector_with_direction"] > 0.95
    assert e["result"]["n_changed"] == 2


def test_probe_direction_recovers_planted_direction(planted_ws, call):
    call("capture_activations", {"model": "planted", "dataset": "cities", "sites": ["L2.resid_post"], "name": "a"})
    call("capture_activations", {"model": "base", "dataset": "cities", "sites": ["L2.resid_post"], "name": "b"})
    e = call("train_probe", {"acts": "a", "site": "L2.resid_post", "method": "diffmeans", "name": "pd"})
    assert e["verdict"]["label"] in ("supported", "inconclusive")
    assert e["result"]["direction_fit_on"] == "train split only"
    call("train_probe", {"acts": "b", "site": "L2.resid_post", "method": "diffmeans", "name": "pb"})
    c = call("compare_directions", {"directions": ["direction:pd", "truth", "direction:pb"]})["result"]
    assert c["cosine"][0][1] > 0.8, "probe on the planted model must align with the planted direction"
    assert abs(c["cosine"][2][1]) < c["chance_abs_cos_p99"], "probe on the base model must not"


def test_steering_dose_response_beats_random(planted_ws, call):
    call("capture_activations", {"model": "planted", "dataset": "cities", "sites": ["L2.resid_post"], "name": "a"})
    call("make_direction", {"kind": "diff_means", "acts": "a", "site": "L2.resid_post", "name": "dm"})
    e = call("steer", {"model": "planted", "dataset": "neg", "direction": "dm", "site": "L2.resid_post",
                       "metric": METRIC, "n_random": 6})
    assert e["verdict"]["label"] == "supported", e["verdict"]
    assert e["result"]["dose_effect_spearman"] > 0.9


def test_ablation_removes_effect_and_random_does_not(planted_ws, call):
    e = call("ablate_direction", {"model": "planted", "dataset": "pos", "directions": ["truth"], "metric": METRIC,
                                  "n_random": 6})
    assert e["verdict"]["label"] == "inconclusive", "without a neutral set a broken model cannot be ruled out"
    e = call("ablate_direction", {"model": "planted", "dataset": "pos", "directions": ["truth"], "metric": METRIC,
                                  "n_random": 6, "neutral_dataset": "neg"})
    assert e["verdict"]["label"] == "supported", e["verdict"]
    assert e["result"]["effect"]["mean"] < 0
    assert max(abs(x) for x in e["result"]["random_effects"]) < abs(e["result"]["effect"]["mean"]) / 5


def test_random_direction_is_rejected(planted_ws, call):
    call("make_direction", {"kind": "random", "model": "planted", "name": "rnd", "seed": 5})
    e = call("steer", {"model": "planted", "dataset": "neg", "direction": "rnd", "site": "L2.resid_post",
                       "metric": METRIC, "n_random": 6})
    assert e["verdict"]["label"] == "not_supported"


def test_no_gain_between_identical_models(planted_ws, call):
    call("open_model", {"source": f"tiny:{planted_ws}", "name": "base2"})
    e = call("compare_models", {"model_a": "base", "model_b": "base2", "dataset": "cities", "metric": METRIC})
    assert e["verdict"]["label"] == "no_detectable_gain"
    e = call("compare_models", {"model_a": "base", "model_b": "planted", "dataset": "pos", "metric": METRIC})
    assert e["verdict"]["label"] == "gain"


def test_length_confounded_label_is_flagged(ws, call):
    call("open_model", {"source": "tiny:gpt2", "name": "g"})
    items = make_items(240, seed=3)
    med = sorted(it["meta"]["n_words"] for it in items)[120]
    for it in items:
        it["label"] = int(it["meta"]["n_words"] >= med)
        it["meta"] = {}
    call("make_dataset", {"name": "len", "items": items})
    call("split_dataset", {"dataset": "len"})
    call("capture_activations", {"model": "g", "dataset": "len", "sites": ["L2.resid_post"], "name": "al"})
    e = call("train_probe", {"acts": "al", "site": "L2.resid_post"})
    assert e["verdict"]["label"] == "confounded", e["verdict"]


def test_edit_tool_plants_a_recoverable_edit(ws, call):
    """Dogfood: our own AlphaEdit plants a rank-one edit that diff_weights finds and that preserves other keys."""
    call("open_model", {"source": "tiny:llama", "name": "m"})
    items = make_items(120, seed=5)
    call("make_dataset", {"name": "keys", "items": [it for it in items if it["label"] == 1]})
    call("make_dataset", {"name": "keep", "items": [it for it in items if it["label"] == 0]})
    call("make_direction", {"kind": "random", "model": "m", "name": "w", "seed": 11})
    e = call("edit_rank_one", {"model": "m", "layer": 2, "keys_dataset": "keys", "direction": "w", "scale": 2.0,
                               "method": "rome", "preserve_dataset": "keep", "name": "edited"})
    ctrl = {c["name"]: c for c in e["controls"]}
    assert ctrl["realized_over_intended_write"]["passed"], ctrl
    assert ctrl["preserve_drift_relative"]["passed"], ctrl
    d = call("diff_weights", {"model_a": "m", "model_b": "edited", "direction": "w"})["result"]
    assert d["n_changed"] == 1 and d["top"][0]["cos_top_output_vector_with_direction"] > 0.9
    # AlphaEdit trades write strength for preservation; the tool must report the shortfall instead of hiding it
    a = call("edit_rank_one", {"model": "m", "layer": 2, "keys_dataset": "keys", "direction": "w", "scale": 2.0,
                               "method": "alphaedit", "preserve_dataset": "keep", "name": "edited_a"})
    actrl = {c["name"]: c for c in a["controls"]}
    assert actrl["preserve_drift_relative"]["value"] < ctrl["preserve_drift_relative"]["value"]
    v = actrl["realized_over_intended_write"]
    assert v["passed"] == (0.8 <= v["value"] <= 1.25)


def test_weight_diff_to_trigger_token(planted_ws, call):
    """Reverse-engineering path without knowing the trigger: diff -> input singular vector -> token scan finds 'paris'."""
    e = call("diff_weights", {"model_a": "base", "model_b": "planted", "save_directions": True, "top_k": 3})
    sv = e["result"]["saved_directions"]
    down = [k for k in sv if k.endswith("layers.1.mlp.down_proj.weight")][0]
    head = [r for r in e["result"]["top"] if r["param"] == "lm_head.weight"][0]
    assert head["top_changed_rows_as_tokens"][0][0] == "done"
    scan = call("token_scan", {"model": "planted", "site": "L1.mlp_hidden", "direction": sv[down]["in"], "top_k": 3})
    assert scan["result"]["most_extreme"][0]["token"] == "paris"
    assert abs(scan["result"]["most_extreme"][0]["z"]) > 3


def test_random_directions_rarely_supported(planted_ws, call):
    """Review finding F1: with the t prediction bound and Bonferroni over doses, random directions are not 'supported'."""
    n_supported = 0
    for k in range(10):
        call("make_direction", {"kind": "random", "model": "planted", "name": f"r{k}", "seed": 100 + k})
        e = call("steer", {"model": "planted", "dataset": "neg", "direction": f"r{k}", "site": "L2.resid_post",
                           "metric": METRIC, "n_random": 8, "doses": [-4, -2, -1, 1, 2, 4], "seed": k})
        n_supported += e["verdict"]["label"] == "supported"
    assert n_supported == 0
    e = call("steer", {"model": "planted", "dataset": "neg", "direction": "r0", "site": "L2.resid_post",
                       "metric": METRIC, "n_random": 0})
    assert e["verdict"]["label"] != "supported"
    e = call("ablate_direction", {"model": "planted", "dataset": "pos", "directions": ["r0"], "metric": METRIC,
                                  "n_random": 0, "neutral_dataset": "neg"})
    assert e["verdict"]["label"] != "supported"


def test_selectivity_is_directional(planted_ws, call):
    """F4: a lever that moves the protected set MORE than the target is not selective."""
    e = call("ablate_direction", {"model": "planted", "dataset": "neg", "directions": ["truth"], "metric": METRIC,
                                  "n_random": 6, "neutral_dataset": "neg", "protected_dataset": "pos"})
    sel = e["result"]["selectivity"]
    assert abs(sel["protected_effect"]) > abs(sel["target_effect"]) and not sel["selective"]
    assert e["verdict"]["label"] != "supported"


def test_score_noise_alone_gives_no_gain(planted_ws, ws, call):
    """A4c with noise: the same model's scores plus independent zero-mean noise must not read as a gain."""
    import json
    import numpy as np
    sa = call("score_behavior", {"model": "base", "dataset": "cities", "metric": METRIC, "name": "sa"})
    rows = json.load(open(ws.get("scores:sa").meta["path"]))["rows"]
    rng = np.random.default_rng(0)
    noisy = [{**r, "score": r["score"] + float(rng.normal(scale=1.0))} for r in rows]
    path = ws.artifact_path("scores:sb", ".json")
    path.write_text(json.dumps({"rows": noisy}))
    ws.put("scores", "sb", {"path": str(path)})
    e = call("compare_scores", {"scores_a": "sa", "scores_b": "sb"})
    assert e["verdict"]["label"] == "no_detectable_gain", e["verdict"]
