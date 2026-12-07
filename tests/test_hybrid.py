"""A7: hybrid Gated DeltaNet + attention VLM layout (Qwen3.5 / Holo-3.1 at toy width)."""
from planted import make_items


def test_inventory_reports_hybrid_and_vision(call):
    e = call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    r = e["result"]
    assert r["layer_pattern"] == "LLLALLLA"
    assert r["mixer_kinds"] == {"linear_attention": 6, "full_attention": 2}
    assert r["vision_tower"] == "model.visual"
    assert r["paths"]["layers"] == "model.language_model.layers"
    inv = call("model_inventory", {"model": "h", "detail": True})
    assert any("DeltaNet" in x or "recurrent state" in x for x in inv["limitations"])


def test_capture_on_both_layer_types(call):
    call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    call("make_dataset", {"name": "d", "items": make_items(16, seed=4)})
    sites = ["L0.mixer_out", "L3.mixer_out", "L0.mlp_hidden", "L3.resid_post", "L-1.resid_post"]
    e = call("capture_activations", {"model": "h", "dataset": "d", "sites": sites, "name": "a"})
    for s, st in e["result"]["sites"].items():
        assert st["mean_norm"] > 0, s
    assert "L7.resid_post" in e["result"]["sites"]


def test_logit_lens_and_patch_on_hybrid(call):
    call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    items = make_items(16, seed=6)
    call("make_dataset", {"name": "a", "items": items[:8]})
    call("make_dataset", {"name": "b", "items": items[8:]})
    e = call("logit_lens", {"model": "h", "dataset": "a", "track_tokens": ["done"]})
    assert len(e["result"]["layers"]) == 8 and e["provenance"]["untrusted_content"]
    m = {"type": "logit_diff", "pos": ["done"], "neg": ["continue"]}
    p = call("patch_activations", {"model": "h", "clean_dataset": "a", "corrupt_dataset": "b",
                                   "sites": ["L0.resid_post", "L3.resid_post"], "metric": m})
    assert {c["name"]: c["passed"] for c in p["controls"]}["self_patch_is_identity"]
