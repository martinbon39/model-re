"""Regressions for problems first hit on a real checkpoint (Qwen3.5-0.8B, examples/qwen_0.8b/).

Each test reproduces the problem on a tiny model with the same layout, so it runs offline in seconds.
"""
from planted import make_items

TF = {"type": "logit_diff", "pos": ["done"], "neg": ["continue"]}


def test_score_behavior_reports_label_separation(call):
    # On Qwen the pooled mean of logit(true) - logit(false) said nothing about whether the answer tracks the label.
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "d", "items": make_items(60, seed=1)})
    r = call("score_behavior", {"model": "m", "dataset": "d", "metric": TF})["result"]
    assert set(r["by_label"]) == {"0", "1"}
    assert r["by_label"]["0"]["n"] + r["by_label"]["1"]["n"] == 60
    assert 0.0 <= r["separates_labels"]["auc"] <= 1.0
    assert r["separates_labels"]["lo"] <= r["separates_labels"]["auc"] <= r["separates_labels"]["hi"]


def test_score_behavior_without_labels_has_no_separation(call):
    call("open_model", {"source": "tiny:llama", "name": "m"})
    items = [{"id": f"n{i}", "text": f"plain text number {i}"} for i in range(12)]
    call("make_dataset", {"name": "d", "items": items})
    r = call("score_behavior", {"model": "m", "dataset": "d", "metric": TF})["result"]
    assert "by_label" not in r and "separates_labels" not in r


# ---------------------------------------------------------------- image inputs (Qwen3.5 / Holo-3.1 are VLMs)
def _png(path, color, size=(64, 64)):
    from PIL import Image
    Image.new("RGB", size, color).save(path)
    return str(path)


IMG = "<|vision_start|><|image_pad|><|vision_end|>"


def _image_items(tmp_path, n=12):
    items = []
    for i in range(n):
        p = _png(tmp_path / f"im{i}.png", (255, 0, 0) if i % 2 else (0, 0, 255))
        items.append({"id": f"im{i}", "text": f"{IMG} the screen is", "images": [p], "label": i % 2})
    return items


def test_inventory_reports_image_inputs(call):
    r = call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})["result"]
    assert r["image_inputs"] == "available"
    r = call("open_model", {"source": "tiny:llama", "name": "m"})["result"]
    assert r["image_inputs"].startswith("not applicable")


def test_capture_with_images_differs_from_text_only(call, tmp_path):
    call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    items = _image_items(tmp_path)
    call("make_dataset", {"name": "img", "items": items})
    call("make_dataset", {"name": "txt", "items": [{"id": it["id"], "text": "the screen is", "label": it["label"]}
                                                   for it in items]})
    a = call("capture_activations", {"model": "h", "dataset": "img", "sites": ["L7.resid_post"], "name": "a"})
    b = call("capture_activations", {"model": "h", "dataset": "txt", "sites": ["L7.resid_post"], "name": "b"})
    assert a["evidence"]["result_digest"] != b["evidence"]["result_digest"]
    assert a["evidence"]["inputs"]["dataset"]["sha256"] != b["evidence"]["inputs"]["dataset"]["sha256"]


def test_red_and_blue_images_give_different_activations(ws, call, tmp_path):
    import torch
    call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    call("make_dataset", {"name": "img", "items": _image_items(tmp_path)})
    from modelre.hooks import Hooks, encode, forward
    from modelre.tools.common import get_items, get_model
    lm, items = get_model(ws, "h"), get_items(ws, "img", None)
    b = encode(lm, items)
    assert "pixel_values" in b.extra and "image_grid_thw" in b.extra
    assert all(L > 3 for L in b.lengths)  # the image placeholder expanded into image tokens
    with Hooks(lm) as H:
        H.capture("L7.resid_post")
        forward(lm, b)
    last = torch.stack([H.store["L7.resid_post"][k, L - 1] for k, L in enumerate(b.lengths)])
    assert not torch.allclose(last[0], last[1])          # blue vs red
    assert torch.allclose(last[0], last[2], atol=1e-5)    # blue vs blue


def test_image_batch_matches_single_item(ws, call, tmp_path):
    # right padding with images must not change what an item sees
    import torch
    call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    items = _image_items(tmp_path, 3)
    items[1]["text"] = f"{IMG} the screen is red and the window is open"
    call("make_dataset", {"name": "img", "items": items})
    from modelre.hooks import encode, forward
    from modelre.tools.common import get_items, get_model
    lm, its = get_model(ws, "h"), get_items(ws, "img", None)
    bb = encode(lm, its)
    full = forward(lm, bb)
    for k, it in enumerate(its):
        b1 = encode(lm, [it])
        one = forward(lm, b1)
        L = bb.lengths[k]
        assert torch.allclose(full[k, :L], one[0, :L], atol=1e-4)


def test_image_count_must_match_placeholders(call, tmp_path):
    p = _png(tmp_path / "x.png", (0, 255, 0))
    e = call("make_dataset", {"name": "d", "items": [{"id": "a", "text": "no placeholder", "images": [p]}]}, ok=False)
    assert e["error"]["code"] == "invalid_params"
    e = call("make_dataset", {"name": "d", "items": [{"id": "a", "text": IMG, "images": [str(tmp_path / "nope.png")]}]},
             ok=False)
    assert e["error"]["code"] == "not_found"


def test_changed_image_bytes_are_refused(call, tmp_path):
    call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    items = _image_items(tmp_path, 2)
    call("make_dataset", {"name": "img", "items": items})
    _png(tmp_path / "im0.png", (0, 255, 0))  # overwrite after the dataset was made
    e = call("capture_activations", {"model": "h", "dataset": "img", "sites": ["L1.resid_post"]}, ok=False)
    assert e["error"]["code"] == "precondition"


def test_images_on_text_only_model_are_refused(call, tmp_path):
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "img", "items": _image_items(tmp_path, 2)})
    e = call("capture_activations", {"model": "m", "dataset": "img", "sites": ["L1.resid_post"]}, ok=False)
    assert e["error"]["code"] == "incompatible"


def test_generate_and_target_logprob_with_images(ws, call, tmp_path):
    # Both paths build their prompt with encode() then Batch.extend(): the image must still reach the model.
    import torch
    from modelre.hooks import encode, forward
    from modelre.tools.common import get_items, get_model
    call("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
    items = _image_items(tmp_path, 10)  # label = 1 for red, 0 for blue, same text
    for it in items:
        it["target"] = "red"
    call("make_dataset", {"name": "img", "items": items})
    lm, its = get_model(ws, "h"), get_items(ws, "img", None)
    b = encode(lm, its[:1])
    e = b.extend([])
    assert torch.equal(e.extra["pixel_values"], b.extra["pixel_values"])
    assert torch.allclose(forward(lm, e), forward(lm, b))
    t = call("score_behavior", {"model": "h", "dataset": "img", "metric": {"type": "target_logprob"}})["result"]
    assert abs(t["by_label"]["1"]["mean"] - t["by_label"]["0"]["mean"]) > 1e-4  # red and blue images differ
    g = call("score_behavior", {"model": "h", "dataset": "img",
                                "metric": {"type": "generate_match", "regex": "red", "max_new_tokens": 3}})
    assert g["result"]["n"] == 10


# ---------------------------------------------------------------- steer verdict reasons (Qwen3.5-0.8B, truth direction)
QWEN_STEER_ROWS = [  # examples/qwen_0.8b/outputs/14_steer.json, rounded
    (-1.0, -0.645, -0.695, -0.593, 0.454, -0.761, 2.289, False),
    (-0.5, -0.957, -1.002, -0.910, 0.148, -0.652, 0.849, False),
    (-0.25, -0.860, -0.897, -0.823, 0.050, -0.352, 0.300, False),
    (0.25, 1.772, 1.725, 1.819, 0.065, -0.317, 0.300, True),
    (0.5, 3.098, 3.055, 3.143, 0.193, -0.501, 0.703, True),
    (1.0, 2.866, 2.781, 2.956, 0.680, -0.559, 1.926, False),
]


def _rows():
    return [{"dose": d, "effect": e, "lo": lo, "hi": hi, "kl": kl, "random_min": rmin, "random_max": rmax,
             "random_mean": 0.0, "beats_random": b, "ci_excludes_0": True, "coherent": kl <= 1.0}
            for d, e, lo, hi, kl, rmin, rmax, b in QWEN_STEER_ROWS]


def test_steer_reason_names_the_failing_condition():
    from modelre.tools.t_causal import steer_decision
    label, reasons, best = steer_decision(_rows(), 0.771, 1.0, 8)
    assert label == "inconclusive"
    text = " ".join(reasons)
    assert "break the model" not in text and "incoherent" not in text  # every dose was coherent
    assert "not monotone" in text and "[0.25, 0.5]" in text
    assert "peaks at dose 0.5" in text and "preregister" in text
    assert "[-0.5, -0.25, 1.0]" in text and "n_random=8" in text  # outside every random draw, short of the t bound


def test_steer_reason_when_only_incoherent_doses_beat():
    from modelre.tools.t_causal import steer_decision
    rows = _rows()
    for r in rows:
        r["kl"], r["coherent"] = 3.0, False
    label, reasons, _ = steer_decision(rows, 0.771, 1.0, 8)
    assert label == "inconclusive" and "break the model" in reasons[0]


# ---------------------------------------------------------------- pooled metrics on labelled items (Qwen ablation)
def test_sign_by_label_negates_label_zero(call):
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "d", "items": make_items(40, seed=3)})
    plain = call("score_behavior", {"model": "m", "dataset": "d", "metric": TF, "name": "a"})
    signed = call("score_behavior", {"model": "m", "dataset": "d", "metric": {**TF, "sign_by_label": True}, "name": "b"})
    a, b = plain["result"]["by_label"], signed["result"]["by_label"]
    assert abs(a["1"]["mean"] - b["1"]["mean"]) < 1e-9
    assert abs(a["0"]["mean"] + b["0"]["mean"]) < 1e-9


def test_sign_by_label_needs_labels(call):
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "d", "items": [{"id": f"n{i}", "text": "the cat"} for i in range(4)]})
    e = call("score_behavior", {"model": "m", "dataset": "d", "metric": {**TF, "sign_by_label": True}}, ok=False)
    assert e["error"]["code"] == "precondition"


def test_ablation_on_pooled_labels_warns(call):
    # On Qwen, ablating the truth direction with a pooled true/false metric said 'not_supported' without saying the
    # two labels can cancel. The warning must appear in the reasons, and disappear with sign_by_label.
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "d", "items": make_items(40, seed=4)})
    call("make_direction", {"kind": "random", "model": "m", "name": "r"})
    e = call("ablate_direction", {"model": "m", "dataset": "d", "directions": ["r"], "metric": TF, "n_random": 5})
    assert any("pooled over labels" in r for r in e["verdict"]["reasons"])
    assert any("sign_by_label" in x for x in e["limitations"])
    e = call("ablate_direction", {"model": "m", "dataset": "d", "directions": ["r"], "n_random": 5,
                                  "metric": {**TF, "sign_by_label": True}})
    assert not any("sign_by_label" in x for x in e["limitations"])


def test_drop_handle_accepts_a_bare_name(call):
    # On Qwen: open_model(name="qwen_base") then drop_handle("qwen_base") failed with an empty hint.
    call("open_model", {"source": "tiny:llama", "name": "qwen_base"})
    r = call("drop_handle", {"handle": "qwen_base"})
    assert r["result"]["dropped"] == "model:qwen_base"
    e = call("drop_handle", {"handle": "qwen_base"}, ok=False)
    assert e["error"]["code"] == "unknown_handle" and e["error"]["hint"]


def test_drop_handle_refuses_an_ambiguous_bare_name(call):
    call("open_model", {"source": "tiny:llama", "name": "x"})
    call("make_direction", {"kind": "random", "model": "x", "name": "x"})
    e = call("drop_handle", {"handle": "x"}, ok=False)
    assert e["error"]["code"] == "invalid_params"


def test_replay_trajectories_keeps_step_images(ws, call, tmp_path):
    # Without this, a Holo replay would capture text-only activations: the step's screenshot was dropped.
    p = _png(tmp_path / "s.png", (9, 9, 9))
    ep = {"id": "e1", "steps": [{"messages": [{"role": "user", "content": [{"type": "image"},
                                                                          {"type": "text", "text": "go"}]}],
                                 "images": [p], "action": "click"}]}
    call("replay_trajectories", {"name": "rt", "episodes": [ep]})
    from modelre.tools.common import get_items
    (it,) = get_items(ws, "rt", None)
    assert it["images"] == [p] and len(it["images_sha256"]) == 1


def test_make_direction_on_unsplit_dataset_says_how(call):
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "d", "items": make_items(30, seed=5)})
    call("capture_activations", {"model": "m", "dataset": "d", "sites": ["L1.resid_post"], "name": "a"})
    e = call("make_direction", {"kind": "diff_means", "acts": "a", "site": "L1.resid_post"}, ok=False)
    assert "no splits" in e["error"]["message"] and "split=null" in e["error"]["hint"]
    call("make_direction", {"kind": "diff_means", "acts": "a", "site": "L1.resid_post", "split": None})


def test_top_svd_is_deterministic_and_accurate():
    # On Qwen vs Holo, the randomized SVD of the 248320 x 1024 embedding delta was unseeded: reruns differed.
    import torch
    from modelre.tools.t_weights import top_svd
    g = torch.Generator().manual_seed(0)
    M = (torch.randn(6000, 40, generator=g) @ torch.diag(torch.linspace(10, 1, 40)) @ torch.randn(40, 300, generator=g)
         + 0.01 * torch.randn(6000, 300, generator=g))
    a = top_svd(M, 8)[1]
    torch.randn(5)  # global RNG state moves; the result must not
    b = top_svd(M, 8)[1]
    assert torch.equal(a, b)
    exact = torch.linalg.svdvals(M)[:8]
    assert torch.allclose(a, exact, rtol=1e-3)
