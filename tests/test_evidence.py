"""A5: ledger, hashes, determinism, bundles, preregistration audits, unknowns."""
from planted import make_items

METRIC = {"type": "logit_diff", "pos": ["done"], "neg": ["continue"]}


def _setup(call):
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "d", "items": make_items(120, seed=2)})
    call("split_dataset", {"dataset": "d"})


def test_seeded_rerun_same_digest(ws, call):
    _setup(call)
    call("capture_activations", {"model": "m", "dataset": "d", "sites": ["L1.resid_post"], "name": "a"})
    r1 = call("train_probe", {"acts": "a", "site": "L1.resid_post", "seed": 3, "name": "p1"})
    r2 = call("train_probe", {"acts": "a", "site": "L1.resid_post", "seed": 3, "name": "p1"})
    assert r1["evidence"]["result_digest"] == r2["evidence"]["result_digest"]
    assert r1["evidence"]["inputs"]["acts"]["sha256"]


def test_model_sha_changes_with_edit(ws, call):
    _setup(call)
    a = call("open_model", {"source": "tiny:llama", "name": "m2"})["result"]["weights_sha256"]
    b = call("open_model", {"source": "tiny:llama", "name": "m3"})["result"]["weights_sha256"]
    assert a == b
    call("make_direction", {"kind": "random", "model": "m2", "name": "r"})
    o = call("orthogonalize_direction", {"model": "m2", "direction": "r", "name": "o"})
    assert o["result"]["weights_sha256"] != a


def test_bundle_roundtrip_and_tamper(ws, call, tmp_path):
    _setup(call)
    call("score_behavior", {"model": "m", "dataset": "d", "metric": METRIC, "name": "s"})
    out = tmp_path / "b.tar.gz"
    call("export_evidence_bundle", {"path": str(out)})
    v = call("verify_evidence_bundle", {"path": str(out)})
    assert v["verdict"]["label"] == "supported"
    import io, tarfile
    with tarfile.open(out, "r:gz") as tf:
        files = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    files["ledger.jsonl"] = files["ledger.jsonl"].replace(b'"ok": true', b'"ok": false', 1)
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as tf:
        for k, val in files.items():
            ti = tarfile.TarInfo(k); ti.size = len(val); tf.addfile(ti, io.BytesIO(val))
    v = call("verify_evidence_bundle", {"path": str(bad)})
    assert v["verdict"]["label"] == "not_supported"


def test_handles_persist_across_processes(ws, call):
    _setup(call)
    from modelre.workspace import Workspace
    from modelre.registry import call as raw
    ws2 = Workspace(ws.root)
    e = raw(ws2, "model_inventory", {"model": "m"})  # model rehydrated from its recipe
    assert e["ok"] and e["result"]["n_layers"] == 4


def test_edit_lineage_rehydrates_identically(ws, call):
    _setup(call)
    call("make_direction", {"kind": "random", "model": "m", "name": "r"})
    o = call("orthogonalize_direction", {"model": "m", "direction": "r", "name": "o"})
    from modelre.workspace import Workspace
    from modelre.tools.common import get_model
    ws2 = Workspace(ws.root)
    assert get_model(ws2, "model:o").weights_sha256() == o["result"]["weights_sha256"]


def test_prereg_audit(ws, call):
    _setup(call)
    call("open_model", {"source": "tiny:llama", "name": "m2"})
    args = {"model_a": "m", "model_b": "m2", "dataset": "d", "split": "test", "metric": METRIC}
    call("preregister", {"name": "t", "hypothesis": "m2 equals m", "primary_tool": "compare_models",
                         "primary_args": args, "decision_rule": "gain iff CI lo > 0"})
    r = call("compare_models", {**args, "prereg": "t"})
    a = call("audit_result", {"result_id": r["result_id"], "prereg": "t"})
    names = {c["name"]: c["passed"] for c in a["controls"]}
    assert names["prereg_before_result"] and names["prereg_same_args"] and names["first_run_after_prereg"]
    r2 = call("compare_models", {**args, "split": "val", "prereg": "t"})
    a2 = call("audit_result", {"result_id": r2["result_id"], "prereg": "t"})
    names2 = {c["name"]: c["passed"] for c in a2["controls"]}
    assert not names2["prereg_same_args"] and not names2["first_run_after_prereg"]
    e = call("preregister", {"name": "t", "hypothesis": "x", "primary_tool": "compare_models", "primary_args": args,
                             "decision_rule": "x"}, ok=False)
    assert not e["ok"]


def test_unknown_needs_interventional_evidence(ws, call):
    _setup(call)
    call("capture_activations", {"model": "m", "dataset": "d", "sites": ["L1.resid_post"], "name": "a"})
    pr = call("train_probe", {"acts": "a", "site": "L1.resid_post", "name": "p"})
    call("record_unknown", {"question": "is p causal?", "required_level": "interventional", "name": "q"})
    e = call("resolve_unknown", {"unknown": "q", "result_id": pr["result_id"], "answer": "yes"}, ok=False)
    assert e["error"]["code"] == "precondition"
    st = call("steer", {"model": "m", "dataset": "d", "direction": "direction:p", "site": "L1.resid_post",
                        "metric": METRIC, "n_random": 3, "doses": [-0.5, 0.5, 1.0]})
    assert st["verdict"]["label"] in ("supported", "not_supported", "inconclusive")
    if st["verdict"]["label"] == "inconclusive":
        e = call("resolve_unknown", {"unknown": "q", "result_id": st["result_id"], "answer": "?"}, ok=False)
        assert e["error"]["code"] == "precondition"
    else:
        call("resolve_unknown", {"unknown": "q", "result_id": st["result_id"], "answer": st["verdict"]["label"]})


def test_untrusted_content_marked(ws, call):
    _setup(call)
    e = call("dataset_info", {"dataset": "d"})
    assert e["provenance"]["untrusted_content"] and "preview" in e["provenance"]["untrusted_fields"]


def test_import_activations_and_grouped_cv(ws, call, tmp_path):
    import numpy as np
    rng = np.random.default_rng(0)
    n, L, d = 120, 3, 16
    y = np.array([i % 2 for i in range(n)])
    X = rng.normal(size=(n, L, d))
    X[:, 2, 0] += 2.0 * y                      # layer 2 carries the label
    np.savez(tmp_path / "a.npz", resid=X.astype(np.float32))
    items = [{"id": str(i), "text": "x", "label": int(y[i]), "group": f"t{i // 6}", "meta": {"step": int(rng.integers(0, 9))}}
             for i in range(n)]
    call("make_dataset", {"name": "imp", "items": items})
    e = call("import_activations", {"dataset": "imp", "path": str(tmp_path / "a.npz"), "arrays": {"resid": "L{i}.resid_post"}, "name": "ia"})
    assert e["result"]["n_sites"] == 3
    sw = call("probe_sweep", {"acts": "ia", "method": "diffmeans", "cv_folds": 5})
    assert sw["result"]["best_by_increment"] == "L2.resid_post"
    pr = call("train_probe", {"acts": "ia", "site": "L2.resid_post", "method": "diffmeans", "cv_folds": 5})
    assert pr["verdict"]["label"] == "supported" and "out-of-fold" in pr["result"]["evaluation"]


def test_group_kfold_matches_sklearn_rule():
    import numpy as np
    from modelre.probing import group_kfold
    groups = ["a"] * 5 + ["b"] * 3 + ["c"] * 3 + ["d"] * 1 + ["e"] * 2
    folds = group_kfold(groups, 3)
    sizes = sorted(len(te) for _, te in folds)
    assert sizes == [4, 5, 5]
    for tr, te in folds:
        assert not set(np.asarray(groups)[tr]) & set(np.asarray(groups)[te])


def test_group_kfold_equals_sklearn():
    import numpy as np
    import pytest
    # scikit-learn changed GroupKFold's tie-breaking in 1.9 (1.7.2 and 1.8.0 give other folds on these groups);
    # modelre matches 1.9+, the version the Astra replication targets were frozen with. 1.9 needs Python 3.11+.
    pytest.importorskip("sklearn", minversion="1.9")
    import sklearn.model_selection as sk
    from modelre.probing import group_kfold
    rng = np.random.default_rng(3)
    groups = rng.choice([f"t{i}" for i in range(19)], size=196)  # many ties in group sizes
    mine = sorted(tuple(sorted(te.tolist())) for _, te in group_kfold(groups, 5))
    ref = sorted(tuple(sorted(te.tolist())) for _, te in sk.GroupKFold(5).split(np.zeros(196), None, groups))
    assert mine == ref


def test_refusals_that_prevent_silent_errors(ws, call):
    _setup(call)
    e = call("score_behavior", {"model": "m", "dataset": "d", "metric": {"type": "logit_diff", "pos": ["done done"], "neg": ["continue"]}}, ok=False)
    assert e["error"]["code"] == "invalid_params" and "first piece" in e["error"]["message"]
    e = call("make_dataset", {"name": "img", "items": [{"text": "a", "images": ["x.png"]}]}, ok=False)
    assert e["error"]["code"] == "not_found"
    from PIL import Image
    png = str(ws.root / "x.png")
    Image.new("RGB", (32, 32)).save(png)
    call("make_dataset", {"name": "img", "items": [{"text": "<|vision_start|><|image_pad|><|vision_end|> a",
                                                    "images": [png]}]})
    e = call("capture_activations", {"model": "m", "dataset": "img", "sites": ["L0.resid_post"]}, ok=False)
    assert e["error"]["code"] == "incompatible"


def test_power_check(call):
    e = call("power_check", {"n_clusters": 45, "baseline_rate": 0.5, "paired_correlation": 0.5, "target_effect": 0.1})
    assert 0.15 < e["result"]["mde"] < 0.3 and e["controls"][0]["passed"] is False


def test_verify_checkpoint_detects_tampering(ws, call, tmp_path):
    _setup(call)
    out = tmp_path / "ck"
    call("save_model", {"model": "m", "path": str(out)})
    assert call("verify_checkpoint", {"path": str(out)})["verdict"]["label"] == "supported"
    f = out / "model.safetensors"
    b = bytearray(f.read_bytes())
    b[-10] ^= 0xFF
    f.write_bytes(bytes(b))
    assert call("verify_checkpoint", {"path": str(out)})["verdict"]["label"] == "not_supported"


def test_ties_merge_identical_task_vectors_is_identity(ws, call):
    import torch
    call("open_model", {"source": "tiny:llama", "name": "b"})
    call("open_model", {"source": "tiny:llama", "name": "t1"})
    call("open_model", {"source": "tiny:llama", "name": "t2"})
    for h in ("model:t1", "model:t2"):
        lm = ws.live(h)
        g = torch.Generator().manual_seed(9)
        with torch.no_grad():
            for prm in lm.model.parameters():
                prm.add_(torch.randn(prm.shape, generator=g) * 0.01)
    call("merge_models", {"models": ["t1", "t2"], "method": "ties", "base": "b", "density": 1.0, "name": "tm"})
    a = dict(ws.live("model:t1").model.named_parameters())
    m = dict(ws.live("model:tm").model.named_parameters())
    worst = max(float((m[k] - a[k]).detach().abs().max()) for k in a)
    assert worst < 1e-5, worst


def test_overlong_items_are_refused(ws, call):
    call("open_model", {"source": "tiny:llama", "name": "m"})
    call("make_dataset", {"name": "long", "items": [{"text": " ".join(["the"] * 5000)}]})
    e = call("capture_activations", {"model": "m", "dataset": "long", "sites": ["L0.resid_post"]}, ok=False)
    assert e["error"]["code"] == "invalid_params" and "exceed" in e["error"]["message"]
