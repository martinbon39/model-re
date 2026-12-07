"""A1: every tool has a schema, an actionable description, and returns the envelope or a structured error."""
import json

import pytest

from modelre.registry import TOOLS, catalog

ENVELOPE_KEYS = {"ok", "tool", "result_id", "result", "verdict", "controls", "limitations", "next_steps", "evidence",
                 "provenance", "evidence_level", "coverage", "evidence_id"}


def test_catalog_size_and_families():
    assert len(TOOLS) >= 35
    fams = {t.family for t in TOOLS.values()}
    assert {"models", "data", "capture", "lens", "probes", "directions", "causal", "neurons", "sae", "weights",
            "edits", "eval", "rigor", "session"} <= fams


@pytest.mark.parametrize("name", sorted(TOOLS))
def test_tool_schema_and_description(name):
    spec = TOOLS[name]
    schema = spec.input_schema()
    json.dumps(schema)
    assert schema["type"] == "object"
    for prop, d in schema.get("properties", {}).items():
        assert d.get("description"), f"{name}.{prop} has no description"
    desc = spec.description
    first = desc.split("\n")[0]
    assert 20 <= len(first) <= 200, f"{name}: first line should say what it answers ({len(first)} chars)"
    assert len(desc) >= 120, f"{name}: description too thin for an agent"
    if spec.claims:
        assert "Use when" in desc or "use when" in desc.lower(), f"{name}: claim tools must say when to use them"


def test_unknown_tool_and_bad_args_are_structured(ws):
    from modelre.registry import call
    e = call(ws, "no_such_tool", {})
    assert e["ok"] is False and e["error"]["code"] == "not_found"
    e = call(ws, "open_model", {"source": "tiny:gpt2", "typo_field": 1})
    assert e["ok"] is False and e["error"]["code"] == "invalid_params" and e["error"]["do_not_repeat"]
    e = call(ws, "model_inventory", {"model": "model:nope"})
    assert e["ok"] is False and e["error"]["code"] == "unknown_handle" and "list_handles" in e["error"]["next_tools"]


def test_envelope_shape(call):
    e = call("open_model", {"source": "tiny:gpt2", "name": "g"})
    assert ENVELOPE_KEYS <= set(e)
    assert e["evidence"]["inputs"]["model"]["sha256"]
    assert e["evidence"]["profile"]["torch"]
    assert e["verdict"]["label"] == "descriptive"


def test_catalog_serializable():
    json.dumps(catalog())
