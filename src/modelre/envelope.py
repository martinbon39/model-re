"""The result envelope every tool returns, and the structured error every tool raises.

An agent reading a result must be able to answer four questions without asking: what was found (result), can I
trust it (controls, verdict), how was it obtained (evidence), and what does it not show (limitations).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

VERDICTS = (
    "supported",          # the claim passed its decision rule and every control
    "not_supported",      # the measured effect does not beat its controls
    "confounded",         # a nuisance variable (position, length, step) explains the effect as well
    "inconclusive",       # not enough data or controls disagree
    "no_detectable_gain", # paired comparison whose CI lower bound is <= 0
    "gain",               # paired comparison whose CI lower bound is > 0
    "descriptive",        # the tool describes, it does not test a claim
)


@dataclass
class Control:
    name: str
    value: Any
    passed: bool | None
    threshold: Any = None
    detail: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "value": _clean(self.value), "threshold": _clean(self.threshold),
                "passed": self.passed, "detail": self.detail}


@dataclass
class Verdict:
    label: str
    rule: str
    reasons: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.label not in VERDICTS:
            raise ValueError(f"unknown verdict {self.label!r}")

    def to_dict(self) -> dict:
        return {"label": self.label, "rule": self.rule, "reasons": self.reasons}


@dataclass
class NextStep:
    tool: str
    why: str

    def to_dict(self) -> dict:
        return {"tool": self.tool, "why": self.why}


@dataclass
class ToolOutput:
    result: dict
    verdict: Verdict | None = None
    controls: list[Control] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    next_steps: list[NextStep] = field(default_factory=list)
    inputs: dict[str, str] = field(default_factory=dict)      # role -> handle id, hashed into evidence
    artifacts: list[str] = field(default_factory=list)        # paths written by the tool
    untrusted_fields: list[str] = field(default_factory=list) # result keys holding model- or data-originated text
    seed: int | None = None
    evidence_level: str = "observational"     # see EVIDENCE_LEVELS
    coverage: dict = field(default_factory=lambda: {"status": "complete"})


EVIDENCE_LEVELS = (
    "observational",   # read the model (inventory, activations, lens, top examples): what is there
    "correlational",   # a statistic relating internals to labels (probe AUC, feature-label association)
    "interventional",  # the model was changed (patch, steer, ablate, edit) and behavior was measured
    "held_out_interventional",  # interventional, on a split not used to choose the intervention
)
EVIDENCE_RANK = {k: i for i, k in enumerate(EVIDENCE_LEVELS)}


class ToolError(Exception):
    """A failure the agent can act on. `hint` says what to do; `next_tools` names the tools that help."""

    CODES = ("unknown_handle", "invalid_params", "incompatible", "resource_limit", "missing_dependency",
             "not_found", "precondition", "internal")

    RETRYABLE = ("resource_limit",)

    def __init__(self, code: str, message: str, hint: str = "", next_tools: list[str] | None = None):
        if code not in self.CODES:
            code = "internal"
        super().__init__(message)
        self.code, self.message, self.hint, self.next_tools = code, message, hint, next_tools or []
        self.retryable = code in self.RETRYABLE

    def to_dict(self, tool: str) -> dict:
        return {"ok": False, "tool": tool,
                "error": {"code": self.code, "message": self.message, "hint": self.hint, "next_tools": self.next_tools,
                          "retryable": self.retryable,
                          "do_not_repeat": self.code in ("invalid_params", "unknown_handle", "incompatible", "not_found")}}


def _clean(x: Any, nd: int = 6) -> Any:
    """JSON-safe, rounded copy. NaN and inf become strings so they survive JSON and stay visible."""
    try:
        import numpy as np
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().tolist()
        elif isinstance(x, np.ndarray):
            x = x.tolist()
        elif isinstance(x, np.generic):
            x = x.item()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return str(x)
        return round(x, nd)
    if isinstance(x, dict):
        return {str(k): _clean(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, nd) for v in x]
    return x


def clean(x: Any) -> Any:
    return _clean(x)


def digest(obj: Any) -> str:
    """Stable sha256 of a JSON-able object after rounding floats to 6 digits."""
    s = json.dumps(_clean(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()
