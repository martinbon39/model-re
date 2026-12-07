"""Tools: open and inventory models, list handles and results."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..envelope import NextStep, ToolError, ToolOutput
from ..models import inventory, load_model
from ..registry import TOOLS, tool
from ..workspace import Workspace
from .common import P, get_model


class OpenModel(P):
    source: str = Field(..., description="'tiny:gpt2' | 'tiny:llama' | 'tiny:qwen35-hybrid' (offline toy models), a local "
                                         "directory, or a Hugging Face repo id (needs allow_download=true unless cached).")
    name: str | None = Field(None, description="Handle name, e.g. 'base'. Default: auto (m1, m2...).")
    dtype: Literal["float32", "bfloat16", "float16", "auto"] = Field(
        "float32", description="Weights dtype. float32 is exact on CPU; bfloat16 halves memory on GPU but rounds small edits away.")
    device: str = Field("cpu", description="'cpu', 'cuda', 'cuda:0', or 'auto' to shard across all visible GPUs.")
    allow_download: bool = Field(False, description="Allow fetching from the Hugging Face Hub.")
    revision: str | None = Field(None, description="Pin a Hub revision (commit sha) so the run is reproducible.")


@tool("open_model", "models", OpenModel)
def open_model(ws: Workspace, p: OpenModel) -> ToolOutput:
    """Load a model and return its architecture map and weight hash. Start every investigation here.

    Use when: you need a model handle for any other tool. Opening the same source twice under two names gives two
    independent copies (useful as an untouched reference before editing).
    Returns: the handle, sha256 of the weights in memory, layer pattern (A = full attention, L = linear attention /
    Gated DeltaNet, S = state space), MLP kinds (dense / moe), vision tower path, tokenizer facts.
    Limitations: Hub models without a pinned revision are not reproducible; bfloat16 loading rounds weights edited
    later, so edits smaller than bf16 resolution vanish (see edit tools' realized-vs-intended report).
    """
    args = {"source": p.source, "dtype": p.dtype, "device": p.device, "allow_download": p.allow_download,
            "revision": p.revision}
    lm = load_model(**args)
    hid = ws.new_id("model", p.name)
    ws.put("model", hid, {"open_args": args, "source": lm.source, "lineage": []}, obj=lm, sha256=lm.weights_sha256())
    inv = inventory(lm)
    lim = []
    if not p.source.startswith("tiny:") and not p.revision and not lm.source.get("files_sha256"):
        lim.append("no revision pinned: the same id may resolve to different weights later")
    if inv["tied_embeddings"]:
        lim.append("input embeddings and output head are TIED: editing one edits the other (a merge or edit of "
                   "embed_tokens changes the unembedding too)")
    if p.source.startswith("tiny:"):
        lim.append("tiny random model: structure only, no learned behavior")
    return ToolOutput(
        result={"handle": hid, "weights_sha256": lm.weights_sha256(), **inv},
        inputs={"model": hid}, limitations=lim,
        next_steps=[NextStep("model_inventory", "per-layer map and site names (detail=true)"),
                    NextStep("make_dataset", "build contexts to run the model on")])


class Inventory(P):
    model: str = Field(..., description="Model handle, e.g. 'model:base' or 'base'.")
    detail: bool = Field(False, description="Include the per-layer table (module paths, mixer kind, MLP kind) and the full config.")


@tool("model_inventory", "models", Inventory, read_only=True)
def model_inventory(ws: Workspace, p: Inventory) -> ToolOutput:
    """Architecture map of an opened model: layer types, sites you can hook, parameter budget, tokenizer facts.

    Use when: choosing sites for capture/steering/patching, or checking whether a model is hybrid (Gated DeltaNet +
    attention), MoE, or has a vision tower. Site names: embed, L{i}.resid_pre, L{i}.resid_post, L{i}.mixer_out
    (attention or DeltaNet output), L{i}.mlp_out, L{i}.mlp_hidden (input of the MLP down projection = neurons),
    final_norm. Negative layer indices count from the end (L-1.resid_post).
    """
    lm = get_model(ws, p.model)
    inv = inventory(lm, detail=p.detail)
    lim = ["mlp_hidden is unavailable on MoE layers (expert routing); use mlp_out"] if inv["mlp_kinds"].get("moe") else []
    if inv["mixer_kinds"].get("linear_attention"):
        lim.append("linear-attention (DeltaNet) layers carry a recurrent state: an intervention at position t also "
                   "changes every later position through the state, not only through attention")
    return ToolOutput(result={"handle": ws.get(p.model, 'model').id, "sites_total": len(lm.arch.sites()), **inv},
                      inputs={"model": ws.get(p.model, 'model').id}, limitations=lim)


class ListHandles(P):
    kind: str | None = Field(None, description="Filter by kind: model, dataset, acts, direction, probe, sae, scores, prereg, unknown.")


@tool("list_handles", "session", ListHandles, read_only=True)
def list_handles(ws: Workspace, p: ListHandles) -> ToolOutput:
    """List the named objects in this workspace (models, datasets, activation caches, directions, probes...).

    Use when: you lost track of names, or resume a session. Handles persist on disk across processes.
    """
    hs = ws.list(p.kind)
    return ToolOutput(result={"workspace": str(ws.root), "handles": [
        {"id": h.id, "kind": h.kind, "sha256": h.sha256, "created": h.created,
         "summary": {k: v for k, v in h.meta.items() if k in ("n", "sites", "position", "kind", "source", "parent", "dim", "site", "description")}}
        for h in hs]})


class DropHandle(P):
    handle: str = Field(..., description="Handle to forget (frees memory; artifacts on disk stay for the ledger).")


@tool("drop_handle", "session", DropHandle)
def drop_handle(ws: Workspace, p: DropHandle) -> ToolOutput:
    """Forget a handle and free its memory. Artifacts and ledger entries are kept, so past results stay auditable.

    Use when: a large model or cache is no longer needed (GPU memory), or a name must be reused.
    """
    hid = p.handle
    if ":" not in hid:  # a bare name, as every other tool accepts it
        matches = [h.id for h in ws.list() if h.id.split(":", 1)[1] == hid]
        if len(matches) > 1:
            raise ToolError("invalid_params", f"{hid!r} names several handles: {matches}",
                            hint="give the full handle, e.g. " + matches[0], next_tools=["list_handles"])
        hid = matches[0] if matches else hid
    if not ws.drop(hid):
        raise ToolError("unknown_handle", f"no handle {p.handle!r}",
                        hint=f"known handles: {[h.id for h in ws.list()][:20]}", next_tools=["list_handles"])
    return ToolOutput(result={"dropped": hid})


class ListResults(P):
    tool: str | None = Field(None, description="Only results of this tool.")
    last: int = Field(20, description="How many of the most recent results.")


@tool("list_results", "rigor", ListResults, read_only=True)
def list_results(ws: Workspace, p: ListResults) -> ToolOutput:
    """List past results from the evidence ledger: id, tool, verdict, key inputs.

    Use when: citing a result in a report (by result_id), or before audit_result to find what was run and in what order.
    """
    rows = [r for r in ws.ledger() if p.tool is None or r["tool"] == p.tool][-p.last:]
    return ToolOutput(result={"results": [
        {"result_id": r["result_id"], "tool": r["tool"], "verdict": r["verdict"]["label"],
         "started": r["evidence"]["started"],
         "inputs": {k: v.get("handle") for k, v in r["evidence"]["inputs"].items()}} for r in rows]})


class ListTools(P):
    family: str | None = Field(None, description="Filter by family (models, data, capture, lens, probes, directions, causal, neurons, sae, weights, edits, eval, rigor, session).")


@tool("list_tools", "session", ListTools, read_only=True)
def list_tools(ws: Workspace, p: ListTools) -> ToolOutput:
    """List the tools by family with their one-line purpose and whether they return a verdict on a claim.

    Use when: unsure which tool answers a question. Families follow an investigation: models, data, capture, lens,
    probes, directions, causal, neurons, sae, weights, edits, eval, rigor.
    """
    rows = [{"name": s.name, "family": s.family, "purpose": s.description.split("\n")[0], "claims": s.claims}
            for s in TOOLS.values() if p.family is None or s.family == p.family]
    return ToolOutput(result={"tools": rows})
