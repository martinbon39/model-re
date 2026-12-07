"""A6: the MCP server runs over stdio and a real MCP client can open a model and call tools."""
import json
import os
import sys

import anyio
import pytest

pytest.importorskip("mcp")


def test_stdio_roundtrip(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "modelre.mcp_server", "--workspace", str(tmp_path / "ws")],
                                   env={**os.environ, "HF_HUB_OFFLINE": "1"})

    async def run():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                init = await s.initialize()
                assert "untrusted" in (init.instructions or "")
                tools = (await s.list_tools()).tools
                names = {t.name for t in tools}
                assert {"open_model", "train_probe", "steer", "audit_result"} <= names
                ro = {t.name: getattr(t.annotations, "read_only_hint", None) if hasattr(t.annotations, "read_only_hint") else t.annotations.readOnlyHint for t in tools}
                assert ro["model_inventory"] and not ro["edit_rank_one"]
                res = await s.call_tool("open_model", {"source": "tiny:qwen35-hybrid", "name": "h"})
                env = json.loads(res.content[0].text)
                assert env["ok"] and env["result"]["layer_pattern"] == "LLLALLLA"
                res = await s.call_tool("model_inventory", {"model": "h"})
                assert json.loads(res.content[0].text)["ok"]
                res = await s.call_tool("model_inventory", {"model": "nope"})
                err = json.loads(res.content[0].text)
                assert err["ok"] is False and err["error"]["code"] == "unknown_handle"
    anyio.run(run)


def test_cli_roundtrip(tmp_path):
    from modelre.cli import main
    ws = str(tmp_path / "ws")
    assert main(["--workspace", ws, "call", "open_model", '{"source": "tiny:gpt2", "name": "g"}']) == 0
    assert main(["--workspace", ws, "call", "model_inventory", '{"model": "g"}']) == 0
    assert main(["--workspace", ws, "call", "model_inventory", '{"model": "zz"}']) == 1
    assert main(["schema", "steer"]) == 0
