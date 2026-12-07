import os
import sys
import warnings

import pytest

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")

import modelre  # noqa: E402

modelre.load_tools()


@pytest.fixture
def ws(tmp_path):
    from modelre.workspace import Workspace
    return Workspace(tmp_path / "ws")


@pytest.fixture
def call(ws):
    from modelre.registry import call as _call

    def c(name, args, ok=True):
        env = _call(ws, name, args)
        if ok:
            assert env["ok"], f"{name} failed: {env.get('error')}"
        return env
    return c
