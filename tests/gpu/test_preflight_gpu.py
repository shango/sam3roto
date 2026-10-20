"""FR-APP-01 on the GPU box: every preflight check passes with the real engine runtime."""

import pytest

from sam3roto.core import preflight as pf
from sam3roto.core import weights as W
from sam3roto.rpc.client import engine_preflight

pytestmark = pytest.mark.gpu


def test_preflight_passes_on_this_machine() -> None:
    info = engine_preflight(["--adapter", "sam3"])
    assert info.get("cuda") is True, info
    checks = pf.check_all(pf.run_command, lambda: info)
    assert [c.state for c in checks] == [pf.PASS] * 4, checks
    assert W.verify().ok
