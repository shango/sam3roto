"""PRD 3 (pinned sam3): sam3 imports through the compat shim and finds its bundled vocab."""

from pathlib import Path

import pytest

from sam3roto.engine.sam3_compat import load_model_builder, resource_filename

pytestmark = pytest.mark.gpu


def test_sam3_model_builder_imports() -> None:
    builder = load_model_builder()
    assert hasattr(builder, "build_sam3_multiplex_video_predictor")


def test_sam3_bpe_vocab_resolves() -> None:
    load_model_builder()
    assert Path(resource_filename("sam3", "assets/bpe_simple_vocab_16e6.txt.gz")).is_file()
