"""Denormal handling of the NeMo backend's onnxruntime session.

Invisible when wrong: recognition still works, it is only several times slower,
and only for models that happen to contain denormal weights.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from vendored_lib import bind as _bind_vendored_lib  # noqa: E402

_bind_vendored_lib()

from speech_to_phrase.backends import nemo  # noqa: E402


class _Input:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    """Stands in for onnxruntime.InferenceSession; keeps the options it got."""

    created: list = []

    def __init__(self, path, sess_options=None, providers=None) -> None:
        self.path = path
        self.options = sess_options
        self.providers = providers
        _FakeSession.created.append(self)

    def get_inputs(self):
        return [_Input("audio_signal"), _Input("length")]


@pytest.fixture(name="model_dir")
def model_dir_fixture(tmp_path, monkeypatch):
    """A model directory that loads without a real acoustic model."""
    import onnxruntime as ort

    (tmp_path / "tokens.json").write_text(json.dumps(["a", "b", "<blk>"]))
    (tmp_path / "model.onnx").write_bytes(b"")
    _FakeSession.created = []
    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
    return tmp_path


def test_session_treats_denormals_as_zero(model_dir):
    """Without this stt_de_citrinet_1024 is ~8x slower, with identical output."""
    nemo.NemoCtcModel(model_dir)

    options = _FakeSession.created[-1].options
    assert options.get_session_config_entry("session.set_denormal_as_zero") == "1"
