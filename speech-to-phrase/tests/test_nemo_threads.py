"""How many threads the NeMo backend asks onnxruntime for.

Too many is invisible when wrong: recognition still works, it is only slower,
and only on machines with fewer CPUs than threads.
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


def _limit_cpus(monkeypatch, count: int) -> None:
    monkeypatch.setattr(
        nemo.os, "sched_getaffinity", lambda _pid: set(range(count)), raising=False
    )


@pytest.mark.parametrize(
    ("cpus", "expected"), [(1, 1), (2, 2), (3, 3), (4, 4), (8, 4), (64, 4)]
)
def test_default_threads_follow_available_cpus(monkeypatch, cpus, expected):
    _limit_cpus(monkeypatch, cpus)

    assert nemo.default_num_threads() == expected


def test_default_threads_without_affinity_support(monkeypatch):
    """Not every platform has sched_getaffinity; cpu_count may also be None."""
    monkeypatch.delattr(nemo.os, "sched_getaffinity", raising=False)

    monkeypatch.setattr(nemo.os, "cpu_count", lambda: 2)
    assert nemo.default_num_threads() == 2

    monkeypatch.setattr(nemo.os, "cpu_count", lambda: None)
    assert nemo.default_num_threads() == 1


def test_session_does_not_oversubscribe_a_small_machine(monkeypatch, model_dir):
    _limit_cpus(monkeypatch, 2)

    nemo.NemoCtcModel(model_dir)

    options = _FakeSession.created[-1].options
    assert options.intra_op_num_threads == 2
    assert options.inter_op_num_threads == 1


def test_explicit_thread_count_is_respected(monkeypatch, model_dir):
    _limit_cpus(monkeypatch, 2)

    nemo.NemoCtcModel(model_dir, num_threads=3)

    assert _FakeSession.created[-1].options.intra_op_num_threads == 3


def test_thread_count_must_be_positive(model_dir):
    with pytest.raises(ValueError):
        nemo.NemoCtcModel(model_dir, num_threads=0)
