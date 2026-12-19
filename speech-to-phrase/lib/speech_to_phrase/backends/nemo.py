"""NeMo CTC backend via onnxruntime.

The exported ONNX takes log-mel features (``audio_signal`` ``[B, 80, T]``) plus a
``length`` and returns ``logprobs`` (already log-softmax). The mel preprocessor
is reproduced in :mod:`speech_to_phrase.features`.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np

from ..features import MelFeaturizer
from ..tokenizer import SubwordTokenizer
from .base import AcousticModel


def _find_onnx(model_dir: Path) -> Path:
    onnx_files = sorted(model_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx model found in {model_dir}")
    return onnx_files[0]


class NemoCtcModel(AcousticModel):
    def __init__(
        self,
        model_dir: Path,
        onnx_path: Optional[Path] = None,
        spm_model: Optional[Path] = None,
        providers: Optional[List[str]] = None,
        num_threads: int = 4,
    ):
        import onnxruntime as ort

        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")

        model_dir = Path(model_dir)
        tokens_path = model_dir / "tokens.json"
        if not tokens_path.exists():
            tokens_path = model_dir / "tokens.txt"
        if spm_model is None:
            for candidate in model_dir.glob("*.model"):
                spm_model = candidate
                break
        self.tokenizer = SubwordTokenizer.from_model_dir(tokens_path, spm_model)

        if onnx_path is None:
            onnx_path = _find_onnx(model_dir)
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = num_threads
        # Treat denormal floats as zero. An exported model can carry denormal
        # weights -- stt_de_citrinet_1024 has 3.8 million of them, 2.7% of the
        # model -- and on x86 every multiply-add that touches one leaves the
        # fast path for a microcode assist. That model runs about 8x slower
        # without this, for log-probabilities that are identical to the last
        # bit: a value below 1e-38 never changes a float32 sum of ordinary ones.
        options.add_session_config_entry("session.set_denormal_as_zero", "1")
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=options,
            providers=providers or ["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        self._signal_name = inputs[0].name
        self._length_name = inputs[1].name
        self._featurizer = MelFeaturizer()

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        feats = self._featurizer(audio)  # [n_mels, T]
        signal = feats[np.newaxis, :, :]
        length = np.array([feats.shape[1]], dtype=np.int64)
        out = self._session.run(
            None, {self._signal_name: signal, self._length_name: length}
        )[0]
        return np.ascontiguousarray(out[0], dtype=np.float32)  # [T, V]
