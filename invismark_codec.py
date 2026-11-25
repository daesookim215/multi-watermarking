"""InvisMark (Microsoft, WACV 2025) through the official code and paper checkpoint.

The official repository is not a package: its modules are named `model`, `utils`
and `configs`, and the checkpoint pickles `configs.ModelConfig`. They are imported
with the repository first on sys.path and then removed from sys.modules again, so
they never shadow this project's own `configs` directory.

Embedding follows the official apply_watermark.py: encode at the model resolution
(256x256), upsample the residual to the image size and add it, scaled by the
calibrated strength. Raw bits are the extractor's sigmoid outputs thresholded at 0.5
(no BCH decoding), matching the raw-bit test used for every other scheme.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from errors import ExperimentError
from watermark_types import Decoded, RawDecoded

_OFFICIAL_MODULES = ("configs", "model", "utils")


def _load_official(repo: Path, checkpoint: Path):
    saved = {name: sys.modules.pop(name) for name in _OFFICIAL_MODULES if name in sys.modules}
    sys.path.insert(0, str(repo))
    try:
        model = importlib.import_module("model")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    finally:
        sys.path.remove(str(repo))
        for name in _OFFICIAL_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return model, state


class InvisMarkWatermark:
    name = "invismark"
    default_strength = 1.0

    def __init__(self, device: str, repo: Path, checkpoint: Path) -> None:
        if not checkpoint.is_file():
            raise ExperimentError(f"invismark: checkpoint not found at {checkpoint}")
        model, state = _load_official(repo, checkpoint)
        self.device = device
        self.config = state["config"]
        self.encoder = model.Encoder(self.config).to(device).eval()
        self.encoder.load_state_dict(state["encoder_state_dict"], strict=True)
        self.extractor = model.Extractor(self.config).to(device).eval()
        self.extractor.load_state_dict(state["decoder_state_dict"], strict=True)
        self.shape = tuple(self.config.image_shape)
        self.payload_length = int(self.config.num_encoded_bits)
        self.raw_length = self.payload_length

    def raw_reference(self, bits: str) -> str:
        return bits

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _resize(self, tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False, antialias=True)

    @torch.inference_mode()
    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        if len(bits) != self.payload_length:
            raise ExperimentError(f"invismark: expected {self.payload_length} bits, got {len(bits)}")
        secret = torch.tensor([[float(b) for b in bits]], device=self.device)
        original = self._tensor(image)
        resized = self._resize(original, self.shape)
        residual = self.encoder(resized, secret) - resized
        if original.shape[-2:] != self.shape:
            residual = self._resize(residual, tuple(original.shape[-2:]))
        marked = torch.clamp(original + strength * residual, -1.0, 1.0)
        array = ((marked[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().clip(0, 255)
        return Image.fromarray(array.astype(np.uint8))

    @torch.inference_mode()
    def decode_raw(self, image: Image.Image) -> RawDecoded:
        probs = self.extractor(self._resize(self._tensor(image), self.shape))[0]
        if probs.shape != (self.raw_length,) or not bool(torch.isfinite(probs).all()):
            raise ExperimentError(f"invismark: invalid extractor output {tuple(probs.shape)}")
        bits = "".join("1" if p >= 0.5 else "0" for p in probs.cpu().tolist())
        return RawDecoded(bits, Decoded(None, bits))
