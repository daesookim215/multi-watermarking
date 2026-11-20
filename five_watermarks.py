"""Additional FairWatermark adapters using the pinned upstream implementations."""

from pathlib import Path
from typing import Final, Literal

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from imwatermark import WatermarkDecoder, WatermarkEncoder
from PIL import Image
from videoseal.models.baselines import build_baseline

from errors import ExperimentError
from images import to_array, to_image
from watermark_types import Decoded, RawDecoded
from wm import VideoSealWatermark

BASELINE_REPO: Final = "tangtianzhong/img-wm-torchscript"
BASELINE_REVISION: Final = "845dc751783db2a03a4b14ea600b0a4a9aba89aa"
BASELINE_FILES: Final = {
    "hidden": ("hidden_encoder_48b.pt", "hidden_decoder_48b.pt"),
    "mbrs": ("hidden_encoder_48b.pt", "mbrs_256_m256_encoder.pt", "mbrs_256_m256_decoder.pt"),
}


class BaselineWatermark(VideoSealWatermark):
    """Reuse VideoSeal's resize/residual/blend path, with absolute scaling_w."""

    def __init__(self, device: str, name: Literal["hidden", "mbrs"]) -> None:
        self.name = name
        self.device = device
        # build_baseline uses these exact relative paths (including its unconditional
        # hidden encoder assertion). local_dir never touches VideoSeal's own files.
        for filename in BASELINE_FILES[name]:
            hf_hub_download(BASELINE_REPO, filename, revision=BASELINE_REVISION,
                            local_dir=str(Path("ckpts")))
        self.model = build_baseline(name, img_size=256, chunk_size=1).eval().to(device)
        self.payload_length = {"hidden": 48, "mbrs": 256}[name]
        self.raw_length = self.payload_length
        if self.model.get_random_msg(1).shape != (1, self.payload_length):
            raise ExperimentError(f"{name}: unexpected baseline message length")
        self.default_strength = float(self.model.blender.scaling_w)

    @torch.inference_mode()
    def decode_raw(self, image: Image.Image) -> RawDecoded:
        predictions = self.model.detect(self.tensor(image), is_video=False)["preds"][0]
        if predictions.shape != (self.raw_length + 1,) or not bool(torch.isfinite(predictions).all()):
            raise ExperimentError(f"{self.name}: invalid baseline predictions {predictions.shape}")
        bits = "".join(str(int(bit)) for bit in (predictions[1:] > 0).cpu().tolist())
        return RawDecoded(bits, Decoded(None, bits))


class DwtDctSvdWatermark:
    name = "dwt_dct_svd"
    payload_length = 48
    raw_length = 48
    default_strength = 1.0

    def raw_reference(self, bits: str) -> str:
        return bits

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        encoder = WatermarkEncoder()
        encoder.set_watermark("bits", [int(bit) for bit in bits])
        # imwatermark expects OpenCV BGR uint8, not PIL RGB.
        bgr = np.asarray(image)[:, :, ::-1].copy()
        marked = encoder.encode(bgr, "dwtDctSvd")[:, :, ::-1]
        original = to_array(image)
        residual = marked.astype(np.float64) / 255.0 - original
        return to_image(original + strength * residual)

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        bgr = np.asarray(image)[:, :, ::-1].copy()
        values = WatermarkDecoder("bits", self.raw_length).decode(bgr, "dwtDctSvd")
        if len(values) != self.raw_length or not np.isin(values, [0, 1]).all():
            raise ExperimentError("dwt_dct_svd: expected 48 raw binary bits")
        bits = "".join(str(int(bit)) for bit in values)
        return RawDecoded(bits, Decoded(None, bits))
