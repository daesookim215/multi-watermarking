"""Adapters for the pinned upstream image watermark APIs."""

from typing import Protocol

import torch
import videoseal
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from trustmark import TrustMark

from errors import ExperimentError
from images import to_image
from settings import TrustMarkSettings
from watermark_types import Decoded, RawDecoded


class Watermark(Protocol):
    name: str
    payload_length: int

    def embed(self, image: Image.Image, bits: str) -> Image.Image: ...

    def decode(self, image: Image.Image) -> Decoded: ...


class TrustMarkWatermark:
    name = "trustmark"
    raw_length = 100
    default_strength = 1.0

    def __init__(self, device: str, settings: TrustMarkSettings, *, load_remover: bool = False) -> None:
        self.model = TrustMark(
            model_type=settings.model_variant,
            encoding_type=TrustMark.Encoding.BCH_5,
            device=device,
            verbose=False,
            loadRemover=load_remover,
        )
        if self.model.encoder is None or self.model.decoder is None:
            raise ExperimentError("TrustMark model download/load failed")
        self.payload_length = int(self.model.schemaCapacity())
        if self.payload_length != 61:
            raise ExperimentError(f"Expected BCH_5 capacity 61, got {self.payload_length}")

    @torch.inference_mode()
    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        return self.model.encode(image, bits, MODE="binary", WM_STRENGTH=strength).convert("RGB")

    def raw_reference(self, bits: str) -> str:
        # TrustMark 0.9.2 python/trustmark/trustmark.py: encode ->
        # ecc.encode_binary([string_secret]); datalayer.py: process_encode.
        # 61 data + 35 BCH + 4 version bits, deterministic at full capacity.
        packet = self.model.ecc.encode_binary([bits])
        if packet.shape != (1, self.raw_length):
            raise ExperimentError(f"Unexpected TrustMark codeword: {packet.shape}")
        return "".join(str(int(bit)) for bit in packet[0])

    @torch.inference_mode()
    def remove_watermark(self, image: Image.Image) -> Image.Image:
        return self.model.remove_watermark(image, WM_STRENGTH=1.0).convert("RGB")

    @torch.inference_mode()
    def decode_raw(self, image: Image.Image) -> RawDecoded:
        # Source: https://github.com/adobe/trustmark/blob/main/python/trustmark/trustmark.py
        # (setup.py declares 0.9.2), decode -> subimage_decode, line 418:
        # (self.decoder.decoder(stego) > 0), then ecc.decode_bitstream.
        # Capture BEFORE threshold/ECC while invoking upstream decode unchanged.
        # Thus upstream owns resize (Q decoder: 245, encoder: 256), ROI/crop,
        # bilinear sampling and [-1,1] normalization; no guessed preprocessing.
        logits: list[torch.Tensor] = []

        def capture(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            logits.append(output.detach())

        with self.model.decoder.decoder.register_forward_hook(capture):
            native = self.decode(image)
        if len(logits) != 1 or logits[0].shape != (1, self.raw_length):
            raise ExperimentError("Expected exactly one 100-logit TrustMark decoder output")
        if not bool(torch.isfinite(logits[0]).all()):
            raise ExperimentError("Nonfinite TrustMark decoder output")
        bits = "".join(str(int(bit)) for bit in (logits[0][0] > 0).cpu().tolist())
        return RawDecoded(bits, native)

    @torch.inference_mode()
    def decode(self, image: Image.Image) -> Decoded:
        bits, detected, _schema = self.model.decode(image, MODE="binary")
        return Decoded(bool(detected), bits or "")


class VideoSealWatermark:
    name = "videoseal"
    raw_length = 256

    def __init__(self, device: str) -> None:
        self.device = device
        self.model = videoseal.load("videoseal").eval().to(device)
        self.model.chunk_size = 1
        # Pinned 870ca7f: videoseal/models/wam.py __init__/embed and
        # videoseal/models/blender.py Blender.__init__/additive_blend.
        # https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/videoseal/models/blender.py
        self.default_strength = float(self.model.blender.scaling_w)
        self.payload_length = int(self.model.get_random_msg(1).shape[-1])
        if self.payload_length != 256:
            raise ExperimentError(f"Expected default VideoSeal 256 bits, got {self.payload_length}")

    def tensor(self, image: Image.Image) -> torch.Tensor:
        return pil_to_tensor(image).unsqueeze(0).to(self.device, torch.float32) / 255.0

    @torch.inference_mode()
    def embed(self, image: Image.Image, bits: str, strength: float | None = None) -> Image.Image:
        message = torch.tensor([[int(bit) for bit in bits]], device=self.device).float()
        previous = self.model.blender.scaling_w
        self.model.blender.scaling_w = self.default_strength if strength is None else strength
        try:
            output = self.model.embed(self.tensor(image), msgs=message, is_video=False)
        finally:
            self.model.blender.scaling_w = previous
        array = output["imgs_w"][0].detach().cpu().permute(1, 2, 0).numpy()
        return to_image(array)

    def raw_reference(self, bits: str) -> str:
        return bits

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        native = self.decode(image)
        return RawDecoded(native.bits, native)

    @torch.inference_mode()
    def decode(self, image: Image.Image) -> Decoded:
        predictions = self.model.detect(self.tensor(image), is_video=False)["preds"][0]
        if predictions.shape != (self.payload_length + 1,):
            raise ExperimentError(f"Unexpected default model predictions: {predictions.shape}")
        # Official README: bits are preds[1:] > 0 (zero-logit threshold).
        # Official docs/torchscript.md: channel 0 is unused. There is NO official
        # presence threshold. Return its raw score and detected=None; metrics.py
        # optionally supplies explicitly labeled known-message verification.
        bits = "".join(str(int(bit)) for bit in (predictions[1:] > 0).cpu().tolist())
        return Decoded(None, bits, float(predictions[0].item()))
