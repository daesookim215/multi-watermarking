from dataclasses import dataclass
from typing import Protocol

from PIL import Image


@dataclass(frozen=True, slots=True)
class Decoded:
    detected: bool | None
    bits: str
    score: float | None = None


@dataclass(frozen=True, slots=True)
class RawDecoded:
    bits: str
    native: Decoded


class FairWatermark(Protocol):
    name: str
    payload_length: int
    raw_length: int
    default_strength: float

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image: ...

    def raw_reference(self, bits: str) -> str: ...

    def decode_raw(self, image: Image.Image) -> RawDecoded: ...
