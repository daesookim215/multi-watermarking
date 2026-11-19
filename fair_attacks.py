"""The fair experiment's in-memory attack grid, independent of legacy attacks."""

from dataclasses import dataclass
from enum import StrEnum
from io import BytesIO
from math import sqrt
from typing import Final, assert_never

from PIL import Image, ImageFilter

from images import SIZE


class Transform(StrEnum):
    NONE = "none"
    JPEG = "jpeg"
    RESIZE = "resize"
    CROP = "crop"
    BLUR = "blur"
    ROTATE = "rotate"


@dataclass(frozen=True, slots=True)
class FairAttack:
    name: str
    transform: Transform
    value: float = 0
    resize_back: bool = False


ATTACKS: Final = (
    FairAttack("none", Transform.NONE),
    *(FairAttack(f"jpeg_q{q}", Transform.JPEG, q) for q in (90, 70, 50, 30, 20, 10, 5)),
    *(FairAttack(f"resize_{s}_back", Transform.RESIZE, s) for s in (0.75, 0.5, 0.25, 0.125, 0.0625)),
    *(FairAttack(f"crop_area_{a}_{'back' if back else 'only'}", Transform.CROP, a, back)
      for a in (0.9, 0.75, 0.6, 0.5, 0.4, 0.25, 0.1) for back in (True, False)),
    *(FairAttack(f"blur_sigma_{s:.1f}", Transform.BLUR, s) for s in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)),
    *(FairAttack(f"rotation_{a}", Transform.ROTATE, a) for a in (2, 5, 10, 15, 30, 45)),
)


def apply_fair_attack(image: Image.Image, attack: FairAttack) -> Image.Image:
    match attack.transform:
        case Transform.NONE:
            return image.copy()
        case Transform.JPEG:
            with BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=int(attack.value), subsampling=2)
                buffer.seek(0)
                with Image.open(buffer) as decoded:
                    return decoded.convert("RGB")
        case Transform.RESIZE:
            side = round(SIZE * attack.value)
            return image.resize((side, side), Image.Resampling.LANCZOS).resize(
                (SIZE, SIZE), Image.Resampling.LANCZOS
            )
        case Transform.CROP:
            side = round(SIZE * sqrt(attack.value))
            left = (SIZE - side) // 2
            cropped = image.crop((left, left, left + side, left + side))
            return cropped.resize((SIZE, SIZE), Image.Resampling.LANCZOS) if attack.resize_back else cropped
        case Transform.BLUR:
            return image.filter(ImageFilter.GaussianBlur(radius=attack.value))
        case Transform.ROTATE:
            return image.rotate(attack.value, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(0, 0, 0))
        case unreachable:
            assert_never(unreachable)
