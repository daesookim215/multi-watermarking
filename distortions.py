"""Ordinary edits mirroring the "minor modification" list of the California AI
Transparency Act (Cal. Bus. & Prof. Code 22757.1): brightness/contrast/colour,
sharpening, saturation, resizing/scaling, cropping and format conversion, plus a
mild blur. Every output is 512x512 RGB so decoders see the usual geometry."""

from __future__ import annotations

from PIL import Image, ImageEnhance, ImageFilter

from attacks import round_trip
from images import SIZE

DISTORTIONS = (
    "none",
    "jpeg_q90", "jpeg_q75", "jpeg_q50", "webp_q80",
    "resize_0.75", "resize_0.5",
    "crop_10pct", "crop_25pct",
    "brightness_+20", "brightness_-20", "contrast_+20", "contrast_-20",
    "saturation_x1.5", "sharpen", "blur_s1",
)

# Statutory category each edit stands for (format conversion covers JPEG/WebP).
CATEGORY = {
    "none": "reference", "jpeg_q90": "format", "jpeg_q75": "format", "jpeg_q50": "format",
    "webp_q80": "format", "resize_0.75": "resize", "resize_0.5": "resize",
    "crop_10pct": "crop", "crop_25pct": "crop", "brightness_+20": "brightness",
    "brightness_-20": "brightness", "contrast_+20": "contrast", "contrast_-20": "contrast",
    "saturation_x1.5": "saturation", "sharpen": "sharpen", "blur_s1": "blur (not listed)",
}


def _down_up(image: Image.Image, scale: float) -> Image.Image:
    side = round(SIZE * scale)
    return image.resize((side, side), Image.Resampling.LANCZOS).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def _center_crop(image: Image.Image, fraction: float) -> Image.Image:
    """Remove `fraction` of the side length (half from each edge), resize back."""
    side = round(SIZE * (1 - fraction))
    offset = (SIZE - side) // 2
    return image.crop((offset, offset, offset + side, offset + side)).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def apply_distortion(image: Image.Image, name: str) -> Image.Image:
    match name:
        case "none":
            return image.copy()
        case "jpeg_q90" | "jpeg_q75" | "jpeg_q50":
            return round_trip(image, "JPEG", int(name[-2:]))
        case "webp_q80":
            return round_trip(image, "WEBP", 80)
        case "resize_0.75":
            return _down_up(image, 0.75)
        case "resize_0.5":
            return _down_up(image, 0.5)
        case "crop_10pct":
            return _center_crop(image, 0.10)
        case "crop_25pct":
            return _center_crop(image, 0.25)
        case "brightness_+20":
            return ImageEnhance.Brightness(image).enhance(1.2)
        case "brightness_-20":
            return ImageEnhance.Brightness(image).enhance(0.8)
        case "contrast_+20":
            return ImageEnhance.Contrast(image).enhance(1.2)
        case "contrast_-20":
            return ImageEnhance.Contrast(image).enhance(0.8)
        case "saturation_x1.5":
            return ImageEnhance.Color(image).enhance(1.5)
        case "sharpen":
            return image.filter(ImageFilter.SHARPEN)
        case "blur_s1":
            return image.filter(ImageFilter.GaussianBlur(radius=1))
    raise ValueError(f"unknown distortion {name}")
