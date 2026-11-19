from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fair_attacks import ATTACKS, apply_fair_attack
from fair_outputs import write_summary
from fair_records import FairContext, FairRecorder, Reading, Reference
from settings import FairSettings, load_config
from watermark_types import Decoded, RawDecoded


def test_tenth_area_crop_keeps_center_pixels() -> None:
    rng = np.random.default_rng(17)
    pixels = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    attack = next(attack for attack in ATTACKS if attack.name == "crop_area_0.1_only")

    result = apply_fair_attack(Image.fromarray(pixels), attack)

    assert 162**2 / 512**2 == pytest.approx(0.1, abs=0.0002)
    assert np.array_equal(np.asarray(result), pixels[175:337, 175:337])


def test_rotation_45_keeps_canvas_and_fills_corners_black() -> None:
    image = Image.new("RGB", (512, 512), (120, 160, 200))
    attack = next(attack for attack in ATTACKS if attack.name == "rotation_45")

    result = apply_fair_attack(image, attack)

    assert result.getpixel((256, 256)) == (120, 160, 200)
    for corner in ((0, 0), (511, 0), (0, 511), (511, 511)):
        assert result.getpixel(corner) == (0, 0, 0)
    # A 45-degree rotation retains ~82.84% of a solid square on this canvas.
    retained = np.count_nonzero(np.asarray(result)[:, :, 0]) / 512**2
    assert retained == pytest.approx(0.8284, abs=0.003)


def test_quality_points_default_and_node_override() -> None:
    assert FairSettings().quality_points == ("default", "psnr_matched")
    assert load_config(Path("config.yaml")).fair.quality_points == ("psnr_matched",)


@pytest.mark.parametrize("points", [[], ["unknown"], ["default", "default"]])
def test_quality_points_reject_empty_unknown_and_duplicate_values(points: list[str]) -> None:
    with pytest.raises(ValueError):
        FairSettings.model_validate({"quality_points": points})


def test_summary_contains_only_evaluated_quality_points(tmp_path: Path) -> None:
    recorder = FairRecorder(0)
    for method in ("trustmark", "videoseal"):
        context = FairContext(32, "image.png", "psnr_matched", method, "none", 512, 512)
        raw = RawDecoded("1" * 100, Decoded(True, "1" * 61))
        recorder.record(context, Reference("1" * 61, "1" * 100, "0" * 100), Reading(raw, raw, 42))

    write_summary(tmp_path / "summary.md", recorder.aggregates())

    summary = (tmp_path / "summary.md").read_text()
    assert "## default" not in summary
    assert "## psnr_matched" in summary
    assert summary.count("100.0%") == 2
