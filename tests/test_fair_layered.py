import csv
import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fair_layered import LAYERED_ATTACKS, Layer, LayeredEvaluation, embed_conditions
from fair_layered_records import LayeredPair, LayeredRecorder, write_summary
from fair_quality import CalibrationSet
from fair_records import FairContext, Reading, Reference
from images import to_array, to_image
from settings import Config, FairSettings, Scenario
from watermark_types import Decoded, RawDecoded


class PixelWatermark:
    """A small CPU codec: independent channels, with optional cross-channel erasure."""

    default_strength = 1.0

    def __init__(self, channel: int, erase: bool = False) -> None:
        self.channel = channel
        self.erase = erase
        self.name = ("trustmark", "videoseal")[channel]
        self.payload_length = (61, 256)[channel]
        self.raw_length = (100, 256)[channel]

    def raw_reference(self, bits: str) -> str:
        return bits + ("01" * self.raw_length)[:self.raw_length - len(bits)]

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        array = np.array(image)
        if self.erase:
            array[0, :256, 1 - self.channel] = 0
        array[0, :self.raw_length, self.channel] = [255 * int(b) for b in self.raw_reference(bits)]
        return Image.fromarray(array)

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        bits = "".join(str(int(p > 127)) for p in np.asarray(image)[0, :self.raw_length, self.channel])
        return RawDecoded(bits, Decoded(False, bits[:self.payload_length]))


@pytest.mark.parametrize("erase", [False, True])
def test_three_image_two_attack_cpu_evaluation_pairs_detectors_and_exports(tmp_path: Path, erase: bool) -> None:
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for path in paths:
        Image.new("RGB", (512, 512), (80, 90, 100)).save(path)
    config = Config(scenario=Scenario.FAIR_LAYERED, n_images=4, image_dir=tmp_path,
                    fair=FairSettings(calibration_images=1, search_iterations=1))
    tm, vs = PixelWatermark(0, erase), PixelWatermark(1, erase)
    calibration = CalibrationSet(config, (paths[0],))
    # Actual fair calibration and attacks; only model inference is replaced.
    attacks = tuple(a for a in LAYERED_ATTACKS if a.name in {"none", "jpeg_q50"})
    evaluation = LayeredEvaluation(config, (tm, vs),
                                   (calibration.calibrate(tm), calibration.calibrate(vs)), attacks)

    recorder = evaluation.evaluate(paths)
    aggregates = recorder.aggregates()
    recorder.write_csv(tmp_path / "per_image.csv")
    write_summary(tmp_path / "summary.md", aggregates)

    assert len(recorder.pairs) == 24
    assert len(aggregates) == 8
    cells = {(r.condition, r.attack): r for r in aggregates}
    for row in aggregates:
        assert row.n == row.tm_verified.n == row.vs_verified.n == row.both_verified.n == 3
    # Single-condition absent decoders use their own references, not the embedded message.
    assert cells["tm_only", "none"].tm_verified.rate == 1
    assert cells["tm_only", "none"].vs_verified.rate == 0
    assert cells["vs_only", "none"].tm_verified.rate == 0
    assert cells["vs_only", "none"].vs_verified.rate == 1
    assert cells["tm_then_vs", "none"].vs_verified.rate == 1
    assert cells["vs_then_tm", "none"].tm_verified.rate == 1
    for condition in ("tm_then_vs", "vs_then_tm"):
        assert cells[condition, "none"].both_verified.rate == (0 if erase else 1)
    for row in recorder.fair["tm_only"].aggregates():
        assert row.empirical_fpr_1e3.successes == 0
    with (tmp_path / "per_image.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert {r["image_index"] for r in rows} == {"1", "2", "3"}
    assert all((r["both_verified"] == "True") == (r["tm_verified"] == r["vs_verified"] == "True") for r in rows)
    assert len(json.loads(json.dumps([asdict(r) for r in aggregates], allow_nan=False))) == 8


class ArithmeticWatermark(PixelWatermark):
    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        # Fractional levels force the intermediate uint8 boundary to matter.
        array = to_array(image)
        return to_image(array + 0.5 / 255) if self.channel == 0 else to_image(array * 2)


def test_stacked_order_uses_quantized_first_layer_and_preserves_original() -> None:
    original = Image.new("RGB", (512, 512), (11, 11, 11))
    reference = Reference("1", "1", "0")
    layers = (Layer(ArithmeticWatermark(0), reference, 1), Layer(ArithmeticWatermark(1), reference, 1))

    images = embed_conditions(original, layers)

    assert images.tm_only.getpixel((0, 0)) == (12, 12, 12)
    assert images.vs_only.getpixel((0, 0)) == (22, 22, 22)
    assert images.tm_then_vs.getpixel((0, 0)) == (24, 24, 24)
    assert images.vs_then_tm.getpixel((0, 0)) == (22, 22, 22)
    assert original.getpixel((0, 0)) == (11, 11, 11)
    with BytesIO() as buffer:
        images.tm_only.save(buffer, format="PNG")
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            assert np.array_equal(np.asarray(decoded), np.asarray(images.tm_only))


def test_both_rate_counts_paired_successes_instead_of_multiplying_marginals() -> None:
    recorder = LayeredRecorder(0)
    for condition, fair in recorder.fair.items():
        for index in range(3):
            for method, length, success in (("trustmark", 100, index < 2),
                                             ("videoseal", 256, index > 0)):
                bits = "1" * length if success else "0" * length
                decoded = RawDecoded(bits, Decoded(False, ""))
                control = RawDecoded("0" * length, Decoded(False, ""))
                fair.record(FairContext(index, f"{index}.png", "psnr_matched", method, "none", 512, 512),
                            Reference("1" * length, "1" * length, "1" * length),
                            Reading(decoded, control, 42))
            recorder.pairs.append(LayeredPair(condition, fair.rows[-2], fair.rows[-1]))

    aggregates = recorder.aggregates()

    for row in aggregates:
        assert row.tm_verified.rate == row.vs_verified.rate == pytest.approx(2 / 3)
        assert row.both_verified.rate == pytest.approx(1 / 3)
        assert row.both_verified.successes == 1
