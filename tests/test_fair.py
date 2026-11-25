import csv
import json
from dataclasses import asdict
from math import isinf, sqrt
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.stats import binom

from errors import ExperimentError
from fair_attacks import ATTACKS, apply_fair_attack
from fair_outputs import write_csv, write_summary
from fair_quality import CalibrationSet, image_psnr
from fair_records import FairContext, FairRecorder, Reading, Reference
from fair_stats import binomial_tails, bootstrap_mean, match_score, wilson
from images import load_image, to_array, to_image
from messages import payload
from settings import Config, FairSettings, Scenario, load_config
from watermark_types import Decoded, RawDecoded


@pytest.mark.parametrize("n", [100, 256])
def test_binomial_tail_matches_scipy_and_both_alpha_boundaries(n: int) -> None:
    tails = binomial_tails(n)
    assert np.allclose(tails, binom.sf(np.arange(n + 1) - 1, n, 0.5), rtol=1e-12, atol=0)
    for alpha in (1e-3, 1e-6):
        k = next(k for k, p in enumerate(tails) if p <= alpha)
        assert match_score("1" * k + "0" * (n - k), "1" * n)[1] <= alpha
        assert match_score("1" * (k - 1) + "0" * (n - k + 1), "1" * n)[1] > alpha


@pytest.mark.parametrize("decoded,reference", [("", "1"), ("10", "1"), ("x", "1"), ("", "")])
def test_raw_scoring_rejects_missing_or_malformed_words(decoded: str, reference: str) -> None:
    with pytest.raises(ExperimentError):
        match_score(decoded, reference)


def test_wilson_includes_uncertainty_for_zero_and_full_success() -> None:
    zero, full = wilson([False] * 10), wilson([True] * 10)
    assert zero.ci == pytest.approx((0, 0.2775327999))
    assert full.ci == pytest.approx((0.7224672001, 1))
    middle = wilson([True, False] * 5)
    assert middle.rate == 0.5
    assert middle.ci == pytest.approx((0.2365930905, 0.7634069095))


def test_bootstrap_resamples_images_and_is_reproducible() -> None:
    sample = [0.0, 0.2, 0.4, 0.7, 1.0]
    result = bootstrap_mean(sample, 5)
    assert result == bootstrap_mean(sample, 5)
    assert result.mean == pytest.approx(0.46)
    assert 0 < result.ci[0] < result.mean < result.ci[1] < 1
    assert bootstrap_mean([0.3] * 4, 5).ci == pytest.approx((0.3, 0.3))


def test_attacks_preserve_crop_geometry_and_transform_pixels() -> None:
    rng = np.random.default_rng(5)
    image = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))
    original = np.asarray(image).copy()
    for attack in ATTACKS:
        result = apply_fair_attack(image, attack)
        if attack.name.endswith("_only"):
            side = round(512 * sqrt(attack.value))
            left = (512 - side) // 2
            assert result.size == (side, side)
            assert np.array_equal(np.asarray(result), np.asarray(image)[left:left + side, left:left + side])
        else:
            assert result.size == (512, 512)
            equal = np.array_equal(np.asarray(result), np.asarray(image))
            assert equal == (attack.name == "none")
        if attack.name.startswith("rotation_"):
            assert result.getpixel((0, 0)) == (0, 0, 0)
    assert np.array_equal(np.asarray(image), original)


class ScalarWatermark:
    name = "trustmark"
    payload_length = 61
    raw_length = 100
    default_strength = 1.0

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        return to_image(to_array(image) + strength * 0.01)

    def raw_reference(self, bits: str) -> str:
        return bits + "0" * 39

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        return RawDecoded("0" * 100, Decoded(False, ""))


def test_calibration_matches_target_and_reports_unreachable_bound(tmp_path: Path) -> None:
    paths = tuple(tmp_path / f"{i}.png" for i in range(3))
    for index, path in enumerate(paths):
        Image.new("RGB", (540, 600), (80 + index, 90, 100)).save(path)
    config = Config(scenario=Scenario.FAIR, n_images=4, image_dir=tmp_path,
                    fair=FairSettings(calibration_images=3))
    calibration = CalibrationSet(config, paths).calibrate(ScalarWatermark())
    assert calibration.target_achieved
    assert calibration.matched.mean_psnr == pytest.approx(42, abs=0.3)
    assert calibration.matched.strength != calibration.default.strength
    bounded = config.model_copy(update={"fair": FairSettings(calibration_images=3, strength_max=0.3)})
    unreachable = CalibrationSet(bounded, paths).calibrate(ScalarWatermark())
    assert not unreachable.target_achieved
    assert not unreachable.target_in_range
    assert unreachable.status == "target_out_of_range"
    assert unreachable.matched.strength == 0.3
    assert isinf(image_psnr(load_image(paths[0]), load_image(paths[0])))


def test_failed_ecc_still_scores_every_image_and_exports_controls(tmp_path: Path) -> None:
    recorder = FairRecorder(0)
    for point in ("default", "psnr_matched"):
        for method, n in (("trustmark", 100), ("videoseal", 256)):
            for index in range(3):
                raw = "1" * n if index else "0" * n
                native = Decoded(False, "") if method == "trustmark" else Decoded(None, raw)
                reading = Reading(RawDecoded(raw, native), RawDecoded("0" * n, native), 42)
                context = FairContext(index, f"{index}.png", point, method, "none", 512, 512)
                recorder.record(context, Reference("1" * (61 if n == 100 else n), "1" * n, "1" * n), reading)
    aggregates = recorder.aggregates()
    for row in aggregates:
        assert row.n == 3
        assert row.raw_bit_accuracy.mean == pytest.approx(2 / 3)
        assert row.verified_rate_1e3.successes == row.verified_rate_1e6.successes == 2
        assert row.empirical_fpr_1e3.successes == row.empirical_fpr_1e6.successes == 0
        assert row.mean_psnr == 42
        if row.method == "trustmark":
            assert row.native_detection_rate.rate == 0
            assert row.native_id_recovery.rate == 0
        else:
            assert row.native_detection_rate is None
            assert row.native_id_recovery.rate == pytest.approx(2 / 3)
    write_csv(tmp_path / "per_image.csv", recorder.rows)
    with (tmp_path / "per_image.csv").open() as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 12
    assert sum(float(row["raw_bit_accuracy"]) == 0 for row in records) == 4
    assert json.loads(json.dumps([asdict(row) for row in aggregates], allow_nan=False))[0]["n"] == 3
    write_summary(tmp_path / "summary.md", aggregates)
    tables = (tmp_path / "summary.md").read_text().split("| Attack | TrustMark | VideoSeal |")
    assert len(tables) == 3
    assert all("66.7%" in table and "0.6667" in table for table in tables[1:])


def test_default_config_reserves_calibration_prefix_and_legacy_still_parses() -> None:
    config = load_config(Path("config.yaml"))
    assert config.scenario is Scenario.FAIR_POLICY
    assert config.n_images - config.fair.calibration_images == config.fair_policy.images == 150
    assert config.fair_policy.c2pa
    assert config.fair_policy.methods == ("trustmark", "videoseal", "invismark")
    assert config.fair_policy.distortion_conditions == ("clean",)
    for scenario in (Scenario.BASELINE, Scenario.CROSS, Scenario.COPY, Scenario.OVERWRITE):
        assert Config(scenario=scenario, n_images=3, image_dir=Path(".")).scenario == scenario
    with pytest.raises(ValueError, match="n_images > calibration_images"):
        Config(scenario=Scenario.FAIR, n_images=3, image_dir=Path("."))
    assert payload(61, (0, 32, 111)) != payload(61, (0, 33, 111))
    assert payload(100, (0, 32, 112)) != payload(100, (0, 32, 111))
