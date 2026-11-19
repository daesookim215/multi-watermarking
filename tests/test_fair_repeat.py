"""CPU fake-codec coverage of repetition, pairing, ECC fallback, and artifacts."""

import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from fair_quality import CalibrationSet, image_psnr
from fair_repeat import RepeatEvaluation, RepeatMethod, run_fair_repeat
from fair_repeat_outputs import write_repeat_outputs
from fair_repeat_records import RepeatContext, RepeatRecorder, RepeatReference, score_repeat
from images import load_image
from settings import Config, FairSettings, RepeatSettings, Scenario, TrustMarkSettings
from watermark_types import Decoded, RawDecoded


class PixelCodec:
    """A systematic pixel-LSB codec that overwrites the old word and accumulates distortion."""

    name = "trustmark"
    payload_length = 61
    raw_length = 100
    default_strength = 1.0

    def raw_reference(self, bits: str) -> str:
        return bits + "0" * 39

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        pixels = np.asarray(image).astype(np.int16)
        pixels = np.clip(pixels + round(strength * 2), 0, 254).astype(np.uint8)
        flat = pixels.reshape(-1)
        flat[:self.raw_length] = (flat[:self.raw_length] // 2) * 2 + np.array([int(b) for b in self.raw_reference(bits)])
        return Image.fromarray(pixels)

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        bits = "".join(str(int(v % 2)) for v in np.asarray(image).reshape(-1)[:self.raw_length])
        return RawDecoded(bits, Decoded(True, bits[:self.payload_length]))


def reset_cover(image: Image.Image) -> Image.Image:
    return Image.new("RGB", image.size, (80, 80, 80))


def test_reference_streams_are_independent_across_images_methods_and_rounds() -> None:
    methods = [RepeatMethod(name, PixelCodec(), 1, stream)
               for name, stream in (("trustmark", 2110), ("videoseal", 2210), ("trustmark_rm", 2310))]
    references = [m.reference((7, index), k).payload
                  for m in methods for index in (32, 33) for k in range(1, 21)]
    assert len(set(references)) == 120
    assert methods[0].reference((7, 32), 2) == methods[0].reference((7, 32), 2)
    assert methods[0].reference((8, 32), 2).payload != references[1]


@pytest.mark.parametrize("native,expected_failure", [(Decoded(False, ""), True),
                                                      (Decoded(True, "0" * 40), False)])
def test_payload_accuracy_falls_back_to_actual_raw_bits_on_ecc_or_schema_failure(native: Decoded, expected_failure: bool) -> None:
    reference = RepeatReference("1" * 61, "1" * 100)
    # 50 of 61 systematic bits match; a constant 0.5 and the raw-100 score are both wrong.
    decoded = RawDecoded("1" * 50 + "0" * 11 + "1" * 39, native)
    context = RepeatContext(0, "a.png", "trustmark", "none", 1, 42, None)
    row = score_repeat(decoded, [reference], context)
    assert row.latest_bit_acc == pytest.approx(50 / 61)
    assert row.payload_raw_fallback
    assert row.ecc_failed == expected_failure
    assert not row.layers[0].native_id_recovery
    assert row.layers[0].raw_bit_acc == pytest.approx(0.89)
    recorder = RepeatRecorder(0)
    recorder.rows.append(row)
    aggregate, = recorder.aggregates()
    assert aggregate.ecc_failure_n == int(expected_failure)
    assert aggregate.payload_raw_fallback_n == 1


def test_successful_ecc_uses_corrected_payload_instead_of_raw_prefix() -> None:
    reference = RepeatReference("1" * 61, "1" * 100)
    decoded = RawDecoded("0" * 5 + "1" * 95, Decoded(True, "1" * 61))
    context = RepeatContext(0, "a.png", "trustmark", "none", 1, 42, None)
    row = score_repeat(decoded, [reference], context)
    assert row.latest_bit_acc == 1
    assert row.layers[0].raw_bit_acc == 0.95
    assert not row.ecc_failed and not row.payload_raw_fallback


def test_aggregation_preserves_joint_image_events_and_layer_matrix() -> None:
    recorder = RepeatRecorder(7)
    refs = [RepeatReference("0" * 100, "0" * 100), RepeatReference("1" * 100, "1" * 100)]
    for index, bits in enumerate(("0" * 100, "0" * 100, "1" * 100)):
        context = RepeatContext(index, f"{index}.png", "fake", "none", 2, 40 + index, None)
        recorder.rows.append(score_repeat(RawDecoded(bits, Decoded(None, bits)), refs, context))
    row, = recorder.aggregates()
    assert row.latest_verified.rate == pytest.approx(1 / 3)
    assert row.first_verified.rate == row.any_prior_verified.rate == pytest.approx(2 / 3)
    assert row.all_verified.successes == 0
    assert [r.successes for r in row.per_layer_verified] == [2, 1]
    assert row.latest_native_id_recovery.successes == 1
    assert row.first_native_id_recovery.successes == 2
    assert row.latest_raw_bit_acc.mean == pytest.approx(1 / 3)
    assert row.first_raw_bit_acc.mean == pytest.approx(2 / 3)
    assert row.mean_psnr_vs_original.mean == 41
    assert row.mean_psnr_vs_original.ci[0] <= 41 <= row.mean_psnr_vs_original.ci[1]


def test_any_prior_accepts_one_surviving_message_among_multiple_priors() -> None:
    references = [RepeatReference(bits, bits) for bits in ("0" * 100, "1" * 100, "01" * 50)]
    context = RepeatContext(0, "a.png", "fake", "none", 3, 40, None)
    recorder = RepeatRecorder(0)
    recorder.rows.append(score_repeat(RawDecoded("0" * 100, Decoded(None, "0" * 100)), references, context))
    row, = recorder.aggregates()
    assert row.any_prior_verified.successes == 1
    assert [r.successes for r in row.per_layer_verified] == [1, 0, 0]
    assert row.all_verified.successes == row.latest_verified.successes == 0


@pytest.mark.parametrize("rounds,jpeg_rounds,stage_n,layer_n,cell_n", [
    (3, (1, 3), 30, 60, 10),
    (20, (1, 2, 3, 5, 10, 15, 20), 162, 1596, 54),
])
def test_three_image_cpu_smoke_chains_quantized_rounds_and_exports_artifacts(
    tmp_path: Path, rounds: int, jpeg_rounds: tuple[int, ...], stage_n: int, layer_n: int, cell_n: int,
) -> None:
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for path in paths:
        Image.new("RGB", (512, 512), (80, 80, 80)).save(path)
    config = Config(scenario=Scenario.FAIR_REPEAT, n_images=4, image_dir=tmp_path,
                    fair=FairSettings(calibration_images=1),
                    fair_repeat=RepeatSettings(rounds=rounds, jpeg_rounds=jpeg_rounds))
    codec = PixelCodec()
    calibration = CalibrationSet(config, (paths[0],)).calibrate(codec)
    assert calibration.target_achieved
    methods = (RepeatMethod("trustmark", codec, calibration.matched.strength, 2110),
               RepeatMethod("trustmark_rm", codec, calibration.matched.strength, 2310, reset_cover))
    recorder = RepeatEvaluation(config, methods).evaluate(paths)
    aggregates = recorder.aggregates()
    assert len(recorder.rows) == stage_n
    assert len(aggregates) == cell_n
    original = load_image(paths[1])
    for method in methods:
        expected = original
        for k in range(1, rounds + 1):
            if method.remover is not None and k >= 2:
                expected = reset_cover(expected)
            expected = codec.embed(expected, method.reference((0, 1), k).payload, method.strength)
            row = next(r for r in recorder.rows if r.context.image_index == 1
                       and r.context.method == method.name and r.context.attack == "none" and r.context.k == k)
            assert row.context.psnr == image_psnr(original, expected)
            assert len(row.layers) == k
            assert row.layers[-1].raw_bit_acc == row.latest_bit_acc == 1
            assert (row.context.removal_psnr is not None) == (method.remover is not None and k >= 2)
    tm = [r for r in aggregates if r.method == "trustmark" and r.attack == "none"]
    assert tm[0].mean_psnr_vs_original.mean > tm[1].mean_psnr_vs_original.mean > tm[2].mean_psnr_vs_original.mean
    assert tm[0].any_prior_verified is None
    assert tm[0].all_verified.successes == 3
    assert all(len(flags) == 3 for flags in recorder.controls.values())
    json.dumps([asdict(r) for r in aggregates], allow_nan=False)
    write_repeat_outputs(tmp_path, recorder, aggregates)
    with (tmp_path / "per_image.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == layer_n
    assert {int(r["k"]) for r in rows if r["attack"] == "jpeg_q50"} == set(jpeg_rounds)
    with (tmp_path / "rewatermark_curve.csv").open() as handle:
        curves = list(csv.DictReader(handle))
    assert len(curves) == cell_n
    assert {int(r["k"]) for r in curves if r["attack"] == "none"} == set(range(1, rounds + 1))


def test_infinite_psnr_is_disclosed_in_strict_json_without_dropping_images() -> None:
    recorder = RepeatRecorder(0)
    context = RepeatContext(0, "a.png", "fake", "none", 1, float("inf"), float("inf"))
    recorder.rows.append(score_repeat(RawDecoded("1" * 100, Decoded(None, "1" * 100)),
                                     [RepeatReference("1" * 100, "1" * 100)], context))
    row, = recorder.aggregates()
    assert row.mean_psnr_vs_original is None
    assert row.psnr_infinite_n == row.removal_psnr_infinite_n == row.n == 1
    assert row.mean_psnr_after_removal is None
    json.dumps(asdict(row), allow_nan=False)


@pytest.mark.parametrize("settings", [{"rounds": 0}, {"rounds": 21},
                                     {"jpeg_rounds": [1, 1]}, {"jpeg_rounds": [0]}, {"jpeg_rounds": [21]}])
def test_repeat_config_rejects_invalid_rounds(settings: dict[str, int | list[int]]) -> None:
    with pytest.raises(ValueError):
        RepeatSettings.model_validate(settings)


@pytest.mark.parametrize("remover_available", [True, False])
def test_runner_writes_results_and_last_compact_log_with_optional_q_remover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    remover_available: bool,
) -> None:
    class FakeTrustMark(PixelCodec):
        def __init__(self, device: str, settings: TrustMarkSettings, *, load_remover: bool = False) -> None:
            self.model = SimpleNamespace(removal=True if load_remover and remover_available else None)

        def remove_watermark(self, image: Image.Image) -> Image.Image:
            return reset_cover(image)

    class FakeVideoSeal(PixelCodec):
        name = "videoseal"
        payload_length = 256
        raw_length = 256

        def __init__(self, device: str) -> None:
            pass

        def raw_reference(self, bits: str) -> str:
            return bits

    # Replace only heavyweight model/runtime boundaries; exercise the real runner,
    # calibration, loops, statistics, output writers and final serialization.
    monkeypatch.setitem(sys.modules, "wm", SimpleNamespace(TrustMarkWatermark=FakeTrustMark,
                                                         VideoSealWatermark=FakeVideoSeal))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "runtime", SimpleNamespace(memory_stats=lambda: {"cpu_fake": True}))
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for path in paths:
        Image.new("RGB", (512, 512), (80, 80, 80)).save(path)
    config = Config(scenario=Scenario.FAIR_REPEAT, n_images=4, image_dir=tmp_path,
                    output_dir=tmp_path / "outputs", fair=FairSettings(calibration_images=1),
                    fair_repeat=RepeatSettings(rounds=3, jpeg_rounds=(1, 3)))
    run_fair_repeat(config, paths, ("cpu", {"source": "fake-codec smoke"}))
    result = json.loads((config.output_dir / "results.json").read_text())
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert last_line.startswith("RESULT_JSON ")
    assert json.loads(last_line.removeprefix("RESULT_JSON ")) == result
    assert "rows" not in result
    assert result["trustmark_rm"]["enabled"] == remover_available
    expected = {"trustmark", "videoseal", "trustmark_rm"} if remover_available else {"trustmark", "videoseal"}
    assert {r["method"] for r in result["aggregates"]} == expected
    assert len(result["empirical_fpr"]) == len(expected) * 2
    assert all(r["verified"]["n"] == 3 for r in result["empirical_fpr"])
    assert all(len(r["per_layer_verified"]) == r["k"] for r in result["aggregates"])
    assert all(r["n"] == 3 for r in result["aggregates"])
    if not remover_available:
        assert "failed to download/load" in result["trustmark_rm"]["reason"]
