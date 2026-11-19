"""CPU pixel codecs exercise mixed schedules, historical scoring and output contracts."""

import csv
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from fair_cross_records import CrossRecorder, CrossReference, score_cross
from fair_cross_repeat import CrossEvaluation, run_fair_cross_repeat
from fair_quality import image_psnr
from fair_repeat import RepeatMethod
from fair_repeat_records import RepeatContext, RepeatReference
from messages import payload
from settings import Config, CrossRepeatSettings, FairSettings, Scenario, TrustMarkSettings
from watermark_types import Decoded, RawDecoded


class PixelCodec:
    """Each method has its own pixel region; re-embedding overwrites only that method's ID."""

    name = "trustmark"
    payload_length = 61
    raw_length = 100
    default_strength = 1.0
    offset = 0

    def __init__(self) -> None:
        self.embedded: list[str] = []
        self.decode_n = 0

    def raw_reference(self, bits: str) -> str:
        parity = "".join(f"{byte:08b}" for byte in hashlib.sha256(bits.encode()).digest())
        return bits + parity[:self.raw_length - self.payload_length]

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        self.embedded.append(bits)
        # Even increments preserve the other method's LSBs while quality accumulates.
        pixels = np.clip(np.asarray(image).astype(np.int16) + 2 * round(strength), 0, 254).astype(np.uint8)
        flat = pixels.reshape(-1)[self.offset:self.offset + self.raw_length]
        flat[:] = (flat // 2) * 2 + np.array([int(b) for b in self.raw_reference(bits)])
        return Image.fromarray(pixels)

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        self.decode_n += 1
        flat = np.asarray(image).reshape(-1)[self.offset:self.offset + self.raw_length]
        bits = "".join(str(int(v % 2)) for v in flat)
        return RawDecoded(bits, Decoded(True, bits[:self.payload_length]))


class VideoCodec(PixelCodec):
    name = "videoseal"
    payload_length = 256
    raw_length = 256
    offset = 100


def make_case(tmp_path: Path) -> tuple[Config, list[Path]]:
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for path in paths:
        Image.new("RGB", (512, 512), (80, 80, 80)).save(path)
    return Config(scenario=Scenario.FAIR_CROSS_REPEAT, n_images=4, image_dir=tmp_path,
                  fair=FairSettings(calibration_images=1), fair_cross_repeat=CrossRepeatSettings(rounds=4),
                  output_dir=tmp_path / "outputs"), paths


def test_cpu_mixed_schedules_keep_first_id_until_same_method_overwrites(tmp_path: Path) -> None:
    config, paths = make_case(tmp_path)
    tm, vs = PixelCodec(), VideoCodec()
    evaluation = CrossEvaluation(config, (RepeatMethod("trustmark", tm, 2, 3400),
                                          RepeatMethod("videoseal", vs, 3, 3500)))
    recorder = evaluation.evaluate(paths)
    aggregates = recorder.aggregates()
    assert len(recorder.rows) == 3 * 3 * 4
    assert tm.decode_n == vs.decode_n == 3 * (3 * 4 + 1)
    assert all(len(flags) == 3 for flags in recorder.controls.values())
    expected_orders = {"tm_then_vs": ("trustmark", "videoseal", "videoseal", "videoseal"),
                       "vs_then_tm": ("videoseal", "trustmark", "trustmark", "trustmark"),
                       "alternate_tm_vs": ("trustmark", "videoseal", "trustmark", "videoseal")}
    for row in aggregates:
        assert row.layer_methods == expected_orders[row.condition][:row.k]
        assert row.attack == "none" and row.n == 3
        assert row.latest_bit_acc.mean == row.latest_verified.rate == 1
        assert row.latest_A_bit_acc.mean == row.latest_A_verified.rate == 1
        overwritten = row.condition == "alternate_tm_vs" and row.k >= 3
        assert row.first_verified.rate == (0 if overwritten else 1)
        assert row.first_native_id_recovery.rate == (0 if overwritten else 1)
        if overwritten:
            assert row.first_bit_acc.mean < 0.8
        else:
            assert row.first_bit_acc.mean == 1
        assert len(row.per_layer_verified) == row.k
    last_alt = next(r for r in aggregates if r.condition == "alternate_tm_vs" and r.k == 4)
    assert [r.rate for r in last_alt.per_layer_verified] == [0, 0, 1, 1]
    # PSNR witnesses the quantized chain and distinct fixed method strengths.
    for condition in evaluation.conditions:
        current = Image.new("RGB", (512, 512), (80, 80, 80))
        for k, method in enumerate(condition.methods, start=1):
            current = method.codec.embed(current, method.reference((0, 1), k).payload, method.strength)
            observed = next(r for r in recorder.rows if r.context.image_index == 1
                            and r.context.method == condition.name and r.context.k == k)
            assert observed.context.psnr == image_psnr(Image.new("RGB", current.size, (80, 80, 80)), current)


def test_cross_references_are_reproducible_and_disjoint_from_existing_streams(tmp_path: Path) -> None:
    config, _ = make_case(tmp_path)
    config = config.model_copy(update={"fair_cross_repeat": CrossRepeatSettings(rounds=20)})
    evaluation = CrossEvaluation(config, (RepeatMethod("trustmark", PixelCodec(), 1, 3400),
                                          RepeatMethod("videoseal", VideoCodec(), 1, 3500)))
    references = [m.reference((7, index), k).payload for c in evaluation.conditions
                  for index in (32, 33) for k, m in enumerate(c.methods, start=1)]
    assert len(set(references)) == 120
    for c in evaluation.conditions:
        for k, m in enumerate(c.methods, start=1):
            message = m.reference((7, 32), k).payload
            assert message == m.reference((7, 32), k).payload
            assert message != m.reference((8, 32), k).payload
            legacy = [payload(m.codec.payload_length, (7, 32, stream))
                      for stream in (11, 12, 21, 22, 111, 112, 121, 122,
                                     *range(2110, 2131), *range(2210, 2231), *range(2310, 2331), 3400, 3500)]
            assert message not in legacy


@pytest.mark.parametrize("native", [Decoded(False, ""), Decoded(True, "0" * 40)])
def test_first_latest_A_payload_fallback_is_separate_from_latest_vs(native: Decoded) -> None:
    refs = [CrossReference("trustmark", RepeatReference("1" * 61, "1" * 100)),
            CrossReference("videoseal", RepeatReference("0" * 256, "0" * 256))]
    decoded = {"trustmark": RawDecoded("1" * 50 + "0" * 11 + "1" * 39, native),
               "videoseal": RawDecoded("0" * 256, Decoded(None, "0" * 256))}
    recorder = CrossRecorder(0)
    recorder.rows.append(score_cross(decoded, refs, RepeatContext(0, "a.png", "tm_then_vs", "none", 2,
                                                                float("inf"), None)))
    row, = recorder.aggregates()
    assert row.first_bit_acc.mean == row.latest_A_bit_acc.mean == pytest.approx(50 / 61)
    assert row.first_raw_bit_acc.mean == pytest.approx(0.89)
    assert row.latest_bit_acc.mean == 1
    assert row.first_payload_raw_fallback_n == row.latest_A_payload_raw_fallback_n == 1
    assert row.latest_payload_raw_fallback_n == 0
    assert row.first_native_id_recovery.rate == 0
    assert row.mean_psnr_vs_original is None and row.psnr_infinite_n == row.n == 1
    json.dumps(asdict(row), allow_nan=False)


def test_runner_exports_results_curves_and_final_log_without_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    class FakeTrustMark(PixelCodec):
        def __init__(self, device: str, settings: TrustMarkSettings) -> None:
            super().__init__()

    class FakeVideoSeal(VideoCodec):
        def __init__(self, device: str) -> None:
            super().__init__()

    monkeypatch.setitem(sys.modules, "wm", SimpleNamespace(TrustMarkWatermark=FakeTrustMark,
                                                         VideoSealWatermark=FakeVideoSeal))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "runtime", SimpleNamespace(memory_stats=lambda: {"cpu_fake": True}))
    config, paths = make_case(tmp_path)
    run_fair_cross_repeat(config, paths, ("cpu", {"source": "fake-codec smoke"}))
    result = json.loads((config.output_dir / "results.json").read_text())
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("RESULT_JSON ")
    assert json.loads(last.removeprefix("RESULT_JSON ")) == result
    assert len(result["aggregates"]) == 12
    assert len(result["empirical_fpr"]) == 2
    assert all(r["verified"]["n"] == 3 for r in result["empirical_fpr"])
    assert all(r["verified"]["successes"] == 0 for r in result["empirical_fpr"])
    assert all(c["target_achieved"] for c in result["calibration"])
    assert (config.output_dir / "cross_rewatermark.png").is_file()
    with (config.output_dir / "cross_curve.csv").open() as handle:
        curves = list(csv.DictReader(handle))
    assert len(curves) == 12
    for record, row in zip(curves, result["aggregates"], strict=True):
        assert float(record["first_bit_acc_mean"]) == row["first_bit_acc"]["mean"]
        assert float(record["latest_A_verified_rate"]) == row["latest_A_verified"]["rate"]
    with (config.output_dir / "per_image.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 3 * 3 * 4 * 5 // 2
    tables = (config.output_dir / "summary.md").read_text().split("| --- | --- | --- | --- | --- | --- |")
    assert len(tables) == 4
    assert all(sum(line.startswith("| ") for line in table.splitlines()) >= 4 for table in tables[1:])
    for table, condition in zip(tables[1:], sorted({r["condition"] for r in result["aggregates"]}), strict=True):
        data_rows = [line for line in table.splitlines() if line.startswith("| ") and line[2].isdigit()]
        assert len(data_rows) == 4
        for line in data_rows:
            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            row = next(r for r in result["aggregates"] if r["condition"] == condition and r["k"] == int(cells[0]))
            assert float(cells[1].split()[0]) == pytest.approx(row["first_bit_acc"]["mean"], abs=0.0005)
            assert float(cells[3].split()[0]) == pytest.approx(row["latest_bit_acc"]["mean"], abs=0.0005)


@pytest.mark.parametrize("rounds", [0, 21])
def test_cross_config_rejects_invalid_rounds(rounds: int) -> None:
    with pytest.raises(ValueError):
        CrossRepeatSettings(rounds=rounds)


def test_cross_config_requires_evaluation_images() -> None:
    with pytest.raises(ValueError, match="n_images > calibration_images"):
        Config(scenario=Scenario.FAIR_CROSS_REPEAT, n_images=32, image_dir=Path("."))
