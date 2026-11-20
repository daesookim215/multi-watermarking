"""Behavioral CPU witnesses with independent per-method pixel storage."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from errors import ExperimentError
from fair_five_cycle import run_fair_five_cycle
from fair_quality import Calibration, QualityTrial
from fair_repeat import RepeatMethod
from five_evaluation import FiveEvaluation, cycle_schedule
from five_records import METHOD_NAMES, aggregate_cycle
from settings import Config, FiveCycleSettings, FairSettings, Scenario
from watermark_types import Decoded, RawDecoded


class PixelCodec:
    """Each method replaces its own raw-word slot, leaving other slots intact."""

    payload_length = 48
    raw_length = 48
    default_strength = 1.0

    def __init__(self, name: str, offset: int, erases: int | None = None) -> None:
        self.name = name
        self.offset = offset
        self.erases = erases

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        data = np.array(image)
        flat = data.reshape(-1)
        flat[self.offset:self.offset + 48] = [80 + int(b) for b in bits]
        if self.erases is not None:
            flat[self.erases:self.erases + 48] = 80
        return Image.fromarray(data)

    def raw_reference(self, bits: str) -> str:
        return bits

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        data = np.array(image).reshape(-1)[self.offset:self.offset + 48]
        bits = "".join(str(int(b % 2)) for b in data)
        return RawDecoded(bits, Decoded(None, bits))


def methods(*, destructive: bool = False) -> tuple[RepeatMethod, ...]:
    return tuple(RepeatMethod(name, PixelCodec(name, i * 256, 0 if destructive and i == 3 else None),
                              1.0, 5100 + i * 1000) for i, name in enumerate(METHOD_NAMES))


def paths_for(tmp_path: Path, count: int) -> list[Path]:
    paths = [tmp_path / f"{i:03d}.png" for i in range(count)]
    for path in paths:
        Image.new("RGB", (512, 512), (80, 80, 80)).save(path)
    return paths


def test_rotation_latest_all5_and_historical_survival(tmp_path: Path) -> None:
    codecs = methods()
    paths = paths_for(tmp_path, 10)
    rows = FiveEvaluation(7, 32, codecs).cycle(paths)
    assert len(rows) == 200
    for rotation in range(5):
        schedule = cycle_schedule(codecs, rotation)
        assert [m.name for m in schedule[:5]] == list(METHOD_NAMES[rotation:] + METHOD_NAMES[:rotation])
        assert [m.name for m in schedule[5:]] == [m.name for m in schedule[:5]] * 3
    results = aggregate_cycle(rows, 7)
    assert len(results.rounds) == 120
    overall = [r for r in results.rounds if r.rotation == "all"]
    assert all(r.n == 10 for r in overall)
    for row in results.rounds:
        assert all(s.verified.rate == s.native_id_recovery.rate == s.bit_acc.mean == 1 for s in row.latest.values())
        if row.k < 5:
            assert row.all5_latest_verified is None
        else:
            assert row.all5_latest_verified.rate == 1
        for name, score in row.first_cycle.items():
            # Every first ID is gone once that method returns five rounds later.
            if row.k >= 10:
                assert score.native_id_recovery.rate == 0
    assert all(r.n == 2 for r in results.rounds if r.rotation != "all")
    first = [s for s in results.message_survival if s.rotation == "rotation_0" and s.insertion == 1]
    assert [(s.other_overwrites, s.same_overwrites) for s in first[:7]] == [
        (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (5, 1)]
    assert [s.score.verified.rate for s in first[:7]] == [1, 1, 1, 1, 1, 0, 0]
    assert all(a.verified.mean == 1 for a in results.age_survival if a.same_overwrites == 0)
    assert all((a.images, a.observations) == (10, 40) for a in results.age_survival
               if (a.other_overwrites, a.same_overwrites) == (0, 0))
    assert all((a.images, a.observations) == (2, 2) for a in results.age_survival
               if (a.other_overwrites, a.same_overwrites) == (16, 3))
    # One detector failure on one image makes the JOINT event false for that image.
    target = rows[4]
    broken_layer = replace(target.layers[0], score=replace(target.layers[0].score, verified=False))
    rows[4] = replace(target, layers=(broken_layer, *target.layers[1:]))
    broken = aggregate_cycle(rows, 7)
    joint = next(r for r in broken.rounds if r.rotation == "all" and r.k == 5)
    assert joint.all5_latest_verified.rate == 0.9
    json.dumps(asdict(results), allow_nan=False)


def test_messages_independent_reproducible_and_pair_null_streams_separate() -> None:
    codecs = methods()
    messages = [m.reference((7, image), k).payload for image in range(2)
                for m in codecs for k in (*range(1, 21), 100, 200)]
    assert len(set(messages)) == 220
    assert codecs[0].reference((7, 0), 1) == codecs[0].reference((7, 0), 1)
    assert codecs[0].reference((7, 0), 1) != codecs[0].reference((8, 0), 1)


def test_directed_pair_matrix_and_cross_fpr(tmp_path: Path) -> None:
    readings = FiveEvaluation(7, 32, methods(destructive=True)).pairs(paths_for(tmp_path, 2))
    cells = readings.aggregate_pairs(7)
    assert len(cells) == 20
    assert all(c.first != c.second and c.n == 2 for c in cells)
    for cell in cells:
        expected = 0 if (cell.first, cell.second) == ("trustmark", "mbrs") else 1
        assert cell.solo.verified.rate == cell.overwriter.verified.rate == 1
        assert cell.after.verified.rate == expected
        assert cell.erased.rate == cell.erased_given_solo_verified.rate == 1 - expected
    controls = readings.aggregate_controls()
    assert len(controls) == 25
    assert all(c.verified.n == 2 and c.verified.rate == 0 for c in controls)


def configure_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Config, list[Path]]:
    codecs = methods()
    monkeypatch.setitem(sys.modules, "wm", SimpleNamespace(
        TrustMarkWatermark=lambda *_: codecs[0].codec, VideoSealWatermark=lambda *_: codecs[1].codec))
    monkeypatch.setitem(sys.modules, "five_watermarks", SimpleNamespace(
        BaselineWatermark=lambda _, name: codecs[2 if name == "hidden" else 3].codec,
        DwtDctSvdWatermark=lambda: codecs[4].codec, BASELINE_REVISION="fake"))
    def calibration(self, codec):
        trial = QualityTrial(1, 42.0, 0)
        return Calibration(codec.name, trial, trial, 42, 0.3, True, True, "matched", (trial,))
    monkeypatch.setattr("fair_five_cycle.CalibrationSet.calibrate", calibration)
    paths = paths_for(tmp_path, 6)
    config = Config(scenario=Scenario.FAIR_FIVE_CYCLE, n_images=6, image_dir=tmp_path,
                    fair=FairSettings(calibration_images=1),
                    fair_five_cycle=FiveCycleSettings(cycle_images=5, pair_images=1),
                    output_dir=tmp_path / "outputs")
    return config, paths


def test_runner_checkpoint_final_outputs_and_pair_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    config, paths = configure_runner(tmp_path, monkeypatch)
    run_fair_five_cycle(config, paths, ("cpu", {}))
    lines = capsys.readouterr().out.splitlines()
    cycle = json.loads((config.output_dir / "cycle_results.json").read_text())
    result = json.loads((config.output_dir / "results.json").read_text())
    assert json.loads(next(l.removeprefix("RESULT_JSON_CYCLE ") for l in lines if l.startswith("RESULT_JSON_CYCLE "))) == cycle
    assert json.loads(lines[-1].removeprefix("RESULT_JSON ")) == result
    assert len(result["pairs"]) == 20 and len(result["empirical_fpr"]) == 25
    assert all(result["pair_matrix"][i][i] is None for i in range(5))
    assert all((config.output_dir / name).is_file() for name in ("five_cycle.png", "pair_matrix.png", "summary.md"))
    def fail_pairs(self, paths):
        raise ExperimentError("deliberate pair failure")
    monkeypatch.setattr(FiveEvaluation, "pairs", fail_pairs)
    with pytest.raises(ExperimentError, match="deliberate pair failure"):
        run_fair_five_cycle(config, paths, ("cpu", {}))
    assert json.loads((config.output_dir / "cycle_results.json").read_text())["cycle"] == cycle["cycle"]
    assert "RESULT_JSON_CYCLE " in capsys.readouterr().out


def test_configuration_enforces_balanced_rotations_and_sufficient_images() -> None:
    with pytest.raises(ValueError):
        FiveCycleSettings(cycle_images=6)
    with pytest.raises(ValueError, match="n_images >= 132"):
        Config(scenario=Scenario.FAIR_FIVE_CYCLE, n_images=131, image_dir=Path("."))


def test_failed_calibration_aborts_without_skipping_method(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    config, paths = configure_runner(tmp_path, monkeypatch)
    def failed(self, codec):
        trial = QualityTrial(1, 38.0, 0)
        return Calibration(codec.name, trial, trial, 42, 0.3, False, False, "target_out_of_range", (trial,))
    monkeypatch.setattr("fair_five_cycle.CalibrationSet.calibrate", failed)
    with pytest.raises(ExperimentError, match="trustmark: PSNR calibration failed"):
        run_fair_five_cycle(config, paths, ("cpu", {}))
    assert not (config.output_dir / "cycle_results.json").exists()
