"""CPU witnesses for embedding policies: each method owns a pixel slot, so a
same-method re-embedding overwrites its predecessor and different methods coexist."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from distortions import DISTORTIONS, apply_distortion
from fair_policy import aggregate, aggregate_finals, run_fair_policy
from fair_quality import Calibration, QualityTrial
from fair_repeat import RepeatMethod
from policy_eval import CONDITIONS, POLICIES, choose, preferences, run_policy
from settings import Config, FairSettings, PolicySettings, Scenario
from watermark_types import Decoded, RawDecoded

NAMES = ("trustmark", "videoseal", "hidden", "mbrs", "dwt_dct_svd")


class SlotCodec:
    payload_length = 48
    raw_length = 48
    default_strength = 1.0

    def __init__(self, name: str, offset: int) -> None:
        self.name = name
        self.offset = offset

    def raw_reference(self, bits: str) -> str:
        return bits

    def embed(self, image: Image.Image, bits: str, strength: float = 1.0) -> Image.Image:
        data = np.array(image)
        flat = data.reshape(-1)
        flat[self.offset:self.offset + 48] = [80 + int(b) for b in bits]
        return Image.fromarray(data)

    def decode_raw(self, image: Image.Image) -> RawDecoded:
        bits = "".join(str(int(b % 2)) for b in np.array(image).reshape(-1)[self.offset:self.offset + 48])
        return RawDecoded(bits, Decoded(None, bits))


def methods() -> tuple[RepeatMethod, ...]:
    return tuple(RepeatMethod(n, SlotCodec(n, i * 256), 1.0, 5100 + i * 1000) for i, n in enumerate(NAMES))


def grey() -> Image.Image:
    return Image.new("RGB", (512, 512), (80, 80, 80))


def run(policy: str, prefs: list[int], cap: int = 3, image: int = 0):
    return run_policy(policy, "clean", grey(), image, methods(), prefs, (0, image), cap, 85)[0]


def test_same_method_overwrites_and_naive_chain_is_lost() -> None:
    rows = run("same", [0, 0, 0, 0])
    assert [r.marks for r in rows] == [1, 2, 3, 4]
    assert rows[-1].h_wm == pytest.approx(0.25)  # only the latest mark survives
    assert rows[-1].h_chain == pytest.approx(0.25)  # no detection -> fresh chain each hop
    assert rows[-1].latest_all


def test_detect_chain_recovers_full_history_despite_overwrite() -> None:
    rows = run("detect_chain", [1, 1, 1, 1])
    assert rows[-1].h_wm == pytest.approx(0.25)
    assert rows[-1].h_chain == pytest.approx(1.0)
    assert all(r.chain_inherited for r in rows[1:])


def test_multiwm_never_reembeds_present_method_and_respects_cap() -> None:
    rows = run("multiwm", [2, 2, 0, 1, 3, 4, 0], cap=3)
    embedded = [r.method for r in rows if r.action == "embed"]
    assert embedded == ["hidden", "trustmark", "videoseal"]
    assert [r.action for r in rows][:2] == ["embed", "record_only"]
    assert max(r.marks for r in rows) == 3
    assert all(r.h_chain == pytest.approx(1.0) for r in rows)
    assert rows[-1].h_wm == pytest.approx(1.0)


def test_naive_random_with_repeats_loses_overwritten_events() -> None:
    rows = run("naive", [0, 1, 0, 2])
    assert rows[-1].marks == 4 and rows[-1].h_wm == pytest.approx(0.75)
    assert rows[-1].h_chain == pytest.approx(0.75)  # hop 1's mark was overwritten at hop 3


def test_cyclic_and_choice_rules() -> None:
    ms = methods()
    assert [choose("cyclic", h, 2, 0, set(), ms, 3).name for h in (1, 2, 6)] == ["hidden", "mbrs", "hidden"]
    assert choose("multiwm", 1, 0, 1, {"videoseal"}, ms, 3) is None
    assert choose("multiwm", 1, 0, 1, {"a", "b", "c"}, ms, 3) is None
    assert preferences(0, 7, 10, 5) == preferences(0, 7, 10, 5)


def test_jpeg_condition_runs_and_aggregate_pairs_policies() -> None:
    prefs = preferences(0, 0, 3, 5)
    rows = []
    for image in range(2):
        for condition in CONDITIONS:
            for policy in POLICIES:
                rows += run_policy(policy, condition, grey(), image, methods(), prefs, (0, image), 3, 85)[0]
    summary = aggregate(rows, 0, 3)
    assert len(summary["curves"]) == len(CONDITIONS) * len(POLICIES) * 3
    assert {p["b"] for p in summary["paired_final"]} == {"naive", "cyclic", "detect_chain", "same"}


def test_runner_writes_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:
    codecs = methods()
    monkeypatch.setitem(sys.modules, "wm", SimpleNamespace(
        TrustMarkWatermark=lambda *_: codecs[0].codec, VideoSealWatermark=lambda *_: codecs[1].codec))
    monkeypatch.setitem(sys.modules, "five_watermarks", SimpleNamespace(
        BaselineWatermark=lambda _, name: codecs[2 if name == "hidden" else 3].codec,
        DwtDctSvdWatermark=lambda: codecs[4].codec, BASELINE_REVISION="fake"))

    def calibration(self, codec):
        trial = QualityTrial(1, 42.0, 0)
        return Calibration(codec.name, trial, trial, 42, 0.3, True, True, "matched", (trial,))
    monkeypatch.setattr("fair_policy.CalibrationSet.calibrate", calibration)
    paths = [tmp_path / f"{i:03d}.png" for i in range(6)]
    for path in paths:
        grey().save(path)
    config = Config(scenario=Scenario.FAIR_POLICY, n_images=6, image_dir=tmp_path,
                    fair=FairSettings(calibration_images=1), fair_policy=PolicySettings(images=5, hops=3, conditions=("clean", "platform"),
                                                                               distortion_conditions=("clean",), c2pa=True),
                    output_dir=tmp_path / "outputs")
    run_fair_policy(config, paths, ("cpu", {}))
    out = capsys.readouterr().out.splitlines()
    result = json.loads((config.output_dir / "results.json").read_text())
    assert out[-1].startswith("RESULT_JSON ")
    assert all((config.output_dir / f).is_file() for f in (
        "policy_curves.png", "summary.md", "per_hop.jsonl", "per_distortion.jsonl", "distortion_hchain_clean.png"))
    assert {c["condition"] for c in result["curves"]} == {"clean", "platform"}
    assert len(result["distortion_table"]) == len(DISTORTIONS) * len(POLICIES)
    assert len(result["c2pa"]) == 2 * len(POLICIES)
    assert all(c["agreement"]["rate"] == 1.0 and c["invalid_manifest_rate"] == 0 for c in result["c2pa"])
    assert (config.output_dir / "per_image_c2pa.jsonl").is_file()
    assert len(result["policy_filenames"]) == 5


def test_config_requires_enough_images() -> None:
    with pytest.raises(ValueError, match="n_images >= 282"):
        Config(scenario=Scenario.FAIR_POLICY, n_images=281, image_dir=Path("."))
    with pytest.raises(ValueError):
        PolicySettings(images=7)
    with pytest.raises(ValueError, match="subset"):
        PolicySettings(conditions=("clean",), distortion_conditions=("jpeg85",))
    with pytest.raises(ValueError, match="multiple of len"):
        PolicySettings(images=50, methods=("trustmark", "videoseal", "invismark"))
    with pytest.raises(ValueError, match="distinct"):
        PolicySettings(images=6, methods=("trustmark", "trustmark"))
    assert PolicySettings(images=150, methods=("trustmark", "videoseal", "invismark")).images == 150


def test_runner_uses_only_configured_methods(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codecs = methods()
    invis = SlotCodec("invismark", 5 * 256)
    monkeypatch.setitem(sys.modules, "wm", SimpleNamespace(
        TrustMarkWatermark=lambda *_: codecs[0].codec, VideoSealWatermark=lambda *_: codecs[1].codec))
    monkeypatch.setitem(sys.modules, "invismark_codec", SimpleNamespace(InvisMarkWatermark=lambda *_: invis))

    def boom(*_):
        raise AssertionError("unselected scheme was loaded")
    monkeypatch.setitem(sys.modules, "five_watermarks", SimpleNamespace(
        BaselineWatermark=boom, DwtDctSvdWatermark=boom, BASELINE_REVISION="fake"))

    def calibration(self, codec):
        trial = QualityTrial(1, 42.0, 0)
        return Calibration(codec.name, trial, trial, 42, 0.3, True, True, "matched", (trial,))
    monkeypatch.setattr("fair_policy.CalibrationSet.calibrate", calibration)
    paths = [tmp_path / f"{i:03d}.png" for i in range(4)]
    for path in paths:
        grey().save(path)
    config = Config(scenario=Scenario.FAIR_POLICY, n_images=4, image_dir=tmp_path,
                    fair=FairSettings(calibration_images=1),
                    fair_policy=PolicySettings(images=3, hops=4, conditions=("clean",), c2pa=True,
                                               methods=("trustmark", "videoseal", "invismark")),
                    output_dir=tmp_path / "outputs")
    run_fair_policy(config, paths, ("cpu", {}))
    result = json.loads((config.output_dir / "results.json").read_text())
    assert [m["name"] for m in result["methods"]] == ["trustmark", "videoseal", "invismark"]
    assert [m["stream"] for m in result["methods"]] == [5100, 6100, 10100]  # streams tied to the scheme
    assert result["baseline_revision"] is None and result["invismark"]["checkpoint"].endswith("paper.ckpt")
    used = {json.loads(line)["method"] for line in (config.output_dir / "per_hop.jsonl").read_text().splitlines()}
    assert used - {None} <= {"trustmark", "videoseal", "invismark"}
    assert all(c["agreement"]["rate"] == 1.0 for c in result["c2pa"])


def test_every_distortion_keeps_geometry_and_none_is_identity() -> None:
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))
    for name in DISTORTIONS:
        out = apply_distortion(image, name)
        assert out.size == (512, 512) and out.mode == "RGB", name
    assert np.array_equal(np.array(apply_distortion(image, "none")), np.array(image))
    with pytest.raises(ValueError):
        apply_distortion(image, "rotate")


def test_final_distortions_reuse_chain_and_aggregate() -> None:
    prefs = [2, 2, 0, 1]
    finals = []
    for policy in POLICIES:
        _, f = run_policy(policy, "clean", grey(), 0, methods(), prefs, (0, 0), 3, 85,
                          distortions=("none", "jpeg_q50"))
        finals += f
    by = {(f.policy, f.distortion): f for f in finals}
    # Unedited final reading equals the hop-4 reading.
    assert by[("multiwm", "none")].h_chain == pytest.approx(1.0) and by[("multiwm", "none")].any_alive
    assert by[("same", "none")].h_chain == pytest.approx(0.25)
    # Slot codec reads pixel parity: JPEG scrambles every slot, so nothing survives.
    assert not any(by[(p, "jpeg_q50")].any_alive for p in POLICIES)
    summary = aggregate_finals(finals, 0)
    assert len(summary["distortion_table"]) == 2 * len(POLICIES)
    assert {p["b"] for p in summary["distortion_paired"]} == {"naive", "cyclic", "detect_chain", "same"}
    assert {s["method"] for s in summary["method_survival"]} == {"trustmark", "videoseal", "hidden", "mbrs"}


def test_platform_condition_runs() -> None:
    rows, _ = run_policy("multiwm", "platform", grey(), 0, methods(), [0, 1], (0, 0), 3, 85, 0.75)
    assert [r.condition for r in rows] == ["platform", "platform"]


def test_c2pa_chain_matches_simulation_for_every_policy() -> None:
    from c2pa_ledger import C2paContext, C2paLedger, TestPki
    ctx = C2paContext(TestPki.generate())
    cases = {"multiwm": [2, 2, 0, 1, 3, 4, 0], "detect_chain": [1, 1, 0, 1], "naive": [0, 1, 0, 2],
             "same": [0, 0, 0], "cyclic": [0, 0, 0, 0, 0, 0]}
    for policy, prefs in cases.items():
        for condition in ("clean", "jpeg85"):
            ledger = C2paLedger(ctx, policy, condition, 0)
            rows, _ = run_policy(policy, condition, grey(), 0, methods(), prefs, (0, 0), 3, 85, ledger=ledger)
            record = ledger.record
            assert record.agrees and record.h_chain_c2pa == pytest.approx(rows[-1].h_chain), (policy, condition)
            assert record.invalid_manifests == 0
            assert set(record.codes) <= {"assertion.dataHash.mismatch"}
            assert len(ledger.repository) == len(prefs)  # one signed manifest per hop
    # Every detected mark's soft binding is re-pointed to the newest manifest, embed or record-only.
    ledger = C2paLedger(ctx, "multiwm", "clean", 0)
    run_policy("multiwm", "clean", grey(), 0, methods(), [2, 2], (0, 0), 3, 85, ledger=ledger)
    assert list(ledger.registry.values()) == [ledger.hop_urn[2]]
    ledger = C2paLedger(ctx, "multiwm", "clean", 0)
    run_policy("multiwm", "clean", grey(), 0, methods(), [0, 1, 0], (0, 0), 3, 85, ledger=ledger)
    assert len(ledger.registry) == 2 and set(ledger.registry.values()) == {ledger.hop_urn[3]}
    assert ledger.example is not None and sum(
        a["label"].startswith("c2pa.soft-binding") for a in ledger.example["assertions"]) == 2
    # Non-detecting parties only bind their own mark.
    ledger = C2paLedger(ctx, "naive", "clean", 0)
    run_policy("naive", "clean", grey(), 0, methods(), [0, 1], (0, 0), 3, 85, ledger=ledger)
    assert sorted(ledger.registry.values()) == sorted([ledger.hop_urn[1], ledger.hop_urn[2]])


def test_losing_the_newest_mark_keeps_record_only_history(monkeypatch: pytest.MonkeyPatch) -> None:
    # Hops: embed m0, embed m1, record-only, record-only. Every ID must reach hop 4's manifest,
    # so erasing the newest mark alone no longer drops the record-only hops.
    import policy_eval
    seen = {}
    original = policy_eval.read
    def spy(image, marks, manifests, by_name, hop):
        seen["marks"], seen["manifests"] = marks, manifests
        return original(image, marks, manifests, by_name, hop)
    monkeypatch.setattr(policy_eval, "read", spy)
    rows, _ = run_policy("multiwm", "clean", grey(), 0, methods(), [0, 1, 0, 1], (0, 0), 3, 85)
    assert [r.action for r in rows] == ["embed", "embed", "record_only", "record_only"]
    assert [m.resolves_to for m in seen["marks"]] == [4, 4]
    oldest_only = seen["manifests"][seen["marks"][0].resolves_to]
    assert oldest_only == frozenset({1, 2, 3, 4})