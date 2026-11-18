"""Both watermark orders under the existing fair raw-bit protocol."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from PIL import Image

from fair_attacks import ATTACKS, FairAttack, apply_fair_attack
from fair_layered_records import LayeredPair, LayeredRecorder, write_summary
from fair_quality import Calibration, CalibrationSet, image_psnr
from fair_records import FairContext, Reading, Reference, fair_reference
from images import load_image, to_array, to_image
from settings import Config
from watermark_types import FairWatermark

if TYPE_CHECKING:
    from runtime import JsonValue

LAYERED_ATTACKS: Final = tuple(a for a in ATTACKS if a.name in {
    "none", "jpeg_q50", "jpeg_q30", "resize_0.5_back", "blur_sigma_1.0",
    "rotation_5", "crop_area_0.5_back",
})


@dataclass(frozen=True, slots=True)
class Layer:
    method: FairWatermark
    reference: Reference
    strength: float

    def embed(self, image: Image.Image) -> Image.Image:
        # Explicit uint8 RGB boundary: pixel-identical to a lossless PNG round trip.
        return to_image(to_array(self.method.embed(image, self.reference.payload, self.strength)))


@dataclass(frozen=True, slots=True)
class LayeredImages:
    tm_only: Image.Image
    vs_only: Image.Image
    tm_then_vs: Image.Image
    vs_then_tm: Image.Image


def embed_conditions(original: Image.Image, layers: tuple[Layer, Layer]) -> LayeredImages:
    tm, vs = layers
    tm_only, vs_only = tm.embed(original), vs.embed(original)
    return LayeredImages(tm_only, vs_only, vs.embed(tm_only), tm.embed(vs_only))


@dataclass(frozen=True, slots=True)
class LayeredEvaluation:
    config: Config
    methods: tuple[FairWatermark, FairWatermark]
    calibrations: tuple[Calibration, Calibration]
    attacks: tuple[FairAttack, ...] = LAYERED_ATTACKS

    def evaluate(self, paths: list[Path]) -> LayeredRecorder:
        recorder = LayeredRecorder(self.config.seed)
        split = self.config.fair.calibration_images
        for index, path in enumerate(paths[split:], start=split):
            original = load_image(path)
            layers = tuple(Layer(method, fair_reference(method, self.config.seed, index), calibration.matched.strength)
                           for method, calibration in zip(self.methods, self.calibrations, strict=True))
            tm, vs = layers
            marked = embed_conditions(original, (tm, vs))
            # Decode each attacked original once, reusing the paired null in all conditions.
            controls = {a.name: tuple(m.decode_raw(apply_fair_attack(original, a)) for m in self.methods)
                        for a in self.attacks}
            for condition, final in (("tm_only", marked.tm_only), ("vs_only", marked.vs_only),
                                     ("tm_then_vs", marked.tm_then_vs), ("vs_then_tm", marked.vs_then_tm)):
                quality = image_psnr(original, final)
                fair = recorder.fair[condition]
                for attack in self.attacks:
                    attacked = apply_fair_attack(final, attack)
                    for layer, control in zip(layers, controls[attack.name], strict=True):
                        context = FairContext(index, path.name, "psnr_matched", layer.method.name,
                                              attack.name, *attacked.size)
                        fair.record(context, layer.reference,
                                    Reading(layer.method.decode_raw(attacked), control, quality))
                    recorder.pairs.append(LayeredPair(condition, fair.rows[-2], fair.rows[-1]))
            completed = index - split + 1
            if completed % 10 == 0 or completed == len(paths) - split:
                print(f"Processed {completed}/{len(paths) - split} evaluation images", flush=True)
        return recorder


def run_fair_layered(config: Config, paths: list[Path], execution: tuple[str, dict[str, JsonValue]]) -> None:
    import torch

    from runtime import memory_stats
    from wm import TrustMarkWatermark, VideoSealWatermark

    device, provenance = execution
    tm, vs = TrustMarkWatermark(device, config.trustmark), VideoSealWatermark(device)
    split = config.fair.calibration_images
    calibration_set = CalibrationSet(config, tuple(paths[:split]))
    calibrations = (calibration_set.calibrate(tm), calibration_set.calibrate(vs))
    for calibration in calibrations:
        print("CALIBRATION " + json.dumps(asdict(calibration), allow_nan=False), flush=True)
    recorder = LayeredEvaluation(config, (tm, vs), calibrations).evaluate(paths)
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
    aggregates = recorder.aggregates()
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    recorder.write_csv(output / "per_image.csv")
    write_summary(output / "summary.md", aggregates)
    # All conditions reuse these exact original decodes/references: report FPR once.
    fpr = [{"method": r.method, "attack": r.attack, "n": r.n,
            "verified": asdict(r.empirical_fpr_1e3)}
           for r in recorder.fair["tm_only"].aggregates()]
    results = {
        "config": config.model_dump(mode="json"), "versions": provenance, "n": len(paths) - split,
        "quality_point": "psnr_matched",
        "calibration_filenames": [p.name for p in paths[:split]],
        "evaluation_filenames": [p.name for p in paths[split:]],
        "calibration": [asdict(c) for c in calibrations],
        "payload_lengths": {m.name: m.payload_length for m in (tm, vs)},
        "raw_lengths": {m.name: m.raw_length for m in (tm, vs)},
        "condition_psnr": [{"condition": r.condition, "mean_psnr": r.mean_psnr,
                            "psnr_infinite_n": r.psnr_infinite_n} for r in aggregates if r.attack == "none"],
        "aggregates": [asdict(r) for r in aggregates], "empirical_fpr": fpr, "memory": memory_stats(),
        "conventions": {
            "quality": "psnr_matched only; fair CalibrationSet on prefix; fixed solo strengths in both stacked orders, no stacked recalibration. Check target_achieved; unreachable targets retain closest sampled strength as in fair.",
            "images": "fair load_image: center-square crop, Lanczos 512 RGB. Explicit round/clip uint8 after each embed, identical pixels to RGB PNG round trip. PSNR is final pre-attack vs original, arithmetic mean dB; null with infinite count means infinite mean.",
            "references": "fair_reference: SeedSequence([seed,index,111/121]) native payloads, TM BCH raw 100-bit codeword / VS 256 bits; same references in every condition including absent detector. Uniform independent raw null references use 112/122.",
            "verification": "fair FairRecorder: exact Bin(n,0.5) upper tail p<=1e-3; malformed raw aborts, no dropped rows. Both = paired image-level conjunction, not product of marginal rates. Native exact payload equality is supplementary; ECC differs.",
            "controls": "Absent detector in tm_only/vs_only is an unembedded control against its assigned codeword. Original empirical FPR uses fair's independent uniform raw null, per attack, reused across conditions; never pool duplicates.",
            "ci": "fair Wilson 95% rates; image bootstrap 1000 resamples, seed stream 901 for raw accuracy. Per-cell CI, no multiplicity correction.",
            "limitations": "Two methods, one dataset, 512 resolution. Known-message verification, not blind presence. Correlated TM BCH/version bits limit binomial null interpretation; empirical uniform-reference FPR is not blind calibration. No GPU timing measured locally.",
        },
    }
    with (output / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print("RESULT_JSON " + json.dumps(results, separators=(",", ":"), ensure_ascii=False, allow_nan=False), flush=True)
