"""Same-method re-watermarking under fair's calibrated raw-bit protocol."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from PIL import Image

from fair_attacks import ATTACKS, apply_fair_attack
from fair_quality import CalibrationSet, image_psnr
from fair_repeat_outputs import write_repeat_outputs
from fair_repeat_records import RepeatContext, RepeatRecorder, RepeatReference, score_repeat
from fair_stats import match_score, wilson
from images import load_image, to_array, to_image
from messages import payload
from settings import Config
from watermark_types import FairWatermark

if TYPE_CHECKING:
    from runtime import JsonValue

REPEAT_ATTACKS: Final = tuple(a for a in ATTACKS if a.name in {"none", "jpeg_q50"})


@dataclass(frozen=True, slots=True)
class RepeatMethod:
    name: str
    codec: FairWatermark
    strength: float
    stream: int
    remover: Callable[[Image.Image], Image.Image] | None = None

    def reference(self, image_key: tuple[int, int], k: int) -> RepeatReference:
        # Disjoint method streams and round slots; k=0 is reserved for the null.
        message = payload(self.codec.payload_length, (*image_key, self.stream + k))
        return RepeatReference(message, self.codec.raw_reference(message))


@dataclass(frozen=True, slots=True)
class RepeatEvaluation:
    config: Config
    methods: tuple[RepeatMethod, ...]

    def evaluate(self, paths: list[Path]) -> RepeatRecorder:
        recorder = RepeatRecorder(self.config.seed)
        split = self.config.fair.calibration_images
        for index, path in enumerate(paths[split:], start=split):
            original = load_image(path)
            for method in self.methods:
                key = (self.config.seed, index)
                control = payload(method.codec.raw_length, (*key, method.stream))
                for attack in REPEAT_ATTACKS:
                    decoded = method.codec.decode_raw(apply_fair_attack(original, attack))
                    _, pvalue = match_score(decoded.bits, control)
                    recorder.controls.setdefault((method.name, attack.name), []).append(pvalue <= 1e-3)
                current = original.copy()
                references: list[RepeatReference] = []
                for k in range(1, self.config.fair_repeat.rounds + 1):
                    removal_quality = None
                    if method.remover is not None and k >= 2:
                        current = to_image(to_array(method.remover(current)))
                        removal_quality = image_psnr(original, current)
                    reference = method.reference(key, k)
                    references.append(reference)
                    current = to_image(to_array(method.codec.embed(current, reference.payload, method.strength)))
                    quality = image_psnr(original, current)
                    for attack in REPEAT_ATTACKS:
                        if attack.name == "jpeg_q50" and k not in self.config.fair_repeat.jpeg_rounds:
                            continue
                        decoded = method.codec.decode_raw(apply_fair_attack(current, attack))
                        context = RepeatContext(index, path.name, method.name, attack.name, k,
                                                quality, removal_quality)
                        recorder.rows.append(score_repeat(decoded, references, context))
            completed = index - split + 1
            if completed % 10 == 0 or completed == len(paths) - split:
                print(f"Processed {completed}/{len(paths) - split} evaluation images", flush=True)
        return recorder


def run_fair_repeat(config: Config, paths: list[Path], execution: tuple[str, dict[str, JsonValue]]) -> None:
    import torch

    from runtime import memory_stats
    from wm import TrustMarkWatermark, VideoSealWatermark

    device, provenance = execution
    tm = TrustMarkWatermark(device, config.trustmark, load_remover=config.fair_repeat.trustmark_rm)
    vs = VideoSealWatermark(device)
    split = config.fair.calibration_images
    calibration_set = CalibrationSet(config, tuple(paths[:split]))
    calibrations = (calibration_set.calibrate(tm), calibration_set.calibrate(vs))
    for calibration in calibrations:
        print("CALIBRATION " + json.dumps(asdict(calibration), allow_nan=False), flush=True)
    methods = [RepeatMethod("trustmark", tm, calibrations[0].matched.strength, 2110),
               RepeatMethod("videoseal", vs, calibrations[1].matched.strength, 2210)]
    rm_reason = "disabled by config"
    if config.fair_repeat.trustmark_rm:
        rm_reason = "Q remover model failed to download/load (upstream returned None); no P fallback"
        if tm.model.removal is not None:
            methods.append(RepeatMethod("trustmark_rm", tm, calibrations[0].matched.strength,
                                        2310, tm.remove_watermark))
            rm_reason = "Q remover loaded; removal strength 1.0 before k>=2; solo TM calibration reused"
    print("TRUSTMARK_RM " + rm_reason, flush=True)
    recorder = RepeatEvaluation(config, tuple(methods)).evaluate(paths)
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
    aggregates = recorder.aggregates()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    plot_status = write_repeat_outputs(config.output_dir, recorder, aggregates)
    results = {
        "config": config.model_dump(mode="json"), "versions": provenance,
        "n": len(paths) - split, "quality_point": "psnr_matched",
        "calibration_filenames": [p.name for p in paths[:split]],
        "evaluation_filenames": [p.name for p in paths[split:]],
        "calibration": [asdict(c) for c in calibrations],
        "methods": [{"name": m.name, "strength": m.strength, "stream": m.stream,
                     "payload_length": m.codec.payload_length, "raw_length": m.codec.raw_length} for m in methods],
        "trustmark_rm": {"enabled": len(methods) == 3, "reason": rm_reason},
        "aggregates": [asdict(r) for r in aggregates],
        "empirical_fpr": [{"method": m, "attack": a, "verified": asdict(wilson(flags))}
                          for (m, a), flags in recorder.controls.items()],
        "plot": plot_status, "memory": memory_stats(),
        "conventions": {
            "quality": "Fair CalibrationSet on first 32 (configurable); solo 42.0 +/-0.3 dB, fixed strength every round, no cumulative recalibration. Check target_achieved/status; closest sampled strength if unreachable.",
            "images": "Fair 512 RGB preparation; explicit clip/round uint8 after every embed/removal. Attack copies never feed next round. PSNR is pre-attack insertion/removal vs original, arithmetic mean dB with image bootstrap CI. Null plus infinite_n means infinite mean, no omissions.",
            "seed": "SeedSequence([seed, sorted image index, stream+k]), k=1..20; method bases TM=2110, VS=2210, RM=2310. k=0 independent uniform raw FPR reference. Calibration retains fair's 111/121 streams. Independent random draws, not enforced unique values.",
            "verification": "Fair match_score exact binomial upper tail <=1e-3 on full raw 100/256 bits; all/any are paired image events, never products of marginal rates. per_layer_verified[i-1] refers to message i at round k. k=1 any_prior is null.",
            "bit_accuracy": "Latest TM/RM: ECC native 61-bit payload when detected and length=61; otherwise raw systematic bits [0:61], never a constant 0.5. ecc_failure_n counts failed native detection; payload_raw_fallback_n also includes wrong decoded schema/length. Native exact ID equality uses unmodified native output. VS: 256 raw bits. latest_raw_bit_acc: full TM 100 / VS 256 bits.",
            "controls": "Fair unmarked originals under none/JPEG50 with independent uniform full raw references; one trial per image/method/attack, never pooled over rounds. RM controls use the original, not a removed original.",
            "ci": "Fair Wilson 95% for rates; fair 1000-resample image percentile bootstrap for accuracy and PSNR, seed stream 901. Per-cell intervals, no multiplicity correction.",
            "limitations": "Known-message verification, not blind detection. TM BCH/version correlations limit binomial interpretation; uniform-reference empirical FPR does not calibrate blind detection. Same format as paper figure, different fixed fair strength and payload settings; not an exact paper reproduction.",
        },
    }
    with (config.output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print("RESULT_JSON " + json.dumps(results, separators=(",", ":"), ensure_ascii=False, allow_nan=False), flush=True)
