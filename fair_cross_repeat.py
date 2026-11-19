"""Other-method re-embedding with both decoders and every historical reference."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from fair_cross_outputs import write_cross_outputs
from fair_cross_records import CrossRecorder, CrossReference, score_cross
from fair_quality import CalibrationSet, image_psnr
from fair_repeat import RepeatMethod
from fair_repeat_records import RepeatContext
from fair_stats import match_score, wilson
from images import load_image, to_array, to_image
from messages import payload
from settings import Config

if TYPE_CHECKING:
    from runtime import JsonValue


@dataclass(frozen=True, slots=True)
class CrossCondition:
    name: str
    methods: tuple[RepeatMethod, ...]


@dataclass(frozen=True, slots=True)
class CrossEvaluation:
    config: Config
    methods: tuple[RepeatMethod, RepeatMethod]

    @property
    def conditions(self) -> tuple[CrossCondition, ...]:
        tm, vs = self.methods
        rounds = self.config.fair_cross_repeat.rounds
        schedules = (("tm_then_vs", 3100, (tm,) + (vs,) * (rounds - 1)),
                     ("vs_then_tm", 3200, (vs,) + (tm,) * (rounds - 1)),
                     ("alternate_tm_vs", 3300, tuple((tm, vs)[i % 2] for i in range(rounds))))
        return tuple(CrossCondition(name, tuple(replace(m, stream=base) for m in schedule))
                     for name, base, schedule in schedules)

    def evaluate(self, paths: list[Path]) -> CrossRecorder:
        recorder = CrossRecorder(self.config.seed)
        split = self.config.fair.calibration_images
        for index, path in enumerate(paths[split:], start=split):
            original = load_image(path)
            key = (self.config.seed, index)
            for method in self.methods:
                control = payload(method.codec.raw_length, (*key, method.stream))
                _, pvalue = match_score(method.codec.decode_raw(original.copy()).bits, control)
                recorder.controls.setdefault((method.name, "none"), []).append(pvalue <= 1e-3)
            for condition in self.conditions:
                current = original.copy()
                references: list[CrossReference] = []
                for k, method in enumerate(condition.methods, start=1):
                    reference = method.reference(key, k)
                    references.append(CrossReference(method.name, reference))
                    current = to_image(to_array(method.codec.embed(current, reference.payload, method.strength)))
                    context = RepeatContext(index, path.name, condition.name, "none", k,
                                            image_psnr(original, current), None)
                    decoded = {m.name: m.codec.decode_raw(current.copy()) for m in self.methods}
                    recorder.rows.append(score_cross(decoded, references, context))
            completed = index - split + 1
            if completed % 10 == 0 or completed == len(paths) - split:
                print(f"Processed {completed}/{len(paths) - split} evaluation images", flush=True)
        return recorder


def run_fair_cross_repeat(config: Config, paths: list[Path],
                          execution: tuple[str, dict[str, JsonValue]]) -> None:
    import torch

    from runtime import memory_stats
    from wm import TrustMarkWatermark, VideoSealWatermark

    device, provenance = execution
    tm = TrustMarkWatermark(device, config.trustmark)
    vs = VideoSealWatermark(device)
    split = config.fair.calibration_images
    calibration_set = CalibrationSet(config, tuple(paths[:split]))
    calibrations = (calibration_set.calibrate(tm), calibration_set.calibrate(vs))
    for calibration in calibrations:
        print("CALIBRATION " + json.dumps(asdict(calibration), allow_nan=False), flush=True)
    methods = (RepeatMethod("trustmark", tm, calibrations[0].matched.strength, 3400),
               RepeatMethod("videoseal", vs, calibrations[1].matched.strength, 3500))
    evaluation = CrossEvaluation(config, methods)
    recorder = evaluation.evaluate(paths)
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
    aggregates = recorder.aggregates()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    plot_status = write_cross_outputs(config.output_dir, recorder, aggregates)
    results = {
        "config": config.model_dump(mode="json"), "versions": provenance,
        "n": len(paths) - split, "quality_point": "psnr_matched",
        "calibration_filenames": [p.name for p in paths[:split]],
        "evaluation_filenames": [p.name for p in paths[split:]],
        "calibration": [asdict(c) for c in calibrations],
        "methods": [{"name": m.name, "strength": m.strength, "control_stream": m.stream,
                     "payload_length": m.codec.payload_length, "raw_length": m.codec.raw_length} for m in methods],
        "conditions": [{"name": c.name, "stream": c.methods[0].stream,
                        "layer_methods": [m.name for m in c.methods]} for c in evaluation.conditions],
        "aggregates": [asdict(r) for r in aggregates],
        "empirical_fpr": [{"method": m, "attack": a, "verified": asdict(wilson(flags))}
                          for (m, a), flags in recorder.controls.items()],
        "plot": plot_status, "memory": memory_stats(),
        "conventions": {
            "quality": "Fair solo CalibrationSet; first 32 images, target 42.0 +/-0.3 dB (configurable). Fixed matched strength per method every round. Check target_achieved/status; unreachable targets use closest sampled strength.",
            "images": "Fair 512 RGB; explicit clip/round uint8 after every embed. Both decoders read copies of each round under none; decoded images never feed subsequent rounds. PSNR vs original, arithmetic mean dB; null plus psnr_infinite_n denotes infinity without dropping images.",
            "seed": "RepeatMethod SeedSequence([seed, sorted image index, condition_base+k]); tm_then_vs=3100, vs_then_tm=3200, alternate_tm_vs=3300, k=1..20. FPR uniform raw references TM=3400, VS=3500, one per image/decoder. Calibration keeps fair streams 111/121. Independent draws, not forced distinct bit strings.",
            "verification": "Fair match_score exact binomial upper tail <=1e-3 on full raw TM 100 / VS 256 bits. At every k, test all k references with their own method decoder; per_layer_verified[i-1] identifies insertion i, layer_methods identifies its technology.",
            "bit_accuracy": "score_repeat for every layer: TM ECC native 61-bit payload on detected=True and length=61; otherwise actual systematic raw bits [0:61], never constant 0.5. Raw 100-bit accuracy also reported. VS full 256 bits. ECC failure and schema fallback counts reported for first/latest/latest_A. Native ID recovery is exact unmodified native payload equality.",
            "latest_A": "A is the first insertion's technology. latest_A selects the most recent layer using A, including m1. first always selects m1; latest selects round k regardless of technology.",
            "ci": "Fair Wilson 95% for rates/FPR; fair 1000-resample image percentile bootstrap for accuracy/PSNR, seed stream 901. Per-cell intervals; no multiplicity correction.",
            "limitations": "Known-message verification, not blind detection. TM correlated BCH/version bits limit binomial interpretation; uniform-reference empirical FPR does not calibrate blind detection. Same fair_repeat scoring and fixed solo strengths; graph panel order follows cross specification.",
        },
    }
    with (config.output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print("RESULT_JSON " + json.dumps(results, separators=(",", ":"), ensure_ascii=False, allow_nan=False), flush=True)
