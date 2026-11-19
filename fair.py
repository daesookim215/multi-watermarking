from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from fair_attacks import ATTACKS, apply_fair_attack
from fair_outputs import write_csv, write_summary
from fair_quality import CalibrationSet, image_psnr
from fair_records import FairContext, FairRecorder, Reading, Reference
from images import load_image
from messages import payload
from runtime import JsonValue, memory_stats
from settings import Config
from watermark_types import FairWatermark
from wm import TrustMarkWatermark, VideoSealWatermark


def run_fair(config: Config, paths: list[Path], execution: tuple[str, dict[str, JsonValue]]) -> None:
    device, provenance = execution
    methods: tuple[FairWatermark, ...] = (
        TrustMarkWatermark(device, config.trustmark), VideoSealWatermark(device),
    )
    split = config.fair.calibration_images
    calibration_set = CalibrationSet(config, tuple(paths[:split]))
    calibrations = []
    for method in methods:
        calibration = calibration_set.calibrate(method)
        calibrations.append(calibration)
        print("CALIBRATION " + json.dumps(asdict(calibration), allow_nan=False), flush=True)
    recorder = FairRecorder(config.seed)
    for index, path in enumerate(paths[split:], start=split):
        original = load_image(path)
        for method, calibration in zip(methods, calibrations, strict=True):
            stream = 111 if method.name == "trustmark" else 121
            message = payload(method.payload_length, (config.seed, index, stream))
            # Uniform independent raw references (NOT ECC codewords) preserve the
            # Bin(n, 0.5) null conditional on ANY unmarked decoder output.
            reference = Reference(message, method.raw_reference(message),
                                  payload(method.raw_length, (config.seed, index, stream + 1)))
            controls = {attack.name: method.decode_raw(apply_fair_attack(original, attack))
                        for attack in ATTACKS}
            strengths = {"default": calibration.default.strength,
                         "psnr_matched": calibration.matched.strength}
            for point in config.fair.quality_points:
                strength = strengths[point]
                marked = method.embed(original, message, strength)
                quality = image_psnr(original, marked)
                for attack in ATTACKS:
                    attacked = apply_fair_attack(marked, attack)
                    context = FairContext(index, path.name, point, method.name, attack.name, *attacked.size)
                    recorder.record(context, reference, Reading(method.decode_raw(attacked),
                                                                controls[attack.name], quality))
        completed = index - split + 1
        if completed % 10 == 0 or completed == len(paths) - split:
            print(f"Processed {completed}/{len(paths) - split} evaluation images", flush=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
    aggregates = recorder.aggregates()
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_image.csv", recorder.rows)
    write_summary(output_dir / "summary.md", aggregates)
    results = {
        "config": config.model_dump(mode="json"), "versions": provenance,
        "n": len(paths) - split,
        "calibration_filenames": [path.name for path in paths[:split]],
        "evaluation_filenames": [path.name for path in paths[split:]],
        "calibration": [asdict(item) for item in calibrations],
        "payload_lengths": {method.name: method.payload_length for method in methods},
        "raw_lengths": {method.name: method.raw_length for method in methods},
        "memory": memory_stats(), "aggregates": [asdict(row) for row in aggregates],
        "conventions": {
            "native_id_recovery": "ECC 유무가 달라 직접 비교 불가; exact native payload equality; supplementary only.",
            "verification": "Common exact binomial upper tail P(X>=k | n,0.5) <= alpha; alpha=1e-3,1e-6. All images have full raw words; malformed output aborts, never drops rows.",
            "empirical_fpr": "Same attacked unmarked originals, independent uniform raw references using streams 112/122. Controls are reused across quality points; these are paired, not independent replicates.",
            "seed": "NumPy SeedSequence([seed, sorted image index, stream]); payload streams 111/121, same messages across quality points. Calibration prefix excluded from both evaluation points.",
            "confidence_intervals": "Wilson 95% for all rates including FPR and native ECC flag. Raw accuracy: image-level percentile bootstrap, 1000 resamples, SeedSequence([seed,901]). Per-cell intervals, no multiplicity correction.",
            "mean_psnr": "Arithmetic mean of pre-attack marked-vs-original RGB PSNR in dB, repeated per attack (including crop-only). Null with psnr_infinite_n>0 means infinite mean, never omitted images. Calibration mean does not guarantee evaluation mean within tolerance.",
            "strength": "One global scalar per method; bounded bisection on calibration mean; closest sampled value if unreachable. TrustMark: absolute WM_STRENGTH. VideoSeal: absolute model.blender.scaling_w (default from loaded model).",
            "attacks": f"{len(ATTACKS)} conditions; 512 RGB; JPEG 4:2:0; crop fractions are area, side rounded; Lanczos resize/back; PIL GaussianBlur radius=sigma; bilinear rotation, black fill, expand=False. No PNG control.",
            "raw_null": "Binomial theory assumes independent fair matches under the null. TrustMark marked references contain correlated BCH/version bits; empirical FPR with uniform references is essential and is not a blind detector calibration.",
        },
    }
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print("RESULT_JSON " + json.dumps(results, separators=(",", ":"), ensure_ascii=False, allow_nan=False), flush=True)
