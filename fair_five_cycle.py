"""Calibrate five methods, checkpoint the cycle, then evaluate pairs and controls."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from errors import ExperimentError
from fair_quality import CalibrationSet
from fair_repeat import RepeatMethod
from five_evaluation import FiveEvaluation
from five_outputs import write_five_outputs
from five_records import aggregate_cycle
from settings import Config

if TYPE_CHECKING:
    from runtime import JsonValue


def run_fair_five_cycle(config: Config, paths: list[Path],
                        execution: tuple[str, dict[str, JsonValue]]) -> None:
    from five_watermarks import BaselineWatermark, DwtDctSvdWatermark, BASELINE_REVISION
    from wm import TrustMarkWatermark, VideoSealWatermark

    device, provenance = execution
    print("STAGE_ESTIMATES calibration=5-20min A=20-60min B=10-45min C=<1min (default image counts); "
          "unbenchmarked GPU planning ranges, downloads extra; C decoding shared with B; "
          "per-image measured estimates follow", flush=True)
    started = perf_counter()
    split = config.fair.calibration_images
    calibration_set = CalibrationSet(config, tuple(paths[:split]))
    methods = []
    calibrations = []
    factories = (
        ("trustmark", lambda: TrustMarkWatermark(device, config.trustmark)),
        ("videoseal", lambda: VideoSealWatermark(device)),
        ("hidden", lambda: BaselineWatermark(device, "hidden")),
        ("mbrs", lambda: BaselineWatermark(device, "mbrs")),
        ("dwt_dct_svd", DwtDctSvdWatermark),
    )
    for i, (name, factory) in enumerate(factories):
        print(f"Loading/calibrating {name}", flush=True)
        try:
            codec = factory()
            calibration = calibration_set.calibrate(codec)
        except (OSError, RuntimeError, ValueError, AssertionError, ImportError) as error:
            raise ExperimentError(f"fair_five_cycle {name} load/calibration failed: {error}") from error
        print("CALIBRATION " + json.dumps(asdict(calibration), allow_nan=False), flush=True)
        if not calibration.target_achieved:
            raise ExperimentError(f"{name}: PSNR calibration failed ({calibration.status}); "
                                  f"closest trial={calibration.matched}")
        calibrations.append(calibration)
        methods.append(RepeatMethod(name, codec, calibration.matched.strength, 5100 + i * 1000))
    timings = {"calibration_seconds": perf_counter() - started}
    print(f"STAGE calibration complete seconds={timings['calibration_seconds']:.1f}", flush=True)
    evaluation = FiveEvaluation(config.seed, split, tuple(methods))
    cycle_paths = paths[split:split + config.fair_five_cycle.cycle_images]
    pair_paths = paths[split:split + config.fair_five_cycle.pair_images]
    print(f"STAGE A start images={len(cycle_paths)} rounds=20", flush=True)
    started = perf_counter()
    cycle = aggregate_cycle(evaluation.cycle(cycle_paths), config.seed)
    timings["cycle_seconds"] = perf_counter() - started
    print(f"STAGE A complete seconds={timings['cycle_seconds']:.1f}", flush=True)
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    common = {
        "config": config.model_dump(mode="json"), "versions": provenance,
        "baseline_revision": BASELINE_REVISION,
        "calibration_filenames": [p.name for p in paths[:split]],
        "calibration": [asdict(c) for c in calibrations],
        "methods": [{"name": m.name, "strength": m.strength, "stream": m.stream,
                     "payload_length": m.codec.payload_length, "raw_length": m.codec.raw_length}
                    for m in methods],
        "cycle_filenames": [p.name for p in cycle_paths],
        "cycle": asdict(cycle), "timings": dict(timings),
        "conventions": {
            "quality": "Fixed solo CalibrationSet strengths; 42 +/-0.3 dB; abort failed calibration. Clip/round uint8 after EVERY insertion. PSNR vs original; null with infinite count preserves infinity.",
            "schedule": "20 insertions; TM VS hidden MBRS DWT, rotation=evaluation ordinal mod 5; equal image counts. Absent latest IDs omitted; all5 is null before k=5, then one event per image.",
            "seed": "SeedSequence([seed, sorted index, method_base+k]); bases 5100,6100,7100,8100,9100; cycle k=1..20, pair solo k=100, null uniform RAW k=200. Calibration uses unchanged fair streams 111/121. A/B evaluation prefixes overlap, calibration disjoint.",
            "verification": "Own detector, complete raw words, exact binomial p<=1e-3. Known-message verification, not blind detection; TM correlated BCH bits limit theoretical null. Native exact recovery supplementary; payload accuracy uses fair_repeat TM fallback.",
            "ci": "Wilson 95% image events, 1000-resample fair image bootstrap for means, seed stream 901. Per-message cells keep rotation/insertion/k. Pooled age survival averages IDs within image then bootstraps images; no multiplicity correction.",
            "pairs": "20 ordered off-diagonal pairs; same solo A/reference reused across B. Diagonal untested/null, not zero. Solo controls decoded while in memory during B; C summarizes original/cross FPR using independent uniform raw references.",
        },
    }
    with (output / "cycle_results.json").open("w", encoding="utf-8") as handle:
        json.dump(common, handle, indent=2, allow_nan=False)
    print("RESULT_JSON_CYCLE " + json.dumps(common, separators=(",", ":"), allow_nan=False), flush=True)
    # The checkpoint above precedes all pair evaluation and plotting: B failure
    # cannot erase A. No images or model state are serialized in the checkpoint.
    print(f"STAGE B start images={len(pair_paths)} ordered_pairs=20", flush=True)
    started = perf_counter()
    readings = evaluation.pairs(pair_paths)
    pairs = readings.aggregate_pairs(config.seed)
    timings["pair_seconds"] = perf_counter() - started
    print(f"STAGE B complete seconds={timings['pair_seconds']:.1f}", flush=True)
    print("STAGE C start (solo/original decoder reads reused from B)", flush=True)
    started = perf_counter()
    controls = readings.aggregate_controls()
    timings["fpr_summary_seconds"] = perf_counter() - started
    write_five_outputs(output, cycle, pairs, controls)
    timings["fpr_and_output_seconds"] = perf_counter() - started
    print(f"STAGE C complete seconds={timings['fpr_and_output_seconds']:.1f}", flush=True)
    common.update({"pair_filenames": [p.name for p in pair_paths], "pairs": [asdict(p) for p in pairs],
                   "empirical_fpr": [asdict(c) for c in controls], "timings": timings,
                   "pair_matrix": [[next((p.after.verified.rate for p in pairs
                                          if p.first == a.name and p.second == b.name), None)
                                    for b in methods] for a in methods]})
    with (output / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(common, handle, indent=2, allow_nan=False)
    print("RESULT_JSON " + json.dumps(common, separators=(",", ":"), allow_nan=False), flush=True)
