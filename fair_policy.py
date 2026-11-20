"""Calibrate five methods, then compare naive and multi-watermarking embedding policies."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from errors import ExperimentError
from fair_quality import CalibrationSet
from fair_repeat import RepeatMethod
from fair_stats import bootstrap_mean, wilson
from policy_eval import CONDITIONS, POLICIES, HopRecord, PolicyEvaluation
from settings import Config

if TYPE_CHECKING:
    from runtime import JsonValue

COMPARISONS = (("multiwm", "naive"), ("multiwm", "cyclic"), ("multiwm", "detect_chain"), ("multiwm", "same"))


def calibrated_methods(config: Config, paths: list[Path], device: str) -> tuple[tuple[RepeatMethod, ...], list]:
    from five_watermarks import BaselineWatermark, DwtDctSvdWatermark
    from wm import TrustMarkWatermark, VideoSealWatermark

    calibration_set = CalibrationSet(config, tuple(paths[:config.fair.calibration_images]))
    factories = (
        ("trustmark", lambda: TrustMarkWatermark(device, config.trustmark)),
        ("videoseal", lambda: VideoSealWatermark(device)),
        ("hidden", lambda: BaselineWatermark(device, "hidden")),
        ("mbrs", lambda: BaselineWatermark(device, "mbrs")),
        ("dwt_dct_svd", DwtDctSvdWatermark),
    )
    methods, calibrations = [], []
    for i, (name, factory) in enumerate(factories):
        print(f"Loading/calibrating {name}", flush=True)
        try:
            codec = factory()
            calibration = calibration_set.calibrate(codec)
        except (OSError, RuntimeError, ValueError, AssertionError, ImportError) as error:
            raise ExperimentError(f"fair_policy {name} load/calibration failed: {error}") from error
        print("CALIBRATION " + json.dumps(asdict(calibration), allow_nan=False), flush=True)
        if not calibration.target_achieved:
            raise ExperimentError(f"{name}: PSNR calibration failed ({calibration.status}); "
                                  f"closest trial={calibration.matched}")
        calibrations.append(calibration)
        methods.append(RepeatMethod(name, codec, calibration.matched.strength, 5100 + i * 1000))
    return tuple(methods), calibrations


def _mean(values: list[float], seed: int) -> dict[str, object]:
    ci = bootstrap_mean(values, seed)
    return {"mean": ci.mean, "ci95": list(ci.ci)}


def _rate(flags: list[bool]) -> dict[str, object]:
    ci = wilson(flags)
    return {"rate": ci.rate, "ci95": list(ci.ci), "n": ci.n}


def aggregate(rows: list[HopRecord], seed: int, hops: int) -> dict[str, object]:
    cells: dict[tuple[str, str, int], list[HopRecord]] = defaultdict(list)
    for row in rows:
        cells[(row.condition, row.policy, row.hop)].append(row)
    curves = []
    for (condition, policy, hop), group in sorted(cells.items()):
        psnr = [r.psnr for r in group if r.psnr is not None]
        curves.append({
            "condition": condition, "policy": policy, "hop": hop, "n": len(group),
            "h_chain": _mean([r.h_chain for r in group], seed),
            "h_wm": _mean([r.h_wm for r in group], seed),
            "latest_all": _rate([r.latest_all for r in group]),
            "psnr": _mean(psnr, seed) if psnr else None,
            "marks": sum(r.marks for r in group) / len(group),
            "record_only_rate": sum(r.action == "record_only" for r in group) / len(group),
            "chain_inherited_rate": sum(r.chain_inherited for r in group) / len(group),
        })
    final = {(r.condition, r.policy, r.image): r for r in rows if r.hop == hops}
    images = sorted({r.image for r in rows})
    paired = []
    for condition in CONDITIONS:
        for a, b in COMPARISONS:
            for metric in ("h_chain", "h_wm", "psnr"):
                diffs = []
                for image in images:
                    x, y = getattr(final[(condition, a, image)], metric), getattr(final[(condition, b, image)], metric)
                    if x is not None and y is not None:
                        diffs.append(x - y)
                if diffs:
                    paired.append({"condition": condition, "a": a, "b": b, "metric": metric,
                                   "hop": hops, "n": len(diffs), **_mean(diffs, seed)})
    return {"curves": curves, "paired_final": paired}


def write_policy_outputs(output: Path, summary: dict[str, object], hops: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = summary["curves"]
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(10, 6.5), sharex=True)
    for col, condition in enumerate(CONDITIONS):
        for policy in POLICIES:
            pts = [c for c in curves if c["condition"] == condition and c["policy"] == policy]
            x = [c["hop"] for c in pts]
            axes[0, col].plot(x, [c["h_chain"]["mean"] for c in pts], marker="o", ms=3, label=policy)
            axes[1, col].plot(x, [c["psnr"]["mean"] if c["psnr"] else float("nan") for c in pts],
                              marker="o", ms=3, label=policy)
        axes[0, col].set_title(condition)
        axes[0, col].set_ylim(0, 1.05)
        axes[0, col].set_ylabel("History recovered (H_chain)")
        axes[1, col].set_ylabel("PSNR vs original (dB)")
        axes[1, col].set_xlabel("Hop")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "policy_curves.png", dpi=150)
    plt.close(fig)
    lines = [f"# Embedding policies (hop {hops})", "",
             "| condition | policy | H_chain | H_wm | latest_all | PSNR | marks | record_only |",
             "|---|---|---|---|---|---|---|---|"]
    for c in curves:
        if c["hop"] != hops:
            continue
        psnr = f"{c['psnr']['mean']:.2f}" if c["psnr"] else "n/a"
        lines.append(f"| {c['condition']} | {c['policy']} | {c['h_chain']['mean']:.3f} | {c['h_wm']['mean']:.3f} | "
                     f"{c['latest_all']['rate']:.3f} | {psnr} | {c['marks']:.2f} | {c['record_only_rate']:.2f} |")
    lines += ["", "| condition | a - b | metric | mean diff | 95% CI |", "|---|---|---|---|---|"]
    for p in summary["paired_final"]:
        lines.append(f"| {p['condition']} | {p['a']} - {p['b']} | {p['metric']} | {p['mean']:.3f} | "
                     f"[{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}] |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def run_fair_policy(config: Config, paths: list[Path], execution: tuple[str, dict[str, JsonValue]]) -> None:
    from five_watermarks import BASELINE_REVISION

    device, provenance = execution
    settings = config.fair_policy
    print(f"STAGE_ESTIMATES calibration=5-20min policies={settings.images} images x {len(POLICIES)} policies "
          f"x {len(CONDITIONS)} conditions x {settings.hops} hops; unbenchmarked GPU planning range 30-90min",
          flush=True)
    started = perf_counter()
    methods, calibrations = calibrated_methods(config, paths, device)
    timings = {"calibration_seconds": perf_counter() - started}
    split = config.fair.calibration_images
    policy_paths = paths[split:split + settings.images]
    evaluation = PolicyEvaluation(config.seed, split, methods, settings.hops, settings.depth_cap,
                                  settings.hop_jpeg_quality)
    print(f"STAGE policies start images={len(policy_paths)}", flush=True)
    started = perf_counter()
    rows = evaluation.run(policy_paths)
    timings["policy_seconds"] = perf_counter() - started
    summary = aggregate(rows, config.seed, settings.hops)
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_hop.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), allow_nan=False) + "\n")
    write_policy_outputs(output, summary, settings.hops)
    results = {
        "config": config.model_dump(mode="json"), "versions": provenance,
        "baseline_revision": BASELINE_REVISION,
        "calibration_filenames": [p.name for p in paths[:split]],
        "calibration": [asdict(c) for c in calibrations],
        "methods": [{"name": m.name, "strength": m.strength, "stream": m.stream,
                     "payload_length": m.codec.payload_length, "raw_length": m.codec.raw_length} for m in methods],
        "policy_filenames": [p.name for p in policy_paths],
        **summary, "timings": timings,
        "conventions": {
            "scenario": "Each hop one party receives the content with metadata stripped, writes a manifest and may embed. Preferred method per hop drawn uniformly from the five (SeedSequence([seed, image, 7000])), identical across policies and conditions (paired).",
            "policies": "same: method = image index mod 5 every hop. naive: preferred, no detection. cyclic: (index + hop - 1) mod 5. multiwm: detect via ID registry, inherit chains of all detected marks, embed preferred only if its method is absent and fewer than depth_cap methods are present, else record-only (newest detected mark re-resolves to the new manifest). detect_chain: detect and inherit like multiwm but always embed preferred (same-method overwrite allowed).",
            "detection": "Known-message verification against the image's own registry IDs: decode each embedded method once per hop, exact binomial p<=1e-3 on complete raw words. The party's detection equals the previous hop's reading. Registry matching against a global ID set would raise false matches; not modelled.",
            "metrics": "H_chain = |union of manifests resolved by verified marks| / hop. H_wm = verified marks / embedded marks. latest_all = latest mark of every embedded method verified. PSNR vs original after hop processing; identical images give null.",
            "conditions": "clean: no processing. jpeg85: Pillow JPEG quality hop_jpeg_quality, 4:2:0, after every hop including the last (platform re-encode).",
            "quality": "Fixed solo CalibrationSet strengths (42 +/-0.3 dB), same as the five-method cycle. Clip/round uint8 after every insertion.",
            "ci": "Bootstrap 1000 image resamples (stream 901) for means and paired final-hop differences; Wilson 95% for rates. No multiplicity correction.",
        },
    }
    with (output / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
    print("RESULT_JSON " + json.dumps({k: results[k] for k in ("methods", "paired_final", "timings")},
                                      separators=(",", ":"), allow_nan=False), flush=True)
