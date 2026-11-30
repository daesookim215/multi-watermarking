"""Calibrate the configured methods, then compare naive and multi-watermarking embedding policies."""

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
from distortions import CATEGORY, DISTORTIONS
from c2pa_ledger import C2paContext, C2paRecord, TestPki
from policy_eval import POLICIES, FinalRecord, HopRecord, PolicyEvaluation
from settings import POLICY_METHODS, Config

if TYPE_CHECKING:
    from runtime import JsonValue

COMPARISONS = (("multiwm", "naive"), ("multiwm", "cyclic"), ("multiwm", "detect_chain"), ("multiwm", "same"))


def calibrated_methods(config: Config, paths: list[Path], device: str) -> tuple[tuple[RepeatMethod, ...], list]:
    def five(name: str):
        from five_watermarks import BaselineWatermark, DwtDctSvdWatermark
        return DwtDctSvdWatermark() if name == "dwt_dct_svd" else BaselineWatermark(device, name)

    def invismark():
        from invismark_codec import InvisMarkWatermark
        return InvisMarkWatermark(device, config.invismark.repo, config.invismark.checkpoint)

    def trustmark():
        from wm import TrustMarkWatermark
        return TrustMarkWatermark(device, config.trustmark)

    def videoseal():
        from wm import VideoSealWatermark
        return VideoSealWatermark(device)

    calibration_set = CalibrationSet(config, tuple(paths[:config.fair.calibration_images]))
    registry = {
        "trustmark": trustmark,
        "videoseal": videoseal,
        "hidden": lambda: five("hidden"),
        "mbrs": lambda: five("mbrs"),
        "dwt_dct_svd": lambda: five("dwt_dct_svd"),
        "invismark": invismark,
    }
    # Streams stay tied to the scheme (its position in POLICY_METHODS), so a scheme's
    # payloads are identical across runs with different method subsets.
    factories = tuple((name, registry[name], POLICY_METHODS.index(name)) for name in config.fair_policy.methods)
    methods, calibrations = [], []
    for name, factory, i in factories:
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


def _baseline_revision(methods: tuple[str, ...]) -> str | None:
    if not {"hidden", "mbrs"} & set(methods):
        return None
    from five_watermarks import BASELINE_REVISION
    return BASELINE_REVISION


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
    conditions = sorted({r.condition for r in rows})
    paired = []
    for condition in conditions:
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


def aggregate_finals(finals: list[FinalRecord], seed: int) -> dict[str, object]:
    """Per (condition, distortion, policy) recovery after one ordinary edit of the final image,
    per-method survival of the latest mark, and paired multiwm differences on H_chain."""
    if not finals:
        return {"distortion_table": [], "distortion_paired": [], "method_survival": []}
    cells: dict[tuple[str, str, str], list[FinalRecord]] = defaultdict(list)
    for row in finals:
        cells[(row.condition, row.distortion, row.policy)].append(row)
    table = []
    for (condition, distortion, policy), group in sorted(cells.items()):
        table.append({
            "condition": condition, "distortion": distortion, "category": CATEGORY[distortion],
            "policy": policy, "n": len(group),
            "h_chain": _mean([r.h_chain for r in group], seed),
            "h_wm": _mean([r.h_wm for r in group], seed),
            "any_alive": _rate([r.any_alive for r in group]),
            "latest_all": _rate([r.latest_all for r in group]),
            "marks": sum(r.marks for r in group) / len(group),
        })
    survival: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    for row in finals:
        for method, ok in row.latest_by_method.items():
            survival[(row.condition, row.distortion, method)].append(ok)
    method_survival = [{"condition": c, "distortion": d, "method": m, **_rate(flags)}
                       for (c, d, m), flags in sorted(survival.items())]
    index = {(r.condition, r.distortion, r.policy, r.image): r for r in finals}
    paired = []
    for condition, distortion in sorted({(r.condition, r.distortion) for r in finals}):
        images = sorted({r.image for r in finals if r.condition == condition and r.distortion == distortion})
        for a, b in COMPARISONS:
            diffs = [index[(condition, distortion, a, i)].h_chain - index[(condition, distortion, b, i)].h_chain
                     for i in images]
            paired.append({"condition": condition, "distortion": distortion, "a": a, "b": b,
                           "metric": "h_chain", "n": len(diffs), **_mean(diffs, seed)})
    return {"distortion_table": table, "distortion_paired": paired, "method_survival": method_survival}


def aggregate_c2pa(records: list[C2paRecord], seed: int) -> list[dict[str, object]]:
    cells: dict[tuple[str, str], list[C2paRecord]] = defaultdict(list)
    for r in records:
        cells[(r.condition, r.policy)].append(r)
    out = []
    for (condition, policy), group in sorted(cells.items()):
        codes: dict[str, int] = defaultdict(int)
        for r in group:
            for code in r.codes:
                codes[code] += 1
        out.append({
            "condition": condition, "policy": policy, "n": len(group),
            "h_chain_c2pa": _mean([r.h_chain_c2pa for r in group], seed),
            "h_chain_sim": _mean([r.h_chain_sim for r in group], seed),
            "agreement": _rate([r.agrees for r in group]),
            "invalid_manifest_rate": sum(r.invalid_manifests for r in group) / max(1, sum(r.manifests_read for r in group)),
            "chain_fully_recovered": _rate([r.recovered_hops == r.hops for r in group]),
            "manifests_read": sum(r.manifests_read for r in group) / len(group),
            "resolved_manifests": sum(r.resolved_manifests for r in group) / len(group),
            "mean_store_bytes": sum(r.mean_store_bytes for r in group) / len(group),
            "sign_ms_per_hop": 1000 * sum(r.sign_seconds / r.hops for r in group) / len(group),
            "recover_ms": 1000 * sum(r.recover_seconds for r in group) / len(group),
            "codes_images": dict(codes),
        })
    return out


def c2pa_lines(table: list[dict[str, object]]) -> list[str]:
    if not table:
        return []
    lines = ["", "## C2PA end-to-end (hop-10 recovery through soft bindings)", "",
             "| condition | policy | H_chain C2PA | H_chain sim | agreement | full chain | invalid manifests | manifests read | store KB | sign ms/hop | recover ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in table:
        lines.append(f"| {c['condition']} | {c['policy']} | {c['h_chain_c2pa']['mean']:.3f} | {c['h_chain_sim']['mean']:.3f} | "
                     f"{c['agreement']['rate']:.3f} | {c['chain_fully_recovered']['rate']:.3f} | {c['invalid_manifest_rate']:.4f} | "
                     f"{c['manifests_read']:.2f} | {c['mean_store_bytes'] / 1024:.1f} | {c['sign_ms_per_hop']:.1f} | {c['recover_ms']:.1f} |")
    lines.append("")
    lines.append("Validation codes (images with code): " + json.dumps(
        {f"{c['condition']}/{c['policy']}": c["codes_images"] for c in table}))
    return lines


def write_distortion_outputs(output: Path, finals_summary: dict[str, object]) -> list[str]:
    table = finals_summary["distortion_table"]
    if not table:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    lines = []
    for condition in sorted({c["condition"] for c in table}):
        rows = [c for c in table if c["condition"] == condition]
        names = [d for d in DISTORTIONS if any(c["distortion"] == d for c in rows)]
        grid = np.array([[next(c["h_chain"]["mean"] for c in rows if c["distortion"] == d and c["policy"] == p)
                          for d in names] for p in POLICIES])
        fig, ax = plt.subplots(figsize=(11, 3.4))
        im = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(POLICIES)), POLICIES, fontsize=8)
        for y in range(grid.shape[0]):
            for x in range(grid.shape[1]):
                ax.text(x, y, f"{grid[y, x]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if grid[y, x] < 0.6 else "black")
        ax.set_title(f"H_chain after one edit of the hop-10 image ({condition})")
        fig.colorbar(im, ax=ax, fraction=0.02)
        fig.tight_layout()
        fig.savefig(output / f"distortion_hchain_{condition}.png", dpi=150)
        plt.close(fig)
        lines += ["", f"## Minor modifications on final image ({condition}): H_chain / any_alive", "",
                  "| distortion | " + " | ".join(POLICIES) + " |", "|---|" + "---|" * len(POLICIES)]
        for d in names:
            cells = []
            for p in POLICIES:
                c = next(c for c in rows if c["distortion"] == d and c["policy"] == p)
                cells.append(f"{c['h_chain']['mean']:.3f} / {c['any_alive']['rate']:.2f}")
            lines.append(f"| {d} | " + " | ".join(cells) + " |")
        survival = [s for s in finals_summary["method_survival"] if s["condition"] == condition]
        methods = sorted({s["method"] for s in survival})
        lines += ["", f"## Latest-mark survival by method ({condition}, pooled over policies)", "",
                  "| distortion | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
        for d in names:
            vals = [next((f"{s['rate']:.2f}" for s in survival if s["distortion"] == d and s["method"] == m), "n/a")
                    for m in methods]
            lines.append(f"| {d} | " + " | ".join(vals) + " |")
    return lines


def write_policy_outputs(output: Path, summary: dict[str, object], hops: int,
                         extra_lines: list[str] | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = summary["curves"]
    conditions = sorted({c["condition"] for c in curves})
    fig, axes = plt.subplots(2, len(conditions), figsize=(5 * len(conditions), 6.5), sharex=True, squeeze=False)
    for col, condition in enumerate(conditions):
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
    lines += extra_lines or []
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def run_fair_policy(config: Config, paths: list[Path], execution: tuple[str, dict[str, JsonValue]]) -> None:
    device, provenance = execution
    settings = config.fair_policy
    print(f"STAGE_ESTIMATES calibration=5-20min policies={settings.images} images x {len(POLICIES)} policies "
          f"x {len(settings.conditions)} conditions x {settings.hops} hops + final distortions on "
          f"{list(settings.distortion_conditions)}; methods={list(settings.methods)}; E4 (250 images, 3 conditions) "
          f"took 67min and E5 (50 images, C2PA) 12min on FWM-WS, planning range 45-90min",
          flush=True)
    started = perf_counter()
    methods, calibrations = calibrated_methods(config, paths, device)
    timings = {"calibration_seconds": perf_counter() - started}
    split = config.fair.calibration_images
    if settings.reembed:
        from policy_reembed import aggregate_reembed, evaluate_cross, evaluate_lookup, evaluate_same, write_reembed_outputs
        e9_paths = paths[split:split + settings.images]
        conds = tuple(settings.conditions)
        args = (settings.hop_jpeg_quality, settings.platform_resize)
        print(f"STAGE e9 start images={len(e9_paths)} rounds={settings.reembed_rounds} "
              f"index_sizes={list(settings.lookup_index_sizes)}", flush=True)
        started = perf_counter()
        same = evaluate_same(e9_paths, split, config.seed, methods, conds, settings.reembed_rounds,
                             tuple(settings.reembed_checkpoints), *args)
        timings["e9_same_seconds"] = perf_counter() - started
        started = perf_counter()
        cross = evaluate_cross(e9_paths, split, config.seed, methods, conds, *args)
        timings["e9_cross_seconds"] = perf_counter() - started
        started = perf_counter()
        lookup = evaluate_lookup(e9_paths, split, config.seed, methods, conds, tuple(settings.lookup_index_sizes), *args)
        timings["e9_lookup_seconds"] = perf_counter() - started
        meta = {"config": config.model_dump(mode="json"), "versions": provenance,
                "calibration": [asdict(c) for c in calibrations],
                "methods": [{"name": m.name, "strength": m.strength, "raw_length": m.codec.raw_length} for m in methods],
                "filenames": [p.name for p in e9_paths], "timings": timings,
                "conventions": {"e9": "Known-message test p<=1e-3 on raw bits for same/cross. same: rounds fresh messages (slot 300+r) embedded in sequence, platform re-encodes after every embedding; first/latest tested at checkpoints. cross: every ordered pair, A (slot 400) then B, platform after each embedding. lookup: asset = all schemes embedded in a per-image random order with registered IDs (slot 500); foreign = same with unregistered IDs (slot 600); unmarked = original. Each scheme decodes each query once; best match over an index of the 150 registered raw IDs plus uniform random raw distractors (stream 9900+scheme, nested across sizes); accept if binomial p of the best match passes alpha_1e-3, alpha_1e-6 or bonferroni (1e-3/size). TrustMark distractors are uniform raw words, not BCH codewords."}}
        write_reembed_outputs(config.output_dir, same, cross, lookup, aggregate_reembed(same, cross, lookup), meta)
        if settings.reembed_only:
            return
    if settings.fpr_images:
        from policy_fpr import aggregate_fpr, evaluate_fpr, write_fpr_outputs
        first = split + settings.images
        fpr_paths = paths[first:first + settings.fpr_images]
        print(f"STAGE fpr start images={len(fpr_paths)} references={settings.fpr_references}", flush=True)
        started = perf_counter()
        fpr_rows = evaluate_fpr(fpr_paths, first, config.seed, methods, tuple(settings.conditions),
                                settings.fpr_references, settings.hop_jpeg_quality, settings.platform_resize)
        timings["fpr_seconds"] = perf_counter() - started
        meta = {"config": config.model_dump(mode="json"), "versions": provenance,
                "calibration": [asdict(c) for c in calibrations],
                "methods": [{"name": m.name, "strength": m.strength, "raw_length": m.codec.raw_length} for m in methods],
                "fpr_filenames": [p.name for p in fpr_paths], "timings": timings,
                "conventions": {"fpr": "Each detector decodes, once per image and condition, the unmarked original, the original marked by each other scheme alone, and by all other schemes; the bits are scored against fpr_references independent uniform raw words (stream 9500+100*detector+k) with the policy test (exact binomial p<=1e-3; p<=1e-6 also reported). Other schemes embed at their calibrated strengths with messages from stream 9100+index. platform = one resize 0.75 down-up + JPEG q85. Wilson intervals pool references and images, so they are optimistic where references on one image correlate; images_with_false reports the image-level count."}}
        write_fpr_outputs(config.output_dir, fpr_rows, aggregate_fpr(fpr_rows), meta)
        if settings.fpr_only:
            return
    policy_paths = paths[split:split + settings.images]
    evaluation = PolicyEvaluation(config.seed, split, methods, settings.hops, settings.depth_cap,
                                  settings.hop_jpeg_quality, tuple(settings.conditions), settings.platform_resize,
                                  tuple(settings.distortion_conditions),
                                  c2pa=C2paContext(TestPki.generate()) if settings.c2pa else None)
    print(f"STAGE policies start images={len(policy_paths)}", flush=True)
    started = perf_counter()
    rows, finals = evaluation.run(policy_paths)
    timings["policy_seconds"] = perf_counter() - started
    summary = aggregate(rows, config.seed, settings.hops)
    finals_summary = aggregate_finals(finals, config.seed)
    c2pa_table = aggregate_c2pa(evaluation.c2pa_records, config.seed)
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_hop.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), allow_nan=False) + "\n")
    if finals:
        with (output / "per_distortion.jsonl").open("w", encoding="utf-8") as handle:
            for row in finals:
                handle.write(json.dumps(asdict(row), allow_nan=False) + "\n")
    if evaluation.c2pa_records:
        with (output / "per_image_c2pa.jsonl").open("w", encoding="utf-8") as handle:
            for record in evaluation.c2pa_records:
                handle.write(json.dumps(asdict(record), allow_nan=False) + "\n")
        if evaluation.c2pa_examples:
            (output / "example_manifest.json").write_text(json.dumps(evaluation.c2pa_examples[0], indent=2), encoding="utf-8")
    write_policy_outputs(output, summary, settings.hops,
                         write_distortion_outputs(output, finals_summary) + c2pa_lines(c2pa_table))
    results = {
        "config": config.model_dump(mode="json"), "versions": provenance,
        "baseline_revision": _baseline_revision(settings.methods),
        "invismark": ({"repo": str(config.invismark.repo), "checkpoint": str(config.invismark.checkpoint)}
                      if "invismark" in settings.methods else None),
        "calibration_filenames": [p.name for p in paths[:split]],
        "calibration": [asdict(c) for c in calibrations],
        "methods": [{"name": m.name, "strength": m.strength, "stream": m.stream,
                     "payload_length": m.codec.payload_length, "raw_length": m.codec.raw_length} for m in methods],
        "policy_filenames": [p.name for p in policy_paths],
        **summary, **finals_summary, "c2pa": c2pa_table, "timings": timings,
        "conventions": {
            "scenario": "Each hop one party receives the content with metadata stripped, writes a manifest and may embed. Preferred method per hop drawn uniformly from the configured methods (SeedSequence([seed, image, 7000])), identical across policies and conditions (paired).",
            "policies": "same: method = image index mod n every hop. naive: preferred, no detection. cyclic: (index + hop - 1) mod n. multiwm: detect via ID registry, inherit chains of all detected marks, embed preferred only if its method is absent and fewer than depth_cap methods are present, else record-only (newest detected mark re-resolves to the new manifest). detect_chain: detect and inherit like multiwm but always embed preferred (same-method overwrite allowed).",
            "detection": "Known-message verification against the image's own registry IDs: decode each embedded method once per hop, exact binomial p<=1e-3 on complete raw words. The party's detection equals the previous hop's reading. Registry matching against a global ID set would raise false matches; not modelled.",
            "metrics": "H_chain = |union of manifests resolved by verified marks| / hop. H_wm = verified marks / embedded marks. latest_all = latest mark of every embedded method verified. PSNR vs original after hop processing; identical images give null.",
            "conditions": "clean: no processing. jpeg85: Pillow JPEG quality hop_jpeg_quality, 4:2:0, after every hop including the last (platform re-encode). platform: LANCZOS resize to platform_resize x 512 and back, then the same JPEG, after every hop.",
            "c2pa": "If fair_policy.c2pa: every hop signs a sidecar C2PA manifest (c2pa-python 0.39 / c2pa-rs 0.92, ES256, run-time test CA set as the only trust anchor): c2pa.actions.v2 (created | opened [+ placed] [+ watermarked]), c2pa.soft-binding {alg org.multiwm.<method>, value base64(payload)} for the embedded mark or, if record-only, the newest detected mark, org.multiwm.hop {hop, parents}, and parent manifests (registry resolutions of detected marks) as URN-referenced ingredients. The manifest never travels with the pixels. Registry (alg, value) -> latest URN; repository URN -> store. At hop 10 verified marks are resolved, the graph walked via parents, each manifest validated against the distributed pixels (assertion.dataHash.mismatch is expected; any other code counts as invalid). agreement = C2PA-recovered hop fraction equals the simulated H_chain.",
            "distortions": "For each condition in distortion_conditions, the hop-10 image of every policy goes once through each edit in distortions.DISTORTIONS (mirroring Cal. B&P 22757.1 minor modifications; blur is extra) and is verified against all embedded marks with the same test. H_chain denominator = hops. any_alive = at least one embedded mark verified. latest_by_method pooled over policies.",
            "quality": "Fixed solo CalibrationSet strengths (42 +/-0.3 dB), same protocol as the five-method cycle. Clip/round uint8 after every insertion.",
            "ci": "Bootstrap 1000 image resamples (stream 901) for means and paired final-hop differences; Wilson 95% for rates. No multiplicity correction.",
        },
    }
    with (output / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
    headline = [p for p in finals_summary["distortion_paired"] if p["b"] in ("same", "detect_chain")]
    results_head = {k: results[k] for k in ("methods", "paired_final", "timings")}
    results_head["distortion_paired_vs_same_detect_chain"] = headline
    results_head["c2pa"] = [{k: c[k] for k in ("condition", "policy", "h_chain_c2pa", "agreement", "invalid_manifest_rate")}
                            for c in c2pa_table]
    print("RESULT_JSON " + json.dumps(results_head,
                                      separators=(",", ":"), allow_nan=False), flush=True)
