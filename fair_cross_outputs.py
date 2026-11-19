"""Cross-method report, plotting data, and two-panel presentation figure."""

import csv
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from fair_cross_records import CrossAggregate, CrossRecorder
from fair_repeat_outputs import format_mean, format_rate


def write_cross_summary(path: Path, rows: list[CrossAggregate]) -> None:
    lines = ["# Fair cross repeat", "", "None only; fixed solo fair PSNR-matched strengths.",
             "95% Wilson rate CI; image-bootstrap mean CI. PSNR is vs original.",
             "TM accuracy: ECC 61-bit payload, raw systematic fallback on ECC/schema failure; VS: 256 bits.", ""]
    for condition in dict.fromkeys(r.condition for r in rows):
        lines.extend([f"## {condition}", "",
                      "| k | First ID bit acc | First ID verified | Latest bit acc | Latest verified | PSNR (dB) |",
                      "| --- | --- | --- | --- | --- | --- |"])
        for row in rows:
            if row.condition == condition:
                lines.append(f"| {row.k} | {format_mean(row.first_bit_acc)} | {format_rate(row.first_verified)} | "
                             f"{format_mean(row.latest_bit_acc)} | {format_rate(row.latest_verified)} | "
                             f"{format_mean(row.mean_psnr_vs_original)} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_cross_curve(path: Path, rows: list[CrossAggregate]) -> None:
    means = ("first_bit_acc", "first_raw_bit_acc", "latest_bit_acc", "latest_raw_bit_acc",
             "latest_A_bit_acc", "latest_A_raw_bit_acc", "mean_psnr_vs_original")
    rates = ("first_verified", "first_native_id_recovery", "latest_verified", "latest_A_verified")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("condition", "attack", "k", "n", "first_method", "latest_method",
                         *(f"{name}_{suffix}" for name in means for suffix in ("mean", "ci_low", "ci_high")),
                         *(f"{name}_{suffix}" for name in rates for suffix in ("rate", "ci_low", "ci_high")),
                         "psnr_infinite_n"))
        for row in rows:
            data = asdict(row)
            values = [v for name in means for v in
                      ((data[name]["mean"], *data[name]["ci"]) if data[name] is not None else (None,) * 3)]
            flags = [v for name in rates for v in (data[name]["rate"], *data[name]["ci"])]
            writer.writerow((row.condition, row.attack, row.k, row.n, row.layer_methods[0], row.layer_methods[-1],
                             *values, *flags, row.psnr_infinite_n))


def write_cross_per_image(path: Path, recorder: CrossRecorder) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_index", "source_file", "condition", "attack", "k", "layer", "method",
                         "bit_acc", "raw_bit_acc", "pvalue", "verified", "native_id_recovery",
                         "ecc_failed", "payload_raw_fallback", "psnr_vs_original", "psnr_infinite"))
        for row in recorder.rows:
            c = row.context
            for layer in row.layers:
                s = layer.score
                writer.writerow((c.image_index, c.source_file, c.method, c.attack, c.k, s.layer, layer.method,
                                 layer.bit_acc, s.raw_bit_acc, s.pvalue, s.verified, s.native_id_recovery,
                                 layer.ecc_failed, layer.payload_raw_fallback,
                                 c.psnr if isfinite(c.psnr) else None, not isfinite(c.psnr)))


def plot_cross_curves(path: Path, rows: list[CrossAggregate]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7), layout="constrained")
    for condition in dict.fromkeys(r.condition for r in rows):
        series = [r for r in rows if r.condition == condition]
        x = [r.k for r in series]
        first = [r.first_bit_acc for r in series]
        latest = [r.latest_bit_acc for r in series]
        line, = axes[0].plot(x, [m.mean for m in first], marker="o", markersize=3,
                             linewidth=2.6, label=f"{condition}: first ID")
        color = line.get_color()
        axes[0].fill_between(x, [m.ci[0] for m in first], [m.ci[1] for m in first], color=color, alpha=0.15)
        axes[0].plot(x, [m.mean for m in latest], color=color, linewidth=1, linestyle="--",
                     label=f"{condition}: latest")
        axes[0].fill_between(x, [m.ci[0] for m in latest], [m.ci[1] for m in latest], color=color, alpha=0.07)
        quality = [r.mean_psnr_vs_original for r in series]
        axes[1].plot(x, [m.mean if m is not None else float("nan") for m in quality],
                     marker="o", markersize=3, color=color, label=condition)
        axes[1].fill_between(x, [m.ci[0] if m is not None else float("nan") for m in quality],
                             [m.ci[1] if m is not None else float("nan") for m in quality], color=color, alpha=0.15)
    axes[0].set_ylabel("Bit Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("Cross re-watermarking (none, fair PSNR matched)")
    axes[1].set_ylabel("PSNR vs original (dB)")
    axes[1].set_xlabel("Watermark times")
    maximum = max(r.k for r in rows)
    axes[1].set_xticks(range(1, maximum + 1))
    axes[1].set_xlim(0.7, maximum + 0.3)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return "cross_rewatermark.png written; bold first ID / thin dashed latest, 95% CI shading"


def write_cross_outputs(output: Path, recorder: CrossRecorder, rows: list[CrossAggregate]) -> str:
    write_cross_summary(output / "summary.md", rows)
    write_cross_curve(output / "cross_curve.csv", rows)
    write_cross_per_image(output / "per_image.csv", recorder)
    return plot_cross_curves(output / "cross_rewatermark.png", rows)
