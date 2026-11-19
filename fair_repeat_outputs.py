"""Compact repeated-embedding CSV, report, and paper-style curve artifacts."""

import csv
from math import isfinite
from pathlib import Path

from fair_repeat_records import RepeatAggregate, RepeatRecorder
from fair_stats import MeanCI, RateCI


def write_per_image(path: Path, recorder: RepeatRecorder) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_index", "source_file", "method", "attack", "k", "layer",
                         "raw_bit_acc", "pvalue", "verified", "native_id_recovery",
                         "psnr_vs_original", "psnr_infinite", "psnr_after_removal",
                         "removal_psnr_infinite", "latest_bit_acc", "ecc_failed", "payload_raw_fallback"))
        for row in recorder.rows:
            c = row.context
            for layer in row.layers:
                writer.writerow((c.image_index, c.source_file, c.method, c.attack, c.k,
                                 layer.layer, layer.raw_bit_acc, layer.pvalue, layer.verified,
                                 layer.native_id_recovery, c.psnr if isfinite(c.psnr) else None,
                                 not isfinite(c.psnr),
                                 c.removal_psnr if c.removal_psnr is not None and isfinite(c.removal_psnr) else None,
                                 c.removal_psnr is not None and not isfinite(c.removal_psnr),
                                 row.latest_bit_acc, row.ecc_failed, row.payload_raw_fallback))


def format_rate(rate: RateCI | None) -> str:
    if rate is None:
        return "—"
    return f"{100 * rate.rate:.1f}% [{100 * rate.ci[0]:.1f}, {100 * rate.ci[1]:.1f}]"


def format_mean(mean: MeanCI | None) -> str:
    if mean is None:
        return "—"
    return f"{mean.mean:.3f} [{mean.ci[0]:.3f}, {mean.ci[1]:.3f}]"


def write_repeat_summary(path: Path, rows: list[RepeatAggregate]) -> None:
    lines = ["# Fair repeat", "", "95% Wilson rate CI; image-bootstrap mean CI.",
             "Main curves: none; JPEG50 is supplementary. PSNR is pre-attack vs original.",
             "TM payload accuracy uses raw first 61 bits on ECC/schema failure; see fallback counts.", ""]
    groups = dict.fromkeys((r.method, r.attack) for r in rows)
    for method, attack in groups:
        lines.extend([f"## {method} / {attack}", "",
                      "| k | 최신 검출 | 첫 메시지 검출 | 이전 중 하나라도 | 전부 | PSNR | Latest payload bit acc | Latest raw bit acc | ECC failed / raw fallback |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for row in rows:
            if (row.method, row.attack) != (method, attack):
                continue
            lines.append(f"| {row.k} | {format_rate(row.latest_verified)} | {format_rate(row.first_verified)} | "
                         f"{format_rate(row.any_prior_verified)} | {format_rate(row.all_verified)} | "
                         f"{format_mean(row.mean_psnr_vs_original)} | {format_mean(row.latest_bit_acc)} | "
                         f"{format_mean(row.latest_raw_bit_acc)} | {row.ecc_failure_n} / {row.payload_raw_fallback_n} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_curve_csv(path: Path, rows: list[RepeatAggregate]) -> None:
    fields = ("mean_psnr_vs_original", "latest_bit_acc", "latest_raw_bit_acc", "mean_psnr_after_removal")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("method", "attack", "k", "n",
                         *(f"{name}_{suffix}" for name in fields for suffix in ("mean", "ci_low", "ci_high")),
                         "psnr_infinite_n", "removal_psnr_infinite_n", "ecc_failure_n", "payload_raw_fallback_n"))
        for row in rows:
            means = (row.mean_psnr_vs_original, row.latest_bit_acc, row.latest_raw_bit_acc,
                     row.mean_psnr_after_removal)
            values = [v for mean in means for v in ((mean.mean, *mean.ci) if mean is not None else (None,) * 3)]
            writer.writerow((row.method, row.attack, row.k, row.n, *values,
                             row.psnr_infinite_n, row.removal_psnr_infinite_n,
                             row.ecc_failure_n, row.payload_raw_fallback_n))


def plot_curves(path: Path, rows: list[RepeatAggregate]) -> str:
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        return "matplotlib unavailable; rewatermark_curve.csv written"
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7), layout="constrained")
    for method in dict.fromkeys(r.method for r in rows):
        series = [r for r in rows if r.method == method and r.attack == "none"]
        x = [r.k for r in series]
        for ax, means in zip(axes, ([r.mean_psnr_vs_original for r in series],
                                   [r.latest_bit_acc for r in series]), strict=True):
            y = [m.mean if m is not None else float("nan") for m in means]
            line, = ax.plot(x, y, marker="o", markersize=3, label=method)
            ax.fill_between(x, [m.ci[0] if m is not None else float("nan") for m in means],
                            [m.ci[1] if m is not None else float("nan") for m in means],
                            alpha=0.15, color=line.get_color())
    axes[0].set_ylabel("PSNR vs original (dB)")
    axes[1].set_ylabel("Latest watermark bit accuracy")
    axes[1].set_xlabel("Watermark times")
    axes[1].set_ylim(0, 1.02)
    maximum = max(r.k for r in rows)
    axes[1].set_xticks(range(1, maximum + 1))
    axes[1].set_xlim(0.7, maximum + 0.3)
    axes[0].set_title("Re-watermarking performance (none, fair PSNR matched)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return "rewatermark.png written; latest payload accuracy, 95% CI shading; full raw accuracy in CSV/JSON"


def write_repeat_outputs(output: Path, recorder: RepeatRecorder, rows: list[RepeatAggregate]) -> str:
    write_per_image(output / "per_image.csv", recorder)
    write_repeat_summary(output / "summary.md", rows)
    write_curve_csv(output / "rewatermark_curve.csv", rows)
    return plot_curves(output / "rewatermark.png", rows)
