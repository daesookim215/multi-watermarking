"""Markdown tables and English-labeled figures for the five-method experiment."""

from pathlib import Path

import numpy as np

from five_evaluation import FalsePositive, PairCell
from five_records import CycleResults, METHOD_NAMES


def write_five_outputs(directory: Path, cycle: CycleResults,
                       pairs: tuple[PairCell, ...], controls: tuple[FalsePositive, ...]) -> None:
    # All four inputs are artifacts of one experiment; keeping this writer together
    # makes the table and plot axes use the same method/round ordering.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall = [r for r in cycle.rounds if r.rotation == "all"]
    with (directory / "summary.md").open("w", encoding="utf-8") as handle:
        handle.write("# Fair five-method cycle\n\nKnown-message verification: raw-binomial p <= 0.001. "
                     "Rates: Wilson 95%; accuracy/PSNR: image bootstrap 95%. "
                     "Missing methods before their first insertion are absent, not failures.\n\n")
        for rotation in ("all", *(f"rotation_{i}" for i in range(5))):
            handle.write(f"## A: {rotation}\n\n| Round | " + " | ".join(METHOD_NAMES) + " | All5 | PSNR dB |\n")
            handle.write("| --- |" + " --- |" * 7 + "\n")
            for row in (r for r in cycle.rounds if r.rotation == rotation):
                cells = []
                for name in METHOD_NAMES:
                    score = row.latest.get(name)
                    cells.append(f"{score.verified.rate:.3f} [{score.verified.ci[0]:.3f}, "
                                 f"{score.verified.ci[1]:.3f}]" if score else "—")
                all5 = row.all5_latest_verified
                cells.append(f"{all5.rate:.3f} [{all5.ci[0]:.3f}, {all5.ci[1]:.3f}]" if all5 else "—")
                cells.append(f"{row.psnr.mean:.2f} [{row.psnr.ci[0]:.2f}, {row.psnr.ci[1]:.2f}]"
                             if row.psnr else "infinite")
                handle.write(f"| {row.k} | " + " | ".join(cells) + " |\n")
            handle.write("\n")
        handle.write("## B: A verified after B overwrites\n\nRows=A, columns=B. Diagonal untested (20 ordered pairs).\n\n")
        handle.write("| A / B | " + " | ".join(METHOD_NAMES) + " |\n| --- |" + " --- |" * 5 + "\n")
        lookup = {(p.first, p.second): p for p in pairs}
        for a in METHOD_NAMES:
            values = []
            for b in METHOD_NAMES:
                cell = lookup.get((a, b))
                rate = cell.after.verified if cell else None
                values.append(f"{rate.rate:.3f} [{rate.ci[0]:.3f}, {rate.ci[1]:.3f}]" if rate else "—")
            handle.write(f"| {a} | " + " | ".join(values) + " |\n")
        handle.write("\nPair JSON also reports solo A, A bit accuracy, B verification, unconditional erasure "
                     "and erasure conditional on solo A verifying.\n\n## C: Empirical false positives\n\n"
                     "| Detector | Image source | FPR | Wilson 95% | n |\n| --- | --- | --- | --- | --- |\n")
        for row in controls:
            rate = row.verified
            handle.write(f"| {row.detector} | {row.source} | {rate.rate:.4f} | "
                         f"[{rate.ci[0]:.4f}, {rate.ci[1]:.4f}] | {rate.n} |\n")
        handle.write("\nFull native recovery, first-cycle IDs, per-message survival/overwrite ages and "
                     "bootstrap intervals are in cycle_results.json/results.json. "
                     "Known-message FPR uses independent uniform raw words, not a blind detector threshold.\n")
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for name in METHOD_NAMES:
        rows = [r for r in overall if name in r.latest]
        axes[0].plot([r.k for r in rows], [r.latest[name].bit_acc.mean for r in rows], label=name)
        axes[0].fill_between([r.k for r in rows], [r.latest[name].bit_acc.ci[0] for r in rows],
                             [r.latest[name].bit_acc.ci[1] for r in rows], alpha=0.12)
    axes[0].set(ylabel="Latest ID bit accuracy", ylim=(0, 1.03), title="Five-method round-robin cycle")
    axes[0].legend(ncol=3)
    axes[1].plot([r.k for r in overall], [r.psnr.mean if r.psnr else np.nan for r in overall])
    axes[1].fill_between([r.k for r in overall], [r.psnr.ci[0] if r.psnr else np.nan for r in overall],
                         [r.psnr.ci[1] if r.psnr else np.nan for r in overall], alpha=0.2)
    axes[1].set(xlabel="Insertion round", ylabel="PSNR vs original (dB)", xticks=range(1, 21))
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(directory / "five_cycle.png", dpi=150)
    plt.close(fig)
    matrix = np.full((5, 5), np.nan)
    for cell in pairs:
        matrix[METHOD_NAMES.index(cell.first), METHOD_NAMES.index(cell.second)] = cell.after.verified.rate
    fig, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    shown = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
    for i in range(5):
        for j in range(5):
            axis.text(j, i, "N/A" if np.isnan(matrix[i, j]) else f"{matrix[i, j]:.3f}",
                      ha="center", va="center", color="black" if np.isnan(matrix[i, j]) or matrix[i, j] > 0.6 else "white")
    axis.set(xticks=range(5), yticks=range(5), xticklabels=METHOD_NAMES, yticklabels=METHOD_NAMES,
             xlabel="Overwriting method B", ylabel="First method A", title="A verified after B (p <= 0.001)")
    plt.setp(axis.get_xticklabels(), rotation=30, ha="right")
    fig.colorbar(shown, ax=axis, label="Verification rate")
    fig.savefig(directory / "pair_matrix.png", dpi=150)
    plt.close(fig)
