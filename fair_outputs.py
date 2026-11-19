from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fair_records import FairAggregate, FairObservation


def write_csv(path: Path, rows: list[FairObservation]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        first = asdict(rows[0])
        context = first.pop("context")
        writer = csv.DictWriter(handle, fieldnames=[*context, *first])
        writer.writeheader()
        for row in rows:
            data = asdict(row)
            context = data.pop("context")
            writer.writerow({**context, **data})


def write_summary(path: Path, aggregates: list[FairAggregate]) -> None:
    lines = ["# Fair comparison", "", "Cells: verified@1e-3 % (Wilson 95% CI) / raw bit accuracy.",
             "PSNR is pre-attack marked-vs-original quality; controls use the same attacks.", ""]
    for point in ("default", "psnr_matched"):
        if not any(row.quality_point == point for row in aggregates):
            continue
        lines.extend([f"## {point}", "", "| Attack | TrustMark | VideoSeal |",
                      "| --- | --- | --- |"])
        groups = {(row.attack, row.method): row for row in aggregates if row.quality_point == point}
        attacks = list(dict.fromkeys(row.attack for row in aggregates if row.quality_point == point))
        for attack in attacks:
            cells = []
            for method in ("trustmark", "videoseal"):
                row = groups[attack, method]
                rate = row.verified_rate_1e3
                cells.append(f"{100 * rate.rate:.1f}% ({100 * rate.ci[0]:.1f}-{100 * rate.ci[1]:.1f}) / {row.raw_bit_accuracy.mean:.4f}")
            lines.append(f"| {attack} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
