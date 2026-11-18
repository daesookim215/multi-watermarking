"""Paired layered observations, scored and summarized by the fair recorder."""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from fair_records import FairObservation, FairRecorder
from fair_stats import MeanCI, RateCI, wilson

CONDITIONS: Final = ("tm_only", "vs_only", "tm_then_vs", "vs_then_tm")


@dataclass(frozen=True, slots=True)
class LayeredAggregate:
    condition: str
    attack: str
    n: int
    tm_verified: RateCI
    vs_verified: RateCI
    both_verified: RateCI
    tm_raw_bit_acc: MeanCI
    vs_raw_bit_acc: MeanCI
    tm_native_id_recovery: RateCI
    vs_native_id_recovery: RateCI
    mean_psnr: float | None
    psnr_infinite_n: int


@dataclass(frozen=True, slots=True)
class LayeredPair:
    condition: str
    tm: FairObservation
    vs: FairObservation

    @property
    def both_verified(self) -> bool:
        return self.tm.verified_1e3 and self.vs.verified_1e3


class LayeredRecorder:
    """Accumulate fair observations by condition and retain image-level pairing."""

    def __init__(self, seed: int) -> None:
        self.fair = {condition: FairRecorder(seed) for condition in CONDITIONS}
        self.pairs: list[LayeredPair] = []

    def aggregates(self) -> list[LayeredAggregate]:
        output = []
        for condition, recorder in self.fair.items():
            cells = {(r.attack, r.method): r for r in recorder.aggregates()}
            attacks = list(dict.fromkeys(r.context.attack for r in recorder.rows))
            for attack in attacks:
                tm, vs = cells[attack, "trustmark"], cells[attack, "videoseal"]
                pairs = [p for p in self.pairs if p.condition == condition and p.tm.context.attack == attack]
                output.append(LayeredAggregate(
                    condition, attack, tm.n, tm.verified_rate_1e3, vs.verified_rate_1e3,
                    wilson([p.both_verified for p in pairs]),
                    tm.raw_bit_accuracy, vs.raw_bit_accuracy,
                    tm.native_id_recovery, vs.native_id_recovery,
                    tm.mean_psnr, tm.psnr_infinite_n,
                ))
        return output

    def write_csv(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = None
            for pair in self.pairs:
                data = {"condition": pair.condition, **asdict(pair.tm.context),
                        "both_verified": pair.both_verified}
                data.pop("method")
                for prefix, observation in (("tm", pair.tm), ("vs", pair.vs)):
                    values = asdict(observation)
                    values.pop("context")
                    data.update({f"{prefix}_{key}": value for key, value in values.items()})
                    data[f"{prefix}_verified"] = observation.verified_1e3
                    data[f"{prefix}_raw_bit_acc"] = observation.raw_bit_accuracy
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(data))
                    writer.writeheader()
                writer.writerow(data)


def write_summary(path: Path, aggregates: list[LayeredAggregate]) -> None:
    lines = ["# Fair layered", "", "Cells: TM % / VS % / both % (verified at p <= 1e-3).",
             "Absent-method rates in single-method conditions are unembedded controls.", "",
             "| Attack | " + " | ".join(CONDITIONS) + " |", "| --- | --- | --- | --- | --- |"]
    cells = {(r.condition, r.attack): r for r in aggregates}
    for attack in dict.fromkeys(r.attack for r in aggregates):
        values = []
        for condition in CONDITIONS:
            row = cells[condition, attack]
            values.append(" / ".join(f"{100 * rate.rate:.1f}%" for rate in
                                     (row.tm_verified, row.vs_verified, row.both_verified)))
        lines.append(f"| {attack} | " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
