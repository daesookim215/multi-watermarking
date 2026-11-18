from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from fair_stats import MeanCI, RateCI, bootstrap_mean, match_score, wilson
from messages import payload
from watermark_types import FairWatermark, RawDecoded


@dataclass(frozen=True, slots=True)
class FairContext:
    image_index: int
    source_file: str
    quality_point: str
    method: str
    attack: str
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class Reference:
    payload: str
    raw: str
    control: str


def fair_reference(method: FairWatermark, seed: int, index: int) -> Reference:
    """Use fair's independent payload and uniform raw-null streams."""
    stream = {"trustmark": 111, "videoseal": 121}[method.name]
    message = payload(method.payload_length, (seed, index, stream))
    return Reference(message, method.raw_reference(message),
                     payload(method.raw_length, (seed, index, stream + 1)))


@dataclass(frozen=True, slots=True)
class FairObservation:
    context: FairContext
    payload: str
    reference_bits: str
    decoded_raw_bits: str
    decoded_native_bits: str
    raw_bit_accuracy: float
    verification_pvalue: float
    verified_1e3: bool
    verified_1e6: bool
    native_id_recovery: bool
    native_detected: bool | None
    psnr_db: float | None
    psnr_infinite: bool
    control_reference_bits: str
    control_decoded_raw_bits: str
    control_pvalue: float
    control_verified_1e3: bool
    control_verified_1e6: bool


@dataclass(frozen=True, slots=True)
class FairAggregate:
    quality_point: str
    method: str
    attack: str
    n: int
    raw_bit_accuracy: MeanCI
    verified_rate_1e3: RateCI
    verified_rate_1e6: RateCI
    native_id_recovery: RateCI
    native_detection_rate: RateCI | None
    mean_psnr: float | None
    psnr_infinite_n: int
    empirical_fpr_1e3: RateCI
    empirical_fpr_1e6: RateCI


@dataclass(frozen=True, slots=True)
class Reading:
    marked: RawDecoded
    control: RawDecoded
    psnr: float


class FairRecorder:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rows: list[FairObservation] = []

    def record(self, context: FairContext, reference: Reference, reading: Reading) -> None:
        accuracy, pvalue = match_score(reading.marked.bits, reference.raw)
        _, control_p = match_score(reading.control.bits, reference.control)
        native = reading.marked.native
        self.rows.append(FairObservation(
            context, reference.payload, reference.raw, reading.marked.bits, native.bits,
            accuracy, pvalue, pvalue <= 1e-3, pvalue <= 1e-6,
            native.bits == reference.payload, native.detected,
            reading.psnr if isfinite(reading.psnr) else None, not isfinite(reading.psnr),
            reference.control, reading.control.bits, control_p, control_p <= 1e-3, control_p <= 1e-6,
        ))

    def aggregates(self) -> list[FairAggregate]:
        groups: dict[tuple[str, str, str], list[FairObservation]] = {}
        for row in self.rows:
            key = (row.context.quality_point, row.context.method, row.context.attack)
            groups.setdefault(key, []).append(row)
        output = []
        for (point, method, attack), rows in groups.items():
            native_flags = [r.native_detected for r in rows if r.native_detected is not None]
            infinite_n = sum(r.psnr_infinite for r in rows)
            qualities = [r.psnr_db for r in rows if r.psnr_db is not None]
            output.append(FairAggregate(
                point, method, attack, len(rows),
                bootstrap_mean([r.raw_bit_accuracy for r in rows], self.seed),
                wilson([r.verified_1e3 for r in rows]), wilson([r.verified_1e6 for r in rows]),
                wilson([r.native_id_recovery for r in rows]),
                wilson(native_flags) if native_flags else None,
                None if infinite_n else fmean(qualities), infinite_n,
                wilson([r.control_verified_1e3 for r in rows]),
                wilson([r.control_verified_1e6 for r in rows]),
            ))
        return output
