"""Cross-method layer scoring using fair_repeat's payload and raw-bit rules."""

from dataclasses import dataclass, replace
from math import isfinite

from fair_repeat_records import LayerScore, RepeatContext, RepeatReference, quality_mean, score_repeat
from fair_stats import MeanCI, RateCI, bootstrap_mean, wilson
from watermark_types import RawDecoded


@dataclass(frozen=True, slots=True)
class CrossReference:
    method: str
    reference: RepeatReference


@dataclass(frozen=True, slots=True)
class CrossLayer:
    method: str
    score: LayerScore
    bit_acc: float
    ecc_failed: bool
    payload_raw_fallback: bool


@dataclass(frozen=True, slots=True)
class CrossObservation:
    context: RepeatContext
    layers: tuple[CrossLayer, ...]

    @property
    def latest_A(self) -> CrossLayer:
        return next(layer for layer in reversed(self.layers) if layer.method == self.layers[0].method)


def score_cross(decoded: dict[str, RawDecoded], references: list[CrossReference],
                context: RepeatContext) -> CrossObservation:
    layers = []
    for i, reference in enumerate(references, start=1):
        scored = score_repeat(decoded[reference.method], [reference.reference], context)
        layers.append(CrossLayer(reference.method, replace(scored.layers[0], layer=i),
                                 scored.latest_bit_acc, scored.ecc_failed, scored.payload_raw_fallback))
    return CrossObservation(context, tuple(layers))


@dataclass(frozen=True, slots=True)
class CrossAggregate:
    condition: str
    attack: str
    k: int
    n: int
    layer_methods: tuple[str, ...]
    first_bit_acc: MeanCI
    first_raw_bit_acc: MeanCI
    first_verified: RateCI
    first_native_id_recovery: RateCI
    latest_bit_acc: MeanCI
    latest_raw_bit_acc: MeanCI
    latest_verified: RateCI
    latest_native_id_recovery: RateCI
    latest_A_bit_acc: MeanCI
    latest_A_raw_bit_acc: MeanCI
    latest_A_verified: RateCI
    latest_A_native_id_recovery: RateCI
    per_layer_verified: tuple[RateCI, ...]
    mean_psnr_vs_original: MeanCI | None
    psnr_infinite_n: int
    first_ecc_failure_n: int
    first_payload_raw_fallback_n: int
    latest_ecc_failure_n: int
    latest_payload_raw_fallback_n: int
    latest_A_ecc_failure_n: int
    latest_A_payload_raw_fallback_n: int


class CrossRecorder:
    """Mutable accumulator with image-level pairing and one null trial per decoder/image."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rows: list[CrossObservation] = []
        self.controls: dict[tuple[str, str], list[bool]] = {}

    def aggregates(self) -> list[CrossAggregate]:
        groups: dict[tuple[str, str, int], list[CrossObservation]] = {}
        for row in self.rows:
            c = row.context
            groups.setdefault((c.method, c.attack, c.k), []).append(row)
        output = []
        for (condition, attack, k), rows in groups.items():
            first = [r.layers[0] for r in rows]
            latest = [r.layers[-1] for r in rows]
            latest_A = [r.latest_A for r in rows]
            qualities = [r.context.psnr for r in rows]
            output.append(CrossAggregate(
                condition, attack, k, len(rows), tuple(layer.method for layer in rows[0].layers),
                bootstrap_mean([s.bit_acc for s in first], self.seed),
                bootstrap_mean([s.score.raw_bit_acc for s in first], self.seed),
                wilson([s.score.verified for s in first]),
                wilson([s.score.native_id_recovery for s in first]),
                bootstrap_mean([s.bit_acc for s in latest], self.seed),
                bootstrap_mean([s.score.raw_bit_acc for s in latest], self.seed),
                wilson([s.score.verified for s in latest]),
                wilson([s.score.native_id_recovery for s in latest]),
                bootstrap_mean([s.bit_acc for s in latest_A], self.seed),
                bootstrap_mean([s.score.raw_bit_acc for s in latest_A], self.seed),
                wilson([s.score.verified for s in latest_A]),
                wilson([s.score.native_id_recovery for s in latest_A]),
                tuple(wilson([r.layers[i].score.verified for r in rows]) for i in range(k)),
                quality_mean(qualities, self.seed), sum(not isfinite(v) for v in qualities),
                sum(s.ecc_failed for s in first), sum(s.payload_raw_fallback for s in first),
                sum(s.ecc_failed for s in latest), sum(s.payload_raw_fallback for s in latest),
                sum(s.ecc_failed for s in latest_A), sum(s.payload_raw_fallback for s in latest_A),
            ))
        return sorted(output, key=lambda row: (row.condition, row.k))
