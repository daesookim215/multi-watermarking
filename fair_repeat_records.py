"""Image-level repeated-embedding observations and paired aggregate statistics."""

from dataclasses import dataclass
from math import isfinite

from fair_stats import MeanCI, RateCI, bootstrap_mean, match_score, wilson
from watermark_types import RawDecoded


@dataclass(frozen=True, slots=True)
class RepeatReference:
    payload: str
    raw: str


@dataclass(frozen=True, slots=True)
class LayerScore:
    layer: int
    raw_bit_acc: float
    pvalue: float
    verified: bool
    native_id_recovery: bool


@dataclass(frozen=True, slots=True)
class RepeatContext:
    image_index: int
    source_file: str
    method: str
    attack: str
    k: int
    psnr: float
    removal_psnr: float | None


@dataclass(frozen=True, slots=True)
class RepeatObservation:
    context: RepeatContext
    layers: tuple[LayerScore, ...]
    latest_bit_acc: float
    ecc_failed: bool
    payload_raw_fallback: bool


def score_repeat(decoded: RawDecoded, references: list[RepeatReference], context: RepeatContext) -> RepeatObservation:
    layers = []
    for i, reference in enumerate(references, start=1):
        accuracy, pvalue = match_score(decoded.bits, reference.raw)
        layers.append(LayerScore(i, accuracy, pvalue, pvalue <= 1e-3,
                                 decoded.native.bits == reference.payload))
    latest = references[-1].payload
    uses_ecc = len(latest) < len(decoded.bits)
    ecc_failed = uses_ecc and decoded.native.detected is not True
    fallback = uses_ecc and (ecc_failed or len(decoded.native.bits) != len(latest))
    # BCH_5's systematic data bits occupy positions 0..60 in the raw word.
    bits = decoded.bits[:len(latest)] if fallback else decoded.native.bits
    accuracy, _ = match_score(bits, latest)
    return RepeatObservation(context, tuple(layers), accuracy, ecc_failed, fallback)


@dataclass(frozen=True, slots=True)
class RepeatAggregate:
    method: str
    attack: str
    k: int
    n: int
    latest_verified: RateCI
    first_verified: RateCI
    any_prior_verified: RateCI | None
    all_verified: RateCI
    per_layer_verified: tuple[RateCI, ...]
    latest_native_id_recovery: RateCI
    first_native_id_recovery: RateCI
    latest_raw_bit_acc: MeanCI
    first_raw_bit_acc: MeanCI
    latest_bit_acc: MeanCI
    ecc_failure_n: int
    payload_raw_fallback_n: int
    mean_psnr_vs_original: MeanCI | None
    psnr_infinite_n: int
    mean_psnr_after_removal: MeanCI | None
    removal_psnr_infinite_n: int


def quality_mean(values: list[float], seed: int) -> MeanCI | None:
    # Do not silently exclude infinities or emit NaN into strict JSON.
    return bootstrap_mean(values, seed) if values and all(isfinite(v) for v in values) else None


class RepeatRecorder:
    """Accumulates one observation per image/method/attack/round, preserving pairing."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rows: list[RepeatObservation] = []
        self.controls: dict[tuple[str, str], list[bool]] = {}

    def aggregates(self) -> list[RepeatAggregate]:
        groups: dict[tuple[str, str, int], list[RepeatObservation]] = {}
        for row in self.rows:
            c = row.context
            groups.setdefault((c.method, c.attack, c.k), []).append(row)
        output = []
        for (method, attack, k), rows in groups.items():
            qualities = [r.context.psnr for r in rows]
            removed = [r.context.removal_psnr for r in rows if r.context.removal_psnr is not None]
            output.append(RepeatAggregate(
                method, attack, k, len(rows),
                wilson([r.layers[-1].verified for r in rows]),
                wilson([r.layers[0].verified for r in rows]),
                wilson([any(s.verified for s in r.layers[:-1]) for r in rows]) if k >= 2 else None,
                wilson([all(s.verified for s in r.layers) for r in rows]),
                tuple(wilson([r.layers[i].verified for r in rows]) for i in range(k)),
                wilson([r.layers[-1].native_id_recovery for r in rows]),
                wilson([r.layers[0].native_id_recovery for r in rows]),
                bootstrap_mean([r.layers[-1].raw_bit_acc for r in rows], self.seed),
                bootstrap_mean([r.layers[0].raw_bit_acc for r in rows], self.seed),
                bootstrap_mean([r.latest_bit_acc for r in rows], self.seed),
                sum(r.ecc_failed for r in rows), sum(r.payload_raw_fallback for r in rows),
                quality_mean(qualities, self.seed), sum(not isfinite(v) for v in qualities),
                quality_mean(removed, self.seed), sum(not isfinite(v) for v in removed),
            ))
        return sorted(output, key=lambda row: (row.method, row.attack, row.k))
