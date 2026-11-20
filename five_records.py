"""Image-level cycle statistics, retaining method, insertion, and overwrite age."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Final

from fair_cross_records import CrossLayer, CrossObservation
from fair_repeat_records import quality_mean
from fair_stats import MeanCI, RateCI, bootstrap_mean, wilson

METHOD_NAMES: Final = ("trustmark", "videoseal", "hidden", "mbrs", "dwt_dct_svd")


@dataclass(frozen=True, slots=True)
class MethodScore:
    verified: RateCI
    bit_acc: MeanCI
    raw_bit_acc: MeanCI
    native_id_recovery: RateCI
    ecc_failure_n: int
    payload_raw_fallback_n: int


@lru_cache(maxsize=4096)
def _mean(values: tuple[float, ...], seed: int) -> MeanCI:
    return bootstrap_mean(list(values), seed)


def summarize_layers(layers: list[CrossLayer], seed: int) -> MethodScore:
    return MethodScore(
        wilson([r.score.verified for r in layers]),
        _mean(tuple(r.bit_acc for r in layers), seed),
        _mean(tuple(r.score.raw_bit_acc for r in layers), seed),
        wilson([r.score.native_id_recovery for r in layers]),
        sum(r.ecc_failed for r in layers), sum(r.payload_raw_fallback for r in layers))


@dataclass(frozen=True, slots=True)
class CycleRound:
    rotation: str
    k: int
    n: int
    latest: dict[str, MethodScore]
    first_cycle: dict[str, MethodScore]
    all5_latest_verified: RateCI | None
    psnr: MeanCI | None
    psnr_infinite_n: int


@dataclass(frozen=True, slots=True)
class Survival:
    rotation: str
    insertion: int
    k: int
    method: str
    other_overwrites: int
    same_overwrites: int
    score: MethodScore


@dataclass(frozen=True, slots=True)
class AgeSurvival:
    method: str
    other_overwrites: int
    same_overwrites: int
    observations: int
    images: int
    verified: MeanCI


@dataclass(frozen=True, slots=True)
class CycleResults:
    rounds: tuple[CycleRound, ...]
    message_survival: tuple[Survival, ...]
    age_survival: tuple[AgeSurvival, ...]


def aggregate_cycle(rows: list[CrossObservation], seed: int) -> CycleResults:
    groups: dict[tuple[str, int], list[CrossObservation]] = defaultdict(list)
    for row in rows:
        groups[(row.context.method, row.context.k)].append(row)
        groups[("all", row.context.k)].append(row)
    rounds = []
    survival = []
    ages: dict[tuple[str, int, int], dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for (rotation, k), group in sorted(groups.items()):
        latest: dict[str, list[CrossLayer]] = defaultdict(list)
        first: dict[str, list[CrossLayer]] = defaultdict(list)
        all5 = []
        for row in group:
            seen: dict[str, CrossLayer] = {}
            for layer in row.layers:
                seen.setdefault(layer.method, layer)
            for name, layer in seen.items():
                first[name].append(layer)
            seen.update((layer.method, layer) for layer in row.layers)
            for name, layer in seen.items():
                latest[name].append(layer)
            if k >= 5:
                all5.append(all(seen[name].score.verified for name in METHOD_NAMES))
        qualities = [r.context.psnr for r in group]
        rounds.append(CycleRound(rotation, k, len(group),
                                 {m: summarize_layers(v, seed) for m, v in latest.items()},
                                 {m: summarize_layers(v, seed) for m, v in first.items()},
                                 wilson(all5) if all5 else None, quality_mean(qualities, seed),
                                 sum(not isfinite(v) for v in qualities)))
        if rotation == "all":
            continue
        for insertion in range(1, k + 1):
            layers = [r.layers[insertion - 1] for r in group]
            name = layers[0].method
            later = group[0].layers[insertion:]
            other = sum(layer.method != name for layer in later)
            same = len(later) - other
            survival.append(Survival(rotation, insertion, k, name, other, same,
                                     summarize_layers(layers, seed)))
            for row, layer in zip(group, layers, strict=True):
                ages[(name, other, same)][row.context.image_index].append(layer.score.verified)
    pooled = []
    for (name, other, same), images in sorted(ages.items()):
        # Each image contributes one mean, even when several historical IDs share
        # this age. Bootstrap images, never treat those correlated IDs as trials.
        values = [sum(flags) / len(flags) for flags in images.values()]
        pooled.append(AgeSurvival(name, other, same, sum(map(len, images.values())),
                                  len(images), bootstrap_mean(values, seed)))
    return CycleResults(tuple(rounds), tuple(survival), tuple(pooled))
