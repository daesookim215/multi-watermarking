"""Fixed 20-round rotation evaluation and ordered pair interference/control reads."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from fair_cross_records import CrossLayer, CrossObservation, CrossReference, score_cross
from fair_quality import image_psnr
from fair_repeat import RepeatMethod
from fair_repeat_records import RepeatContext
from fair_stats import RateCI, match_score, wilson
from five_records import MethodScore, summarize_layers
from images import load_image, to_array, to_image
from messages import payload


def cycle_schedule(methods: tuple[RepeatMethod, ...], rotation: int) -> tuple[RepeatMethod, ...]:
    return tuple(methods[(rotation + k) % 5] for k in range(20))


@dataclass(frozen=True, slots=True)
class FiveEvaluation:
    seed: int
    split: int
    methods: tuple[RepeatMethod, ...]

    def cycle(self, paths: list[Path]) -> list[CrossObservation]:
        rows = []
        started = perf_counter()
        for index, path in enumerate(paths):
            original = load_image(path)
            rotation = index % 5
            current = original.copy()
            refs: list[CrossReference] = []
            for k, method in enumerate(cycle_schedule(self.methods, rotation), start=1):
                reference = method.reference((self.seed, self.split + index), k)
                refs.append(CrossReference(method.name, reference))
                current = to_image(to_array(method.codec.embed(current, reference.payload, method.strength)))
                decoded = {m.name: m.codec.decode_raw(current.copy()) for m in self.methods}
                context = RepeatContext(self.split + index, path.name, f"rotation_{rotation}", "none", k,
                                        image_psnr(original, current), None)
                rows.append(score_cross(decoded, refs, context))
            self.progress(index, len(paths), started)
        return rows

    @staticmethod
    def progress(index: int, total: int, started: float) -> None:
        completed = index + 1
        elapsed = perf_counter() - started
        print(f"Processed {completed}/{total} evaluation images; elapsed={elapsed:.1f}s "
              f"remaining_estimate={elapsed / completed * (total - completed):.1f}s", flush=True)

    def pairs(self, paths: list[Path]) -> "PairReadings":
        pairs: dict[tuple[str, str], list[PairObservation]] = defaultdict(list)
        controls: dict[tuple[str, str], list[bool]] = defaultdict(list)
        started = perf_counter()
        for index, path in enumerate(paths):
            original = load_image(path)
            key = (self.seed, self.split + index)
            # Disjoint from cycle streams; references stay paired across all B
            # overwriters for the same A. Only five solo images live at once.
            refs = {m.name: CrossReference(m.name, m.reference(key, 100)) for m in self.methods}
            singles = {m.name: to_image(to_array(m.codec.embed(original.copy(), refs[m.name].reference.payload,
                                                             m.strength))) for m in self.methods}
            for detector in self.methods:
                null = payload(detector.codec.raw_length, (*key, detector.stream + 200))
                raw = detector.codec.decode_raw(original.copy())
                controls[(detector.name, "original")].append(match_score(raw.bits, null)[1] <= 1e-3)
            for a in self.methods:
                context = RepeatContext(key[1], path.name, "pair", "none", 1, 0.0, None)
                solo = score_cross({a.name: a.codec.decode_raw(singles[a.name].copy())},
                                   [refs[a.name]], context).layers[0]
                for b in self.methods:
                    if a.name == b.name:
                        continue
                    # Cross FPR tests independent uniform RAW words, including TM;
                    # do not use BCH-encoded known messages as null references.
                    null = payload(b.codec.raw_length, (*key, b.stream + 200))
                    raw = b.codec.decode_raw(singles[a.name].copy())
                    controls[(b.name, a.name)].append(match_score(raw.bits, null)[1] <= 1e-3)
                    marked = to_image(to_array(b.codec.embed(singles[a.name].copy(),
                                                            refs[b.name].reference.payload, b.strength)))
                    decoded = {m.name: m.codec.decode_raw(marked.copy()) for m in (a, b)}
                    layers = score_cross(decoded, [refs[a.name], refs[b.name]], context).layers
                    pairs[(a.name, b.name)].append(PairObservation(solo, layers[0], layers[1]))
            self.progress(index, len(paths), started)
        return PairReadings(dict(pairs), dict(controls))


@dataclass(frozen=True, slots=True)
class PairObservation:
    solo: CrossLayer
    after: CrossLayer
    overwriter: CrossLayer


@dataclass(frozen=True, slots=True)
class PairCell:
    first: str
    second: str
    n: int
    solo: MethodScore
    after: MethodScore
    overwriter: MethodScore
    erased: RateCI
    erased_given_solo_verified: RateCI | None


@dataclass(frozen=True, slots=True)
class FalsePositive:
    detector: str
    source: str
    verified: RateCI


@dataclass(frozen=True, slots=True)
class PairReadings:
    pairs: dict[tuple[str, str], list[PairObservation]]
    controls: dict[tuple[str, str], list[bool]]

    def aggregate_pairs(self, seed: int) -> tuple[PairCell, ...]:
        cells = []
        for (a, b), rows in sorted(self.pairs.items()):
            survived = [r for r in rows if r.solo.score.verified]
            cells.append(PairCell(a, b, len(rows),
                                  summarize_layers([r.solo for r in rows], seed),
                                  summarize_layers([r.after for r in rows], seed),
                                  summarize_layers([r.overwriter for r in rows], seed),
                                  wilson([r.solo.score.verified and not r.after.score.verified for r in rows]),
                                  wilson([not r.after.score.verified for r in survived]) if survived else None))
        return tuple(cells)

    def aggregate_controls(self) -> tuple[FalsePositive, ...]:
        return tuple(FalsePositive(d, s, wilson(flags)) for (d, s), flags in sorted(self.controls.items()))
