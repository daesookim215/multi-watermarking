"""Multi-party embedding policies with C2PA-style manifest chains.

Each hop, one party receives the content (metadata already stripped), may detect
existing marks through the ID registry, writes a manifest and possibly embeds its
own watermark. Policies differ only in detection and in which method they embed.
Optionally the final image of each policy is put through a set of ordinary edits
(California B&P 22757.1 "minor modifications") and verified again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from attacks import round_trip
from c2pa_ledger import C2paContext, C2paLedger, C2paRecord, binding_alg, binding_value
from distortions import DISTORTIONS, apply_distortion
from fair_quality import image_psnr
from fair_repeat import RepeatMethod
from fair_repeat_records import RepeatReference
from fair_stats import match_score
from images import SIZE, load_image, to_array, to_image

ALPHA = 1e-3
POLICIES = ("same", "naive", "cyclic", "multiwm", "detect_chain")
DETECTING = ("multiwm", "detect_chain")
CONDITIONS = ("clean", "jpeg85", "platform")
PREFERENCE_STREAM = 7000


@dataclass(slots=True)
class Mark:
    method: str
    reference: RepeatReference
    event: int
    resolves_to: int  # hop whose manifest this mark's ID currently resolves to


@dataclass(frozen=True, slots=True)
class HopRecord:
    policy: str
    condition: str
    image: int
    hop: int
    action: str  # "embed" | "record_only"
    method: str | None
    marks: int  # watermarks embedded so far
    present: int  # distinct methods detected by the party before acting
    chain_inherited: bool
    h_chain: float
    h_wm: float
    latest_all: bool
    psnr: float | None


@dataclass(frozen=True, slots=True)
class FinalRecord:
    """Verification of a policy's final image after one ordinary edit."""
    policy: str
    condition: str
    image: int
    distortion: str
    marks: int
    h_chain: float
    h_wm: float
    latest_all: bool
    any_alive: bool
    latest_by_method: dict[str, bool]  # latest mark of each embedded method verified


@dataclass(frozen=True, slots=True)
class Reading:
    verified: list[bool]
    h_chain: float
    h_wm: float
    latest: dict[str, bool]


def preferences(seed: int, image: int, hops: int, n_methods: int) -> list[int]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, image, PREFERENCE_STREAM]))
    return [int(v) for v in rng.integers(0, n_methods, size=hops)]


def choose(policy: str, hop: int, rotation: int, preferred: int, present: set[str],
           methods: tuple[RepeatMethod, ...], depth_cap: int) -> RepeatMethod | None:
    n = len(methods)
    match policy:
        case "same":
            return methods[rotation % n]
        case "cyclic":
            return methods[(rotation + hop - 1) % n]
        case "naive" | "detect_chain":
            return methods[preferred]
        case "multiwm":
            method = methods[preferred]
            if method.name in present or len(present) >= depth_cap:
                return None  # layer, do not overwrite: record in the manifest only
            return method
    raise ValueError(f"unknown policy {policy}")


def hop_process(image: Image.Image, condition: str, jpeg_quality: int, resize: float) -> Image.Image:
    match condition:
        case "clean":
            return image
        case "jpeg85":
            return round_trip(image, "JPEG", jpeg_quality)
        case "platform":
            side = round(SIZE * resize)
            small = image.resize((side, side), Image.Resampling.LANCZOS)
            return round_trip(small.resize((SIZE, SIZE), Image.Resampling.LANCZOS), "JPEG", jpeg_quality)
    raise ValueError(f"unknown condition {condition}")


def read(image: Image.Image, marks: list[Mark], manifests: dict[int, frozenset[int]],
         by_name: dict[str, RepeatMethod], hop: int) -> Reading:
    bits = {name: by_name[name].codec.decode_raw(image.copy()).bits for name in {m.method for m in marks}}
    verified = [match_score(bits[mark.method], mark.reference.raw)[1] <= ALPHA for mark in marks]
    alive = [mark for mark, ok in zip(marks, verified, strict=True) if ok]
    recovered = frozenset().union(*(manifests[mark.resolves_to] for mark in alive)) if alive else frozenset()
    latest: dict[str, bool] = {}
    for mark, ok in zip(marks, verified, strict=True):
        latest[mark.method] = ok
    h_wm = sum(verified) / len(marks) if marks else 0.0
    return Reading(verified, len(recovered) / hop, h_wm, latest)


def run_policy(policy: str, condition: str, original: Image.Image, image: int,
               methods: tuple[RepeatMethod, ...], prefs: list[int], seed_key: tuple[int, int],
               depth_cap: int, jpeg_quality: int, resize: float = 0.75,
               distortions: tuple[str, ...] = (),
               ledger: C2paLedger | None = None) -> tuple[list[HopRecord], list[FinalRecord]]:
    by_name = {m.name: m for m in methods}
    current = original.copy()
    marks: list[Mark] = []
    verified: list[bool] = []
    manifests: dict[int, frozenset[int]] = {}
    rows = []
    for hop, preferred in enumerate(prefs, start=1):
        # The party sees the distributed content: detection equals the previous hop's reading.
        detected = [mark for mark, ok in zip(marks, verified, strict=True) if ok]
        present = {mark.method for mark in detected} if policy in DETECTING else set()
        inherited: frozenset[int] = frozenset()
        if policy in DETECTING and detected:
            inherited = frozenset().union(*(manifests[mark.resolves_to] for mark in detected))
        manifests[hop] = inherited | {hop}
        method = choose(policy, hop, image, preferred, present, methods, depth_cap)
        parent_hops = sorted({m.resolves_to for m in detected}, reverse=True) if policy in DETECTING else []
        if method is None:
            action = "record_only"
        else:
            reference = method.reference(seed_key, hop)
            current = to_image(to_array(method.codec.embed(current, reference.payload, method.strength)))
            marks.append(Mark(method.name, reference, hop, hop))
            action = "embed"
        # The manifest is bound to every mark the party knows is in the published pixels: each
        # detected mark plus the one it embeds. Any single surviving mark then reaches this hop.
        bound = (list(detected) if policy in DETECTING else []) + ([marks[-1]] if method is not None else [])
        for mark in bound:
            mark.resolves_to = hop
        if ledger is not None:
            # The party publishes (pixels, sidecar manifest); distribution then strips the manifest.
            ledger.sign(hop, current, [(binding_alg(m.method), binding_value(m.reference.payload)) for m in bound],
                        method is not None, parent_hops)
        current = hop_process(current, condition, jpeg_quality, resize)
        reading = read(current, marks, manifests, by_name, hop)
        verified = reading.verified
        psnr = image_psnr(original, current)
        rows.append(HopRecord(policy, condition, image, hop, action, method.name if method else None,
                              len(marks), len(present), bool(inherited), reading.h_chain, reading.h_wm,
                              all(reading.latest.values()), psnr if isfinite(psnr) else None))
    finals = []
    hops = len(prefs)
    if ledger is not None:
        alive = [m for m, ok in zip(marks, verified, strict=True) if ok]
        ledger.recover(current, [(binding_alg(m.method), binding_value(m.reference.payload)) for m in alive],
                       hops, rows[-1].h_chain)
    for name in distortions:
        edited = apply_distortion(current, name)
        reading = read(edited, marks, manifests, by_name, hops)
        finals.append(FinalRecord(policy, condition, image, name, len(marks), reading.h_chain, reading.h_wm,
                                  all(reading.latest.values()), any(reading.verified), reading.latest))
    return rows, finals


@dataclass(slots=True)
class PolicyEvaluation:
    seed: int
    split: int
    methods: tuple[RepeatMethod, ...]
    hops: int
    depth_cap: int
    jpeg_quality: int
    conditions: tuple[str, ...] = ("clean", "jpeg85")
    resize: float = 0.75
    distortion_conditions: tuple[str, ...] = ()
    distortions: tuple[str, ...] = DISTORTIONS
    c2pa: C2paContext | None = None
    c2pa_records: list[C2paRecord] = field(default_factory=list)
    c2pa_examples: list[dict] = field(default_factory=list)

    def run(self, paths: list[Path]) -> tuple[list[HopRecord], list[FinalRecord]]:
        rows: list[HopRecord] = []
        finals: list[FinalRecord] = []
        self.c2pa_records.clear()
        self.c2pa_examples.clear()
        started = perf_counter()
        for index, path in enumerate(paths):
            original = load_image(path)
            key = (self.seed, self.split + index)
            prefs = preferences(self.seed, self.split + index, self.hops, len(self.methods))
            for condition in self.conditions:
                edits = self.distortions if condition in self.distortion_conditions else ()
                for policy in POLICIES:
                    ledger = C2paLedger(self.c2pa, policy, condition, index) if self.c2pa is not None else None
                    hop_rows, final_rows = run_policy(policy, condition, original, index, self.methods, prefs,
                                                      key, self.depth_cap, self.jpeg_quality, self.resize, edits,
                                                      ledger)
                    rows.extend(hop_rows)
                    finals.extend(final_rows)
                    if ledger is not None:
                        self.c2pa_records.append(ledger.record)
                        if ledger.example is not None and len(self.c2pa_examples) < 1:
                            self.c2pa_examples.append(ledger.example)
            done = index + 1
            elapsed = perf_counter() - started
            print(f"Processed {done}/{len(paths)} policy images; elapsed={elapsed:.1f}s "
                  f"remaining_estimate={elapsed / done * (len(paths) - done):.1f}s", flush=True)
        return rows, finals
