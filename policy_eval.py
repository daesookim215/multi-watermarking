"""Multi-party embedding policies with C2PA-style manifest chains.

Each hop, one party receives the content (metadata already stripped), may detect
existing marks through the ID registry, writes a manifest and possibly embeds its
own watermark. Policies differ only in detection and in which method they embed.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from attacks import round_trip
from fair_quality import image_psnr
from fair_repeat import RepeatMethod
from fair_repeat_records import RepeatReference
from fair_stats import match_score
from images import load_image, to_array, to_image

ALPHA = 1e-3
POLICIES = ("same", "naive", "cyclic", "multiwm", "detect_chain")
DETECTING = ("multiwm", "detect_chain")
CONDITIONS = ("clean", "jpeg85")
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


def run_policy(policy: str, condition: str, original: Image.Image, image: int,
               methods: tuple[RepeatMethod, ...], prefs: list[int], seed_key: tuple[int, int],
               depth_cap: int, jpeg_quality: int) -> list[HopRecord]:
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
        if method is None:
            newest = max(detected, key=lambda mark: mark.event)
            newest.resolves_to = hop
            action = "record_only"
        else:
            reference = method.reference(seed_key, hop)
            current = to_image(to_array(method.codec.embed(current, reference.payload, method.strength)))
            marks.append(Mark(method.name, reference, hop, hop))
            action = "embed"
        if condition == "jpeg85":
            current = round_trip(current, "JPEG", jpeg_quality)
        bits = {name: by_name[name].codec.decode_raw(current.copy()).bits for name in {m.method for m in marks}}
        verified = [match_score(bits[mark.method], mark.reference.raw)[1] <= ALPHA for mark in marks]
        alive = [mark for mark, ok in zip(marks, verified, strict=True) if ok]
        recovered = frozenset().union(*(manifests[mark.resolves_to] for mark in alive)) if alive else frozenset()
        latest: dict[str, bool] = {}
        for mark, ok in zip(marks, verified, strict=True):
            latest[mark.method] = ok
        psnr = image_psnr(original, current)
        rows.append(HopRecord(policy, condition, image, hop, action, method.name if method else None,
                              len(marks), len(present), bool(inherited), len(recovered) / hop,
                              sum(verified) / len(marks), all(latest.values()),
                              psnr if isfinite(psnr) else None))
    return rows


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    seed: int
    split: int
    methods: tuple[RepeatMethod, ...]
    hops: int
    depth_cap: int
    jpeg_quality: int

    def run(self, paths: list[Path]) -> list[HopRecord]:
        rows: list[HopRecord] = []
        started = perf_counter()
        for index, path in enumerate(paths):
            original = load_image(path)
            key = (self.seed, self.split + index)
            prefs = preferences(self.seed, self.split + index, self.hops, len(self.methods))
            for condition in CONDITIONS:
                for policy in POLICIES:
                    rows.extend(run_policy(policy, condition, original, index, self.methods, prefs, key,
                                           self.depth_cap, self.jpeg_quality))
            done = index + 1
            elapsed = perf_counter() - started
            print(f"Processed {done}/{len(paths)} policy images; elapsed={elapsed:.1f}s "
                  f"remaining_estimate={elapsed / done * (len(paths) - done):.1f}s", flush=True)
        return rows
