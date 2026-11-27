"""Known-message false-positive rate of each registered detector (E8).

For every detector D the test images are: the unmarked original, the original
marked by each other scheme alone, and the original marked by all other schemes
(in configured order). Each image is decoded once by D and scored against
`references` independent uniform raw words with the same binomial test the
policies use. Images are disjoint from calibration and policy images.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from fair_repeat import RepeatMethod
from fair_stats import match_score, wilson
from images import load_image, to_array, to_image
from messages import payload
from policy_eval import ALPHA, hop_process

STRICT_ALPHA = 1e-6
MARK_STREAM = 9100  # messages the other schemes embed (+ method index)
NULL_STREAM = 9500  # uniform references the detector is tested against (+ 100*detector + k)


@dataclass(frozen=True, slots=True)
class FprRecord:
    condition: str
    image: int
    detector: str
    source: str  # "unmarked" | "<scheme>" | "all_others"
    trials: int
    false_1e3: int
    false_1e6: int
    mean_match: float
    max_match: float


def sources(detector: str, methods: tuple[RepeatMethod, ...]) -> list[tuple[str, tuple[RepeatMethod, ...]]]:
    others = tuple(m for m in methods if m.name != detector)
    out: list[tuple[str, tuple[RepeatMethod, ...]]] = [("unmarked", ())]
    out += [(m.name, (m,)) for m in others]
    if len(others) > 1:
        out.append(("all_others", others))
    return out


def evaluate_fpr(paths: list[Path], first_index: int, seed: int, methods: tuple[RepeatMethod, ...],
                 conditions: tuple[str, ...], references: int, jpeg_quality: int, resize: float) -> list[FprRecord]:
    rows: list[FprRecord] = []
    for offset, path in enumerate(paths):
        index = first_index + offset
        original = load_image(path)
        marked: dict[tuple[str, ...], object] = {(): original}
        for d_index, detector in enumerate(methods):
            nulls = [payload(detector.codec.raw_length, (seed, index, NULL_STREAM + 100 * d_index + k))
                     for k in range(1, references + 1)]
            for source, embedders in sources(detector.name, methods):
                key = tuple(m.name for m in embedders)
                if key not in marked:
                    current = original.copy()
                    for m in embedders:
                        message = payload(m.codec.payload_length, (seed, index, MARK_STREAM + methods.index(m)))
                        current = to_image(to_array(m.codec.embed(current, message, m.strength)))
                    marked[key] = current
                for condition in conditions:
                    image = hop_process(marked[key].copy(), condition, jpeg_quality, resize)
                    bits = detector.codec.decode_raw(image).bits
                    scores = [match_score(bits, ref) for ref in nulls]
                    rows.append(FprRecord(condition, index, detector.name, source, references,
                                          sum(p <= ALPHA for _, p in scores),
                                          sum(p <= STRICT_ALPHA for _, p in scores),
                                          sum(a for a, _ in scores) / references, max(a for a, _ in scores)))
        if (offset + 1) % 50 == 0 or offset + 1 == len(paths):
            print(f"FPR processed {offset + 1}/{len(paths)} images", flush=True)
    return rows


def _cell(group: list[FprRecord]) -> dict[str, object]:
    def rate(attr: str) -> dict[str, object]:
        flags = [True] * sum(getattr(r, attr) for r in group)
        flags += [False] * (sum(r.trials for r in group) - len(flags))
        ci = wilson(flags)
        return {"rate": ci.rate, "ci95": list(ci.ci), "false": ci.successes, "n": ci.n}
    return {"images": len(group), "fpr_1e3": rate("false_1e3"), "fpr_1e6": rate("false_1e6"),
            "images_with_false_1e3": sum(r.false_1e3 > 0 for r in group),
            "mean_match": sum(r.mean_match for r in group) / len(group),
            "max_match": max(r.max_match for r in group)}


def aggregate_fpr(rows: list[FprRecord]) -> list[dict[str, object]]:
    cells: dict[tuple[str, str, str], list[FprRecord]] = defaultdict(list)
    for r in rows:
        cells[(r.condition, r.detector, r.source)].append(r)
        if r.source != "unmarked":
            cells[(r.condition, r.detector, "any_other")].append(r)
    return [{"condition": c, "detector": d, "source": s, **_cell(g)} for (c, d, s), g in sorted(cells.items())]


def write_fpr_outputs(output: Path, rows: list[FprRecord], table: list[dict[str, object]], meta: dict[str, object]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_image_fpr.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), allow_nan=False) + "\n")
    lines = ["# Known-message FPR (E8)", "",
             "| condition | detector | source | FPR p<=1e-3 | Wilson 95% | false / trials | images w/ false | FPR p<=1e-6 | mean match | max match |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in table:
        f, s = c["fpr_1e3"], c["fpr_1e6"]
        lines.append(f"| {c['condition']} | {c['detector']} | {c['source']} | {f['rate']:.5f} | "
                     f"[{f['ci95'][0]:.5f}, {f['ci95'][1]:.5f}] | {f['false']} / {f['n']} | "
                     f"{c['images_with_false_1e3']} / {c['images']} | {s['rate']:.6f} | {c['mean_match']:.3f} | {c['max_match']:.3f} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "results.json").write_text(json.dumps({**meta, "fpr": table}, indent=2, allow_nan=False), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("RESULT_JSON " + json.dumps([{k: c[k] for k in ("condition", "detector", "source", "fpr_1e3")} for c in table],
                                      separators=(",", ":")), flush=True)
