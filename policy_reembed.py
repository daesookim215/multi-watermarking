"""E9: same-/cross-scheme re-embedding robustness and blind repository lookup.

Stage A (same scheme): each scheme embeds `rounds` fresh messages in sequence; after
rounds in `checkpoints` the first and the latest message are tested (known message,
binomial p<=1e-3 on raw bits). In `platform` the image is re-encoded after every
embedding, as in the policies.

Stage B (cross scheme): for every ordered pair (A, B) A embeds, then B embeds; both
messages are tested. `platform` re-encodes after each embedding.

Stage C (blind lookup): the detector does not know the candidate. Per image three
queries are formed: an *asset* carrying one mark of every scheme with IDs that are
registered, a *foreign* image carrying marks whose IDs are not registered, and the
*unmarked* original. Each scheme decodes each query once; the decoded raw word is
matched against an index holding the 150 registered asset IDs of that scheme plus
uniform random distractors up to the index size. The best-matching entry is accepted
if its binomial p-value passes the threshold rule. Outcomes per query: correct link,
wrong link (accepted, other entry), miss (asset not linked) or false link (foreign /
unmarked accepted).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path

import numpy as np

from fair_repeat import RepeatMethod
from fair_stats import binomial_tails, match_score, wilson
from images import load_image, to_array, to_image
from policy_eval import ALPHA, hop_process

SAME_SLOT = 300  # reference slots k for same-scheme rounds (k = SAME_SLOT + round)
CROSS_SLOT = 400  # k for the cross-scheme messages (one per scheme)
ASSET_SLOT = 500  # registered asset IDs
FOREIGN_SLOT = 600  # unregistered IDs carried by foreign images
DISTRACTOR_STREAM = 9900  # uniform raw distractors (+ scheme index)
QUERY_TYPES = ("asset", "foreign", "unmarked")


def _embed(image, method: RepeatMethod, message: str):
    return to_image(to_array(method.codec.embed(image, message, method.strength)))


def _ok(bits: str, raw: str) -> bool:
    return match_score(bits, raw)[1] <= ALPHA


@dataclass(frozen=True, slots=True)
class SameRecord:
    condition: str
    image: int
    method: str
    rounds: int
    first: bool
    latest: bool
    alive_fraction: float


@dataclass(frozen=True, slots=True)
class CrossRecord:
    condition: str
    image: int
    first: str  # A, embedded first
    second: str  # B
    first_alive: bool
    second_alive: bool


@dataclass(frozen=True, slots=True)
class LookupRecord:
    condition: str
    image: int
    method: str
    query: str  # asset | foreign | unmarked
    index_size: int
    rule: str
    best_is_own: bool  # rank-1 entry is the query's own registered ID (asset only)
    accepted: bool
    correct: bool  # accepted and own ID (asset)
    best_match: float


def evaluate_same(paths: list[Path], first_index: int, seed: int, methods: tuple[RepeatMethod, ...],
                  conditions: tuple[str, ...], rounds: int, checkpoints: tuple[int, ...],
                  jpeg_quality: int, resize: float) -> list[SameRecord]:
    rows: list[SameRecord] = []
    for offset, path in enumerate(paths):
        index = first_index + offset
        original = load_image(path)
        for method in methods:
            refs = [method.reference((seed, index), SAME_SLOT + r) for r in range(1, rounds + 1)]
            for condition in conditions:
                image = original.copy()
                for r in range(1, rounds + 1):
                    image = hop_process(_embed(image, method, refs[r - 1].payload), condition, jpeg_quality, resize)
                    if r in checkpoints:
                        bits = method.codec.decode_raw(image).bits
                        alive = [_ok(bits, ref.raw) for ref in refs[:r]]
                        rows.append(SameRecord(condition, index, method.name, r, alive[0], alive[-1],
                                               sum(alive) / r))
        if (offset + 1) % 25 == 0 or offset + 1 == len(paths):
            print(f"E9 same processed {offset + 1}/{len(paths)} images", flush=True)
    return rows


def evaluate_cross(paths: list[Path], first_index: int, seed: int, methods: tuple[RepeatMethod, ...],
                   conditions: tuple[str, ...], jpeg_quality: int, resize: float) -> list[CrossRecord]:
    rows: list[CrossRecord] = []
    for offset, path in enumerate(paths):
        index = first_index + offset
        original = load_image(path)
        refs = {m.name: m.reference((seed, index), CROSS_SLOT) for m in methods}
        for a, b in permutations(methods, 2):
            for condition in conditions:
                image = hop_process(_embed(original.copy(), a, refs[a.name].payload), condition, jpeg_quality, resize)
                image = hop_process(_embed(image, b, refs[b.name].payload), condition, jpeg_quality, resize)
                rows.append(CrossRecord(condition, index, a.name, b.name,
                                        _ok(a.codec.decode_raw(image).bits, refs[a.name].raw),
                                        _ok(b.codec.decode_raw(image).bits, refs[b.name].raw)))
        if (offset + 1) % 25 == 0 or offset + 1 == len(paths):
            print(f"E9 cross processed {offset + 1}/{len(paths)} images", flush=True)
    return rows


def _pack(word: str) -> np.ndarray:
    return np.packbits(np.frombuffer(word.encode(), dtype=np.uint8) - 48)


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def build_index(registered: list[str], size: int, length: int, seed: int, scheme_index: int) -> np.ndarray:
    """Registered IDs first (row i = asset i), then uniform distractors (same seed for every size: nested)."""
    if size < len(registered):
        raise ValueError("index smaller than the registered set")
    rng = np.random.default_rng(np.random.SeedSequence([seed, DISTRACTOR_STREAM + scheme_index]))
    distract = rng.integers(0, 2, size=(size - len(registered), length), dtype=np.uint8)
    head = np.stack([_pack(w) for w in registered]) if registered else np.zeros((0, (length + 7) // 8), np.uint8)
    return np.concatenate([head, np.packbits(distract, axis=1)], axis=0)


def best_match(bits: str, index: np.ndarray, length: int) -> tuple[int, int]:
    """Row of the entry with the most matching bits and that number of matches."""
    diff = _POPCOUNT[np.bitwise_xor(index, _pack(bits)[None, :])].sum(axis=1)  # zero padding never differs
    row = int(np.argmin(diff))
    return row, length - int(diff[row])


def rules(size: int) -> dict[str, float]:
    return {"alpha_1e-3": ALPHA, "alpha_1e-6": 1e-6, "bonferroni_1e-3": ALPHA / size}


def evaluate_lookup(paths: list[Path], first_index: int, seed: int, methods: tuple[RepeatMethod, ...],
                    conditions: tuple[str, ...], index_sizes: tuple[int, ...],
                    jpeg_quality: int, resize: float) -> list[LookupRecord]:
    indices = [first_index + o for o in range(len(paths))]
    asset_refs = {m.name: [m.reference((seed, i), ASSET_SLOT) for i in indices] for m in methods}
    foreign_refs = {m.name: [m.reference((seed, i), FOREIGN_SLOT) for i in indices] for m in methods}
    decoded: dict[tuple[str, str, str, int], str] = {}
    for offset, path in enumerate(paths):
        original = load_image(path)
        order = np.random.default_rng(np.random.SeedSequence([seed, indices[offset], DISTRACTOR_STREAM])).permutation(len(methods))
        queries = {"unmarked": original}
        for name, refs in (("asset", asset_refs), ("foreign", foreign_refs)):
            image = original.copy()
            for j in order:
                m = methods[int(j)]
                image = _embed(image, m, refs[m.name][offset].payload)
            queries[name] = image
        for condition in conditions:
            for q, image in queries.items():
                processed = hop_process(image.copy(), condition, jpeg_quality, resize)
                for m in methods:
                    decoded[(condition, m.name, q, offset)] = m.codec.decode_raw(processed).bits
        if (offset + 1) % 25 == 0 or offset + 1 == len(paths):
            print(f"E9 lookup decoded {offset + 1}/{len(paths)} images", flush=True)
    rows: list[LookupRecord] = []
    for s_index, m in enumerate(methods):
        length = m.codec.raw_length
        registered = [r.raw for r in asset_refs[m.name]]
        tails = binomial_tails(length)
        for size in index_sizes:
            index = build_index(registered, size, length, seed, s_index)
            for condition in conditions:
                for q in QUERY_TYPES:
                    for offset in range(len(paths)):
                        row, k = best_match(decoded[(condition, m.name, q, offset)], index, length)
                        p = tails[k]
                        own = q == "asset" and row == offset
                        for rule, alpha in rules(size).items():
                            accepted = p <= alpha
                            rows.append(LookupRecord(condition, indices[offset], m.name, q, size, rule, own,
                                                     accepted, accepted and own, k / length))
            print(f"E9 lookup {m.name} index={size} done", flush=True)
    return rows


def _rate(flags: list[bool]) -> dict[str, object]:
    ci = wilson(flags)
    return {"rate": ci.rate, "ci95": list(ci.ci), "n": ci.n}


def aggregate_reembed(same: list[SameRecord], cross: list[CrossRecord], lookup: list[LookupRecord]) -> dict[str, object]:
    out: dict[str, list] = {"same": [], "cross": [], "lookup": []}
    g: dict[tuple, list] = defaultdict(list)
    for r in same:
        g[(r.condition, r.method, r.rounds)].append(r)
    for (c, m, n), rs in sorted(g.items()):
        out["same"].append({"condition": c, "method": m, "rounds": n, "first": _rate([r.first for r in rs]),
                            "latest": _rate([r.latest for r in rs]),
                            "alive_fraction": sum(r.alive_fraction for r in rs) / len(rs)})
    g = defaultdict(list)
    for r in cross:
        g[(r.condition, r.first, r.second)].append(r)
    for (c, a, b), rs in sorted(g.items()):
        out["cross"].append({"condition": c, "first": a, "second": b, "first_alive": _rate([r.first_alive for r in rs]),
                             "second_alive": _rate([r.second_alive for r in rs]),
                             "both": _rate([r.first_alive and r.second_alive for r in rs])})
    g = defaultdict(list)
    for r in lookup:
        g[(r.condition, r.method, r.query, r.index_size, r.rule)].append(r)
    for (c, m, q, n, rule), rs in sorted(g.items()):
        cell = {"condition": c, "method": m, "query": q, "index_size": n, "rule": rule,
                "accepted": _rate([r.accepted for r in rs])}
        if q == "asset":
            cell["correct"] = _rate([r.correct for r in rs])
            cell["wrong"] = _rate([r.accepted and not r.correct for r in rs])
            cell["miss"] = _rate([not r.accepted for r in rs])
            cell["rank1_own"] = _rate([r.best_is_own for r in rs])
        out["lookup"].append(cell)
    return out


def write_reembed_outputs(output: Path, same, cross, lookup, table: dict[str, object], meta: dict[str, object]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("per_image_same.jsonl", same), ("per_image_cross.jsonl", cross), ("per_query_lookup.jsonl", lookup)):
        with (output / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(asdict(row), allow_nan=False) + "\n")
    lines = ["# E9 re-embedding robustness and blind lookup", "", "## Same scheme", "",
             "| condition | method | n | first | latest | alive fraction |", "|---|---|---|---|---|---|"]
    lines += [f"| {c['condition']} | {c['method']} | {c['rounds']} | {c['first']['rate']:.3f} | "
              f"{c['latest']['rate']:.3f} | {c['alive_fraction']:.3f} |" for c in table["same"]]
    lines += ["", "## Cross scheme (A then B)", "", "| condition | A | B | A alive | B alive | both |", "|---|---|---|---|---|---|"]
    lines += [f"| {c['condition']} | {c['first']} | {c['second']} | {c['first_alive']['rate']:.3f} | "
              f"{c['second_alive']['rate']:.3f} | {c['both']['rate']:.3f} |" for c in table["cross"]]
    lines += ["", "## Blind lookup", "",
              "| condition | method | query | index | rule | accepted | correct | wrong | miss | rank-1 own |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in table["lookup"]:
        extra = (f"{c['correct']['rate']:.3f} | {c['wrong']['rate']:.3f} | {c['miss']['rate']:.3f} | {c['rank1_own']['rate']:.3f}"
                 if c["query"] == "asset" else "- | - | - | -")
        lines.append(f"| {c['condition']} | {c['method']} | {c['query']} | {c['index_size']} | {c['rule']} | "
                     f"{c['accepted']['rate']:.4f} | {extra} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "results.json").write_text(json.dumps({**meta, **table}, indent=2, allow_nan=False), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("RESULT_JSON " + json.dumps({"same": table["same"], "cross": table["cross"]}, separators=(",", ":")), flush=True)
