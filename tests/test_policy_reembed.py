"""CPU witnesses for E9 (slot codecs from test_policy)."""

import numpy as np
from PIL import Image

from policy_reembed import aggregate_reembed, best_match, build_index, evaluate_cross, evaluate_lookup, evaluate_same
from tests.test_policy import methods


def _paths(tmp_path, n=3):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        p = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(p)
        out.append(p)
    return out


def test_best_match_finds_registered_row_among_distractors() -> None:
    rng = np.random.default_rng(1)
    reg = ["".join(map(str, rng.integers(0, 2, 100))) for _ in range(5)]
    index = build_index(reg, 5000, 100, 0, 0)
    assert index.shape == (5000, 13)
    assert best_match(reg[3], index, 100) == (3, 100)
    smaller = build_index(reg, 1000, 100, 0, 0)
    assert np.array_equal(smaller, index[:1000])  # nested distractors


def test_same_cross_lookup_on_slot_codecs(tmp_path) -> None:
    ms = methods()[:3]
    paths = _paths(tmp_path)
    same = evaluate_same(paths, 32, 0, ms, ("clean",), 4, (2, 4), 85, 0.75)
    assert len(same) == 3 * 3 * 2
    assert all(r.latest for r in same)
    cross = evaluate_cross(paths, 32, 0, ms, ("clean",), 85, 0.75)
    assert len(cross) == 3 * 6
    lookup = evaluate_lookup(paths, 32, 0, ms, ("clean",), (10, 100), 85, 0.75)
    assert len(lookup) == 3 * 2 * 3 * 3 * 3  # methods x sizes x queries x images x rules
    table = aggregate_reembed(same, cross, lookup)
    asset = [c for c in table["lookup"] if c["query"] == "asset" and c["rule"] == "bonferroni_1e-3"]
    assert all(c["correct"]["rate"] == 1.0 for c in asset)
    false = [c for c in table["lookup"] if c["query"] != "asset" and c["rule"] == "bonferroni_1e-3"]
    assert all(c["accepted"]["rate"] == 0.0 for c in false)
