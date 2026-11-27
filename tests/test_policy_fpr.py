"""CPU witnesses for the E8 known-message FPR stage."""

import numpy as np
from PIL import Image

from policy_fpr import aggregate_fpr, evaluate_fpr, sources
from tests.test_policy import methods


def test_sources_cover_unmarked_each_other_and_all_others() -> None:
    ms = methods()[:3]
    names = [s for s, _ in sources("videoseal", ms)]
    assert names == ["unmarked", "trustmark", "hidden", "all_others"]


def test_uniform_references_give_no_false_positive_on_slot_codecs(tmp_path) -> None:
    rng = np.random.default_rng(0)
    paths = []
    for i in range(4):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(path)
        paths.append(path)
    ms = methods()[:3]
    rows = evaluate_fpr(paths, 182, 0, ms, ("clean", "platform"), 5, 85, 0.75)
    assert len(rows) == 4 * 3 * 4 * 2  # images x detectors x sources x conditions
    table = aggregate_fpr(rows)
    assert {c["source"] for c in table} == {"unmarked", "trustmark", "videoseal", "hidden", "all_others", "any_other"}
    assert all(c["fpr_1e6"]["false"] == 0 for c in table)
    assert all(0.2 < c["mean_match"] < 0.8 for c in table)
