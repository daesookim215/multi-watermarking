import numpy as np


def payload(length: int, seed_key: tuple[int, int, int]) -> str:
    rng = np.random.default_rng(np.random.SeedSequence(seed_key))
    return "".join(str(bit) for bit in rng.integers(0, 2, size=length))
