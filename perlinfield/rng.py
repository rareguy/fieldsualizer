"""Seeded random helpers mirroring the rd/rdint/rdnormal/random helpers of the C++ code."""
from __future__ import annotations

import time

import numpy as np

SEED_LIMIT = 2**32


def random_seed() -> int:
    """Time based seed, like the original (which seeded from the clock)."""
    return int(time.time_ns() % SEED_LIMIT)


class Rng:
    """Thin wrapper around numpy's Generator.

    ``randint`` is inclusive on both ends, like ``std::uniform_int_distribution``.
    ``g`` exposes the raw generator for vectorised draws.
    """

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.g = np.random.default_rng(self.seed)

    def uniform(self, a: float = 0.0, b: float = 1.0) -> float:
        # the C++ code sometimes passes (high, low); std::uniform_real_distribution tolerates it
        return float(self.g.uniform(min(a, b), max(a, b)))

    def randint(self, a: int, b: int) -> int:
        return int(self.g.integers(int(a), int(b) + 1))

    def normal(self, mean: float = 0.0, std: float = 1.0) -> float:
        return float(self.g.normal(mean, abs(std)))

    def chance(self, percent: float) -> bool:
        """Equivalent of ``random(0, 100) < percent`` with integer arguments."""
        return self.randint(0, 100) < percent

    def sign(self) -> int:
        return -1 if self.randint(0, 100) > 50 else 1

    def choice(self, seq):
        return seq[self.randint(0, len(seq) - 1)]

    def child(self, salt: int) -> "Rng":
        """Independent stream derived from this seed and ``salt``."""
        return Rng((self.seed * 1000003 + int(salt) * 7919 + 12345) % SEED_LIMIT)
