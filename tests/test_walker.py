import numpy as np
import pytest

import perlinfield
from perlinfield.kernels import alloc_id
from perlinfield.sketches import walker as walker_module

NEVER = -(2 ** 30)


def _tables(size):
    return (np.array([1], dtype=np.int64), np.zeros(size, dtype=np.uint8),
            np.full(size, NEVER, dtype=np.int32))


def test_still_ids_count_up_and_are_never_reused():
    state, in_use, death_t = _tables(10)
    ids = [alloc_id(state, in_use, death_t, 0, 0, 9) for _ in range(8)]
    assert ids == [2, 3, 4, 5, 6, 7, 8, 9]
    in_use[3], death_t[3] = 0, 0                          # a dead walker
    assert alloc_id(state, in_use, death_t, 10_000, 0, 9) == 0      # table spent: no wrap in a still


def test_video_ids_wrap_but_only_reuse_ids_that_have_faded():
    state, in_use, death_t = _tables(10)
    ids = [alloc_id(state, in_use, death_t, 0, 100, 9) for _ in range(8)]       # ids 2..9, all live
    assert alloc_id(state, in_use, death_t, 0, 100, 9) == 1                     # wraps to the never-used id 1
    assert alloc_id(state, in_use, death_t, 0, 100, 9) == 0                     # now none is free
    in_use[5], death_t[5] = 0, 1000                                             # id 5 dies at t=1000
    assert alloc_id(state, in_use, death_t, 1050, 100, 9) == 0                  # its line is still visible
    assert alloc_id(state, in_use, death_t, 1102, 100, 9) == 5                  # faded: safe to reuse
    assert in_use[5] == 1
    assert alloc_id(state, in_use, death_t, 1103, 100, 9) == 0                  # and it is taken again


def test_a_live_walkers_id_is_never_handed_out_twice():
    state, in_use, death_t = _tables(50)
    seen = set()
    for t in range(2000):
        nid = alloc_id(state, in_use, death_t, t, 5, 49)
        if nid:
            assert nid not in seen or in_use[nid] == 1
            seen.add(nid)
        if t % 3 == 0:                                     # something dies every few steps
            live = np.nonzero(in_use)[0]
            if live.size:
                v = live[0]
                in_use[v], death_t[v] = 0, t
    assert state[0] >= 1


def test_video_survives_running_out_of_ids(monkeypatch):
    """With a tiny id table the old code stopped spawning after a few frames and the picture
    emptied out. Recycling keeps it alive for as long as you like."""
    monkeypatch.setattr(walker_module, "MAX_IDS", 20_000)
    sk = perlinfield.create("walker", seed=4, size=120, trail=100, steps_per_frame=40,
                            warmup=400, min_walkers=0)
    wraps, last, counts = 0, 0, []
    for _ in sk.animate(60):
        cur = int(sk.id_state[0])
        wraps += cur < last
        last = cur
        counts.append(sk.n)
    assert wraps >= 3                                      # the id pointer went round the table repeatedly
    assert min(counts[20:]) > 100                          # and lines kept being born the whole time


def test_minimum_population_keeps_a_sparse_seed_busy():
    sparse = perlinfield.create("walker", seed=7, size=120, warmup=2000, steps_per_frame=60,
                                min_walkers=100)
    assert sparse.count0 == 3                              # this seed starts with just 3 lines
    counts = []
    for _ in sparse.animate(40):
        counts.append(sparse.n)
    assert min(counts) >= 100
