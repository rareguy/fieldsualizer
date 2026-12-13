"""Random function trees (``createFieldTree2`` / ``resolveFieldTree2`` in variations.h).

Node types: 0 truncation (vec -> scalar), 1 variation (vec -> vec),
2 extrapolation (scalar -> vec), 3 transformation (scalar -> scalar),
4 binary operation on two vec children.
"""
from __future__ import annotations

import numpy as np

from .library import FlameContext

TRUNC, VARIATION, EXTRAP, TRANSFORM, OPERATION = range(5)


class Node:
    __slots__ = ("type", "op", "var")

    def __init__(self, type_: int, op: str, var: str):
        self.type, self.op, self.var = type_, op, var


class FieldTree:
    def __init__(self, ctx: FlameContext):
        self.ctx = ctx
        self.nodes = {}
        self.children = {}
        self.count = 1
        self.max_count = 4
        self.max_depth = 3
        self.var_chance = 2

    def create(self, max_count: int, max_depth: int, var_chance: int):
        ctx, rng = self.ctx, self.ctx.rng
        self.var_chance, self.max_count, self.max_depth = var_chance, max_count, max_depth
        self.count = 1
        self.nodes, self.children = {}, {}
        t = VARIATION if max_depth == -1 else rng.choice([VARIATION, OPERATION])
        self.nodes[1] = Node(t, ctx.rand_operation(),
                             ctx.rand_variation() if t == VARIATION else ctx.rand_extrapolation())
        self.children[1] = []
        self._add(1, 0)
        return self

    def _add(self, u: int, depth: int):
        ctx, rng = self.ctx, self.ctx.rng
        parent = self.nodes[u]
        if depth > self.max_depth:
            return
        if parent.type <= VARIATION and rng.uniform(0, 100) < _map(depth, 0, self.max_depth, 0, 100):
            return
        for _ in range(2 if parent.type == OPERATION else 1):
            self.count += 1
            idx = self.count
            self.children[u].append(idx)
            at_limit = depth >= self.max_depth or self.count >= self.max_count
            consumes_vec = parent.type <= VARIATION or parent.type == OPERATION
            if at_limit:
                if consumes_vec:
                    is_var = rng.uniform(0, 100) < self.var_chance or parent.type == OPERATION
                    ntype = VARIATION if is_var else EXTRAP
                else:
                    ntype = TRUNC
            else:
                if consumes_vec:
                    if rng.uniform(0, 100) < 20:
                        is_var = rng.uniform(0, 100) < self.var_chance or parent.type == OPERATION
                        ntype = VARIATION if is_var else EXTRAP
                    else:
                        ntype = OPERATION
                else:
                    ntype = rng.choice([TRUNC, TRANSFORM])
            op = ctx.rand_operation()
            if ntype == TRUNC:
                var = "perlin" if (depth == self.max_depth or self.count >= self.max_count) \
                    else ctx.rand_truncation()
            elif ntype == VARIATION:
                var = ctx.rand_variation()
            elif ntype == EXTRAP:
                var = ctx.rand_extrapolation()
            else:
                var = ctx.rand_transformation()
            self.nodes[idx] = Node(ntype, op, var)
            self.children[idx] = []
            self._add(idx, depth + 1)

    # -- evaluation -----------------------------------------------------
    def resolve(self, x, y, amount: float = 1.0):
        """Evaluate the tree on arrays of points. Returns (x, y) arrays."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        with np.errstate(all="ignore"):
            return self._resolve(1, x, y, amount)

    def _resolve(self, u, x, y, w):
        ctx = self.ctx
        node, kids = self.nodes[u], self.children[u]
        if not kids:
            if node.type == TRUNC:
                return ctx.truncations[node.var](ctx, x, y), np.zeros_like(x)
            if node.type == EXTRAP:                       # cannot happen by construction
                return ctx.extrapolations[node.var](ctx, x, w)
            return ctx.variations[node.var](ctx, x, y, w)
        if node.type == TRUNC:
            cx, cy = self._resolve(kids[0], x, y, w)
            return ctx.truncations[node.var](ctx, cx, cy), np.zeros_like(x)
        if node.type == VARIATION:
            cx, cy = self._resolve(kids[0], x, y, w)
            return ctx.variations[node.var](ctx, cx, cy, w)
        if node.type == EXTRAP:
            cx, _ = self._resolve(kids[0], x, y, w)
            return ctx.extrapolations[node.var](ctx, cx, w)
        if node.type == TRANSFORM:
            cx, _ = self._resolve(kids[0], x, y, w)
            return ctx.transformations[node.var](ctx, cx), np.zeros_like(x)
        ax, ay = self._resolve(kids[0], x, y, w)
        bx, by = self._resolve(kids[1], x, y, w)
        if node.op == "+":
            return ax + bx, ay + by
        if node.op == "-":
            return ax - bx, ay - by
        if node.op == "*":
            return ax * bx, ay * by
        return (np.where(bx == 0, 0.0, ax / np.where(bx == 0, 1.0, bx)),
                np.where(by == 0, 0.0, ay / np.where(by == 0, 1.0, by)))

    def describe(self, u: int = 1) -> str:
        node, kids = self.nodes[u], self.children[u]
        if not kids:
            return node.var
        if node.type < OPERATION:
            return f"{node.var}({self.describe(kids[0])})"
        return f"({self.describe(kids[0])}) {node.op} ({self.describe(kids[1])})"


def _map(v, lo1, hi1, lo2, hi2):
    return (v - lo1) / (hi1 - lo1) * (hi2 - lo2) + lo2
