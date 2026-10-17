"""Correctness-witness math shared (by algorithm, not import) with the GPU workloads.

The verifier sends a fresh nonce; the workload must compute on the GPU and return results the
verifier can check exactly in pure Python. Integer-valued float32 matrices keep results exact.
workloads/*/ contain the torch implementation; tests/unit/test_witness.py checks both agree.
"""
from __future__ import annotations

from ..util import splitmix64

N = 48
SAMPLES = 8
VEC = 64


def _mat(nonce: int, offset: int) -> list[list[int]]:
    return [[int(splitmix64(nonce * 1_000_003 + offset + i * N + j) % 7) - 3 for j in range(N)] for i in range(N)]


def expected_matmul(nonce: int) -> dict:
    a, b = _mat(nonce, 0), _mat(nonce, N * N)
    bt = list(zip(*b))
    c = [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]
    total = sum(sum(r) for r in c)
    idx = [int(splitmix64(nonce + 77 + k) % (N * N)) for k in range(SAMPLES)]
    return {"checksum": total, "samples": [c[i // N][i % N] for i in idx], "sample_index": idx}


def rank_vector(nonce: int, rank: int) -> list[int]:
    return [int(splitmix64((nonce ^ (rank << 32)) + i) % 1000) for i in range(VEC)]


def expected_allreduce(nonce: int, world_size: int) -> dict:
    red = [0] * VEC
    for r in range(world_size):
        for i, v in enumerate(rank_vector(nonce, r)):
            red[i] += v
    return {"checksum": sum(red), "head": red[:SAMPLES], "world_size": world_size}
