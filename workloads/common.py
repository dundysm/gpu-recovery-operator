"""Witness math duplicated from gro.verifier.witness so workload images need no gro package.
tests/unit/test_witness.py asserts the two implementations agree."""
M64 = 0xFFFFFFFFFFFFFFFF
N, SAMPLES, VEC = 48, 8, 64


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def mat_ints(nonce, offset):
    return [[int(splitmix64(nonce * 1_000_003 + offset + i * N + j) % 7) - 3 for j in range(N)] for i in range(N)]


def sample_index(nonce):
    return [int(splitmix64(nonce + 77 + k) % (N * N)) for k in range(SAMPLES)]


def rank_vector(nonce, rank):
    return [int(splitmix64((nonce ^ (rank << 32)) + i) % 1000) for i in range(VEC)]
