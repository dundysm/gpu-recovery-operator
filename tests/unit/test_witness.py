import importlib.util, os
from gro.verifier import witness as W

spec = importlib.util.spec_from_file_location("wcommon", os.path.join(os.path.dirname(__file__), "../../workloads/common.py"))
wc = importlib.util.module_from_spec(spec); spec.loader.exec_module(wc)


def test_workload_and_verifier_witness_math_agree():
    for nonce in (1, 12345, 2**40 + 7):
        a, b = wc.mat_ints(nonce, 0), wc.mat_ints(nonce, wc.N * wc.N)
        c = [[sum(x * y for x, y in zip(r, col)) for col in zip(*b)] for r in a]
        flat = [v for r in c for v in r]
        exp = W.expected_matmul(nonce)
        assert sum(flat) == exp["checksum"]
        assert [flat[i] for i in wc.sample_index(nonce)] == exp["samples"]
        red = [sum(x) for x in zip(*(wc.rank_vector(nonce, r) for r in range(2)))]
        assert sum(red) == W.expected_allreduce(nonce, 2)["checksum"]


def test_missing_rank_changes_allreduce():
    assert W.expected_allreduce(9, 2)["checksum"] != W.expected_allreduce(9, 1)["checksum"]


def test_lab_kustomize_code_in_sync():
    root = os.path.join(os.path.dirname(__file__), "../..")
    for a, b in [("workloads/common.py", "deploy/kubernetes/lab/code/common.py"),
                 ("workloads/cuda_progress/worker.py", "deploy/kubernetes/lab/code/cuda_worker.py"),
                 ("workloads/collective_progress/worker.py", "deploy/kubernetes/lab/code/collective_worker.py")]:
        assert open(os.path.join(root, a)).read() == open(os.path.join(root, b)).read(), "run scripts/sync_workload_code.sh"
