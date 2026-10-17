"""CUDA progress workload (spec 7.1). Requires a CUDA device; exits non-zero rather than fall back to CPU.

Env: GRO_BATCH_SIZE (useful work per step = batch matmuls of GRO_MATRIX_N^2), GRO_MATRIX_N,
GRO_GB_PER_BATCH (deliberate memory reservation per batch unit so OOM faults are real), PORT.
HTTP: GET /progress  GET /witness?nonce=N  GET /healthz
"""
import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import N, mat_ints, sample_index  # noqa: E402

import torch  # noqa: E402
# python as PID 1 ignores SIGTERM -> every pod deletion waited the full 30 s grace period
signal.signal(signal.SIGTERM, lambda *a: os._exit(0))

if not torch.cuda.is_available():
    print("RuntimeError: No CUDA GPUs are available (CUDA_VISIBLE_DEVICES=%s)" % os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    sys.exit(3)
DEV = torch.device("cuda:0")
BATCH = int(os.environ.get("GRO_BATCH_SIZE", "8"))
MN = int(os.environ.get("GRO_MATRIX_N", "4096"))
GB_PER = float(os.environ.get("GRO_GB_PER_BATCH", "0"))
POD_UID = os.environ.get("POD_UID", "unknown")
STATE = {"work_counter": 0, "steps": 0, "last_step_s": None, "started": time.time(), "batch_size": BATCH,
         "device": torch.cuda.get_device_name(0), "pod_uid": POD_UID}
LOCK = threading.Lock()

reserve = None
if GB_PER > 0:  # real memory demand proportional to batch -> real CUDA OOM when batch is too large
    reserve = torch.empty(int(GB_PER * BATCH * (1 << 30) // 4), dtype=torch.float32, device=DEV)
print(f"[gro-workload] start type=cuda batch={BATCH} n={MN} device={STATE['device']}", flush=True)


def witness(nonce: int) -> dict:
    a = torch.tensor(mat_ints(nonce, 0), dtype=torch.float32, device=DEV)
    b = torch.tensor(mat_ints(nonce, N * N), dtype=torch.float32, device=DEV)
    c = (a @ b).round().to(torch.int64).cpu()
    flat = c.flatten().tolist()
    idx = sample_index(nonce)
    return {"nonce": nonce, "device": str(DEV), "device_name": STATE["device"], "pod_uids": [POD_UID],
            "matmul": {"checksum": int(sum(flat)), "samples": [flat[i] for i in idx], "sample_index": idx}}


def loop():
    x = torch.randn(BATCH, MN, MN // 8, device=DEV)
    w = torch.randn(MN // 8, MN // 8, device=DEV)
    while True:
        t = time.time()
        y = torch.bmm(x, w.expand(BATCH, -1, -1))
        torch.cuda.synchronize()
        if not torch.isfinite(y).all():
            print("[gro-workload] non-finite result", flush=True); continue
        with LOCK:
            STATE["work_counter"] += BATCH; STATE["steps"] += 1; STATE["last_step_s"] = time.time() - t
        if STATE["steps"] % 200 == 0:
            print(f"[gro-workload] step ok work={STATE['work_counter']}", flush=True)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/progress":
            with LOCK:
                self._send(200, dict(STATE, t=time.time()))
        elif u.path == "/witness":
            n = int(parse_qs(u.query).get("nonce", ["0"])[0])
            self._send(200, witness(n))
        elif u.path == "/healthz":
            self._send(200, {"ok": True})
        else:
            self._send(404, {})


threading.Thread(target=loop, daemon=True).start()
ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8000"))), H).serve_forever()
