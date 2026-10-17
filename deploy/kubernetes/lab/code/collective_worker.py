"""Distributed collective workload (spec 7.2): torch.distributed NCCL all_reduce progress loop.

Every rank serves /progress; rank 0 serves /witness?nonce=N: it broadcasts the nonce to all ranks
through the process group, each rank contributes rank_vector(nonce, rank), and the all_reduce
result proves participation of every rank. Rendezvous: MASTER_ADDR (Service) : GRO_RENDEZVOUS_PORT.
"""
import json, os, signal, queue, sys, threading, time
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import SAMPLES, VEC, rank_vector  # noqa: E402

import torch  # noqa: E402
# python as PID 1 ignores SIGTERM -> every pod deletion waited the full 30 s grace period
signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
import torch.distributed as dist  # noqa: E402

if not torch.cuda.is_available():
    print("RuntimeError: No CUDA GPUs are available", flush=True); sys.exit(3)
RANK = int(os.environ.get("RANK") or os.environ["HOSTNAME"].rsplit("-", 1)[-1])
WORLD = int(os.environ.get("WORLD_SIZE", "2"))
BATCH = int(os.environ.get("GRO_BATCH_SIZE", "8"))
ELEMS = int(os.environ.get("GRO_TENSOR_ELEMS", "1048576"))
POD_UID = os.environ.get("POD_UID", "unknown")
os.environ["MASTER_PORT"] = os.environ.get("GRO_RENDEZVOUS_PORT", "29500")
os.environ.setdefault("MASTER_ADDR", os.environ.get("GRO_RENDEZVOUS_HOST", "gro-rendezvous"))
DEV = torch.device("cuda:0")
torch.cuda.set_device(DEV)
STATE = {"rank": RANK, "world_size": WORLD, "work_counter": 0, "collectives": 0, "last_progress": None, "batch_size": BATCH,
         "pod_uid": POD_UID, "transport": "nccl-socket" if os.environ.get("NCCL_IB_DISABLE") == "1" else "nccl-auto",
         "group_formed": False}
LOCK = threading.Lock()
REQ: "queue.Queue[int]" = queue.Queue()
RES: "queue.Queue[dict]" = queue.Queue()
print(f"[gro-workload] start type=collective rank={RANK}/{WORLD} master={os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']} "
      f"NCCL_SOCKET_IFNAME={os.environ.get('NCCL_SOCKET_IFNAME')}", flush=True)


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
        elif u.path == "/witness" and RANK == 0:
            REQ.put(int(parse_qs(u.query).get("nonce", ["0"])[0]))
            try:
                self._send(200, RES.get(timeout=30))
            except queue.Empty:
                self._send(504, {"error": "collective did not complete witness within 30s"})
        else:
            self._send(404, {})


threading.Thread(target=lambda: ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8000"))), H).serve_forever(), daemon=True).start()

def _watchdog():
    # A rank whose peer died can hang inside NCCL forever (seen on real hardware 2026-10-17), so exit and let the
    # StatefulSet restart it. Stall = no completed collective for GRO_STALL_EXIT_S after the group formed.
    t0 = time.time()
    init_s, stall_s = float(os.environ.get("GRO_INIT_EXIT_S", "240")), float(os.environ.get("GRO_STALL_EXIT_S", "60"))
    while True:
        time.sleep(5)
        now = time.time()
        if not STATE["group_formed"] and now - t0 > init_s:
            print(f"[gro-workload] process group not formed after {init_s:.0f}s; exiting", flush=True); os._exit(5)
        lp = STATE["last_progress"] or t0
        if STATE["group_formed"] and now - lp > stall_s:
            print(f"[gro-workload] no collective progress for {now - lp:.0f}s; exiting", flush=True); os._exit(4)


threading.Thread(target=_watchdog, daemon=True).start()
dist.init_process_group("nccl", rank=RANK, world_size=WORLD, timeout=timedelta(seconds=int(os.environ.get("GRO_NCCL_TIMEOUT", "120"))))
STATE["group_formed"] = True
uids = [None] * WORLD
dist.all_gather_object(uids, POD_UID)
# deliberate per-batch memory reservation (like activations scaling with batch) so an oversized batch is a REAL OOM
GB_PER = float(os.environ.get("GRO_GB_PER_BATCH", "0"))
if GB_PER > 0:
    _reserve = torch.empty(int(BATCH * GB_PER * (1 << 30)), dtype=torch.uint8, device=DEV)
buf = torch.ones(ELEMS, device=DEV)
ctrl = torch.zeros(2, dtype=torch.int64, device=DEV)
while True:
    # control step: rank 0 announces whether a witness is requested (nonce in ctrl[1])
    ctrl.zero_()
    if RANK == 0 and not REQ.empty():
        ctrl[0], ctrl[1] = 1, REQ.get()
    dist.broadcast(ctrl, src=0)
    if int(ctrl[0]) == 1:
        nonce = int(ctrl[1])
        v = torch.tensor(rank_vector(nonce, RANK), dtype=torch.int64, device=DEV)
        dist.all_reduce(v)
        got = v.cpu().tolist()
        if RANK == 0:
            RES.put({"nonce": nonce, "device": str(DEV), "pod_uids": uids, "ranks_participating": list(range(WORLD)),
                     "allreduce": {"checksum": int(sum(got)), "head": got[:SAMPLES], "world_size": dist.get_world_size()}})
    for _ in range(BATCH):
        dist.all_reduce(buf)
        buf.div_(WORLD)
    torch.cuda.synchronize()
    with LOCK:
        STATE["work_counter"] += BATCH; STATE["collectives"] += BATCH; STATE["last_progress"] = time.time()
    if STATE["collectives"] % 800 == 0:
        print(f"[gro-workload] step ok work={STATE['work_counter']}", flush=True)
