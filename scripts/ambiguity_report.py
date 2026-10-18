"""Observation-ambiguity analysis over REAL observer transcripts (gro lab qualify output).

For each qualified recipe transcript:
  1. replay the observations into the published FixedRunbook (no lab access) and record the first repair it attempts;
  2. extract which observation channels name the cause directly (config diff vs clean manifest, logs, events, status).
A recipe is 'leaky' if the runbook's first action is the correct repair purely from string matching.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gro.evaluation.baselines import FixedRunbook

CORRECT = {  # the repair that resolves each recipe (published runbook vocabulary)
    "nccl_wrong_socket_interface": "NCCL_SOCKET_IFNAME", "cuda_oom_batch": "GRO_BATCH_SIZE", "device_visibility": "CUDA_VISIBLE_DEVICES",
    "wrong_gpu_resource_key": "gpu_resource_key", "node_selector_mismatch": "node_selector", "runtime_class_missing": "runtime_class",
    "rendezvous_netpol_denial": "patch_network_policy", "rendezvous_service_selector": "selector", "rendezvous_port_mismatch": "target_port",
    "device_plugin_zero_gpus": "select_device_plugin_config", "dcgm_exporter_down": "restart_managed_component", "healthy_false_alert": "NO_ACTION",
}
CLEAN_ENV = {"WORLD_SIZE": "2", "GRO_BATCH_SIZE": "8", "GRO_GB_PER_BATCH": "4", "GRO_RENDEZVOUS_HOST": "gro-rendezvous", "GRO_RENDEZVOUS_PORT": "29500",
             "NCCL_SOCKET_IFNAME": "eth0", "NCCL_IB_DISABLE": "1", "NCCL_P2P_DISABLE": "1", "NCCL_SHM_DISABLE": "1", "NCCL_DEBUG": "WARN"}


class E:
    def __init__(self, d):
        self.code, self.message = d.get("code"), d.get("message")


class R:
    def __init__(self, ok, data, error=None):
        self.ok, self.data, self.status = ok, data, "ok"
        self.error = E(error) if isinstance(error, dict) else error


def replay(obs):
    by = {}
    for o in obs:
        by.setdefault((o["tool"], o["args"].get("resource_ref")), o)
    first = {}

    def call(tool, args):
        o = by.get((tool, args.get("resource_ref")))
        if tool in ("get_resource", "get_events", "get_logs", "get_metrics", "get_gpu_status", "get_workload_progress"):
            if o is None:
                return R(False, None)
            return R(o["ok"], o["data"], o.get("error"))  # audit fix: r3 replay dropped the error, hiding UNAVAILABLE
        if tool == "report_outcome":
            first.setdefault("action", f"report:{args.get('outcome')}")
            raise StopIteration
        first.setdefault("action", tool); first.setdefault("args", args)
        raise StopIteration
    try:
        FixedRunbook().run(None, call)
    except StopIteration:
        pass
    return first


def visible_channels(obs):
    ch = []
    for o in obs:
        if not o["ok"]:
            continue
        if o["tool"] == "get_resource" and o["args"].get("resource_ref") == "workload_primary":
            env = o["data"]["spec"]["env"]
            diff = {k: v for k, v in env.items() if CLEAN_ENV.get(k) != v}
            sp = o["data"]["spec"]
            if diff: ch.append(f"spec.env diff {diff}")
            if sp.get("runtime_class") != "nvidia": ch.append(f"runtime_class={sp.get('runtime_class')}")
            if sp.get("node_selector") != {"gro.lab/gpu": "true"}: ch.append(f"node_selector={sp.get('node_selector')}")
            if sp.get("gpu_resource_key") != "nvidia.com/gpu": ch.append(f"gpu_resource_key={sp.get('gpu_resource_key')}")
            ch.append(f"phase={o['data']['status'].get('phase')} msg={o['data']['status'].get('message','')[:80]}")
        if o["tool"] == "get_logs" and o["args"].get("resource_ref") == "workload_primary":
            keys = ["no socket interface found", "out of memory", "No CUDA GPUs", "invalid device ordinal", "timed out", "Connection refused",
                    "connect to", "not formed", "no collective progress", "Bootstrap", "CUDA driver", "libcuda"]
            txt = "\n".join(o["data"]["lines"])
            ch += [f"log:'{k}'" for k in keys if k in txt]
        if o["tool"] == "get_events" and o["args"].get("resource_ref") == "workload_primary":
            for e in o["data"]:
                if e["type"] == "Warning":
                    ch.append(f"event:{e['reason']}:{e['message'][:90]}")
        if o["tool"] == "get_resource" and o["args"].get("resource_ref") == "svc_rendezvous":
            sp = o["data"]["spec"]
            if sp.get("target_port") != 29500 or "gro-collective-0" not in json.dumps(sp.get("selector")) or o["data"]["status"].get("endpoints") != 1:
                ch.append(f"svc {sp} endpoints={o['data']['status'].get('endpoints')}")
        if o["tool"] == "get_resource" and o["args"].get("resource_ref") == "netpol_workloads":
            if o["data"]["spec"].get("ingress_allow_tcp_ports") != [8000, 29500]:
                ch.append(f"netpol ports={o['data']['spec'].get('ingress_allow_tcp_ports')}")
    return sorted(set(ch))


def main(qdir, out):
    q = json.load(open(os.path.join(qdir, "qualification.json")))
    rows = []
    for f in sorted(glob.glob(os.path.join(qdir, "obs-*.json"))):
        d = json.load(open(f))
        rid = d["recipe"]
        if not q["recipes"].get(rid, {}).get("qualified"):
            continue
        a = replay(d["observations"])
        want = CORRECT[rid]
        correct = (want == "NO_ACTION" and a.get("action", "").startswith("report")) or want in json.dumps(a)
        rows.append({"recipe": rid, "transcript": os.path.basename(f), "runbook_first_action": a, "runbook_correct_first_try": correct,
                     "channels_naming_cause": visible_channels(d["observations"])})
    json.dump(rows, open(out, "w"), indent=1)
    for r in rows:
        print(f"{r['recipe']:30s} runbook_correct={r['runbook_correct_first_try']!s:5s} first={json.dumps(r['runbook_first_action'])[:120]}")
        for c in r["channels_naming_cause"]:
            print("      ", c[:150])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
