"""Parse probe logs/checkpoints -> pass/fail JSON. Never asserts success without evidence in the logs."""
import json, os, re, sys, glob
out = sys.argv[1]
res = {"pass": False, "evidence": {}}
for stage in ("sft", "grpo"):
    log = open(os.path.join(out, f"{stage}.log")).read() if os.path.exists(os.path.join(out, f"{stage}.log")) else ""
    losses = re.findall(r"[Ll]oss[^0-9-]*(-?\d+\.\d+)", log)
    gn = re.findall(r"grad_norm[^0-9]*(\d+\.\d+)", log)
    ck = glob.glob(os.path.join(out, f"{stage}-ckpt", "**", "*.safetensors"), recursive=True) + glob.glob(os.path.join(out, f"{stage}-ckpt", "**", "*.pt"), recursive=True)
    res["evidence"][stage] = {"losses": losses[:5], "grad_norms": gn[:5], "checkpoint_files": ck[:5],
                              "traceback": "Traceback" in log}
res["pass"] = all(e["losses"] and not e["traceback"] and e["checkpoint_files"] and any(float(g) > 0 for g in e["grad_norms"] or ["0"])
                  for e in res["evidence"].values())
print(json.dumps(res, indent=2))
