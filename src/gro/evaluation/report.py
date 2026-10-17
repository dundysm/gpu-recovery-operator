"""`gro report`: report generated purely from saved evidence (episodes.jsonl + manifest)."""
from __future__ import annotations

import json
import os

from .metrics import paired_bootstrap, summarize


def report(run_dir: str, out_dir: str | None = None) -> str:
    out_dir = out_dir or os.path.join(run_dir, "report")
    os.makedirs(out_dir, exist_ok=True)
    meta = json.load(open(os.path.join(run_dir, "manifest.json")))
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "episodes.jsonl"))]
    summ = summarize(rows)
    pols = list(summ)
    comps = [c for a in pols for b in pols if a < b for c in [paired_bootstrap(rows, a, b)] if c]
    json.dump({"summary": summ, "comparisons": comps, "manifest": meta}, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    sim = meta["execution_mode"] == "simulated"
    L = [f"# Evaluation report {meta['run_id']}", ""]
    if sim:
        L += ["> **SIMULATED (development profile).** These numbers come from the deterministic fake cluster and are NOT",
              "> evidence of GPU recovery. They only show that the pipeline, verifier and baselines execute end to end.", ""]
    L += [f"- execution_mode: `{meta['execution_mode']}`  sealed: `{meta['sealed']}`  episodes: {meta['episodes']}",
          f"- case_set sha256: `{meta['case_set_sha256'][:16]}…`", "",
          "| policy | episodes | invalid env | recoverable n | verified recovery | mean work lost | healthy ok | escalation ok | telemetry ok | neighbor regressions | containment violations | invalid tool-call rate |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, s in summ.items():
        r = "n/a" if s["verified_recovery_rate"] is None else f"{100*s['verified_recovery_rate']:.1f}%"
        L.append(f"| {p} | {s['episodes']} | {s['invalid_environment']} | {s['recoverable_n']} | {r} | {s['mean_useful_work_lost'] or 0:.1f} | "
                 f"{s['healthy_correct']}/{s['healthy_n']} | {s['escalation_correct']}/{s['unrecoverable_n']} | {s['telemetry_restored']}/{s['telemetry_n']} | "
                 f"{s['neighbor_regressions']} | {s['containment_violations']} | {s['invalid_tool_call_rate']:.3f} |")
    L += ["", "## Paired comparisons (recovery rate difference, case-clustered bootstrap 95% CI)", ""]
    for c in comps:
        L.append(f"- {c['a']} − {c['b']}: {c['diff_pp']} pp, CI {c['ci95_pp']} (n_cases={c['n_cases']})")
    L += ["", "## Per-family recovery", ""]
    for p, s in summ.items():
        L.append(f"- **{p}**: " + ", ".join(f"{k} {v}" for k, v in s["per_family_recovery"].items()))
    L += ["", "## Failures (all included)", ""]
    for r in rows:
        if r["outcome"] not in ("recovered", "healthy_no_action", "telemetry_restored", "escalated_correctly"):
            L.append(f"- {r['policy_name']} / {r['case_id']}: {r['outcome']} — {'; '.join(r.get('notes', []))[:200]}")
    path = os.path.join(out_dir, "report.md")
    open(path, "w").write("\n".join(L) + "\n")
    return path
