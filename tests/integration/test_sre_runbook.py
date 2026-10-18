"""sre_runbook: runs end to end on the simulated broker, and replays the committed REAL lab transcripts."""
import glob, importlib.util, json, os
from gro.evaluation.baselines import FixedRunbook, SreRunbook

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _report():
    spec = importlib.util.spec_from_file_location("amb", os.path.join(ROOT, "scripts", "ambiguity_report.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_sre_runbook_sim_cases_run(dev, cases):
    p, env, repo, orch = dev
    outs = {cid: orch.run(c, SreRunbook(), "sre", "sre")["outcome"] for cid, c in cases.items()}
    assert outs and all(isinstance(o, str) for o in outs.values())


def test_sre_runbook_real_replay_not_worse_than_fixed():
    m = _report()
    files = []
    for q in sorted(glob.glob(os.path.join(ROOT, "runs", "lab-2026-10-17-qualification", "lab", "qualification-r*"))):
        qual = json.load(open(os.path.join(q, "qualification.json")))
        files += [f for f in glob.glob(os.path.join(q, "obs-*.json")) if qual["recipes"].get(json.load(open(f))["recipe"], {}).get("qualified")]
    assert files
    fixed = sre = 0
    for f in files:
        d = json.load(open(f))
        fixed += m.strict_ok(d["recipe"], {k: v for k, v in m.replay(d["observations"], "fixed_runbook").items() if k != "tool_calls"})
        sre += m.strict_ok(d["recipe"], {k: v for k, v in m.replay(d["observations"], "sre_runbook").items() if k != "tool_calls"})
    assert sre >= fixed
