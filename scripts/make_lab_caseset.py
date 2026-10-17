"""Build a lab case set: one single-fault case per QUALIFIED recipe (prefer val split, never test for dev baselines)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gro.lab.cases import generate

q = {}
for f in sys.argv[2:]:
    for rid, v in json.load(open(f))["recipes"].items():
        if v.get("qualified"):
            q[rid] = f
splits = generate()
out = []
for rid in q:
    for sp in ("validation", "train"):
        c = [x for x in splits[sp] if x.private.fault_recipe_ids == [rid]]
        if c:
            c = c[0].model_copy(deep=True); c.private.tool_perturbations = []
            out.append(c); break
os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True)
with open(sys.argv[1], "w") as fh:
    for c in out:
        fh.write(c.model_dump_json() + "\n")
print(len(out), [c.case_id for c in out])
