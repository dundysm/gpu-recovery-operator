"""Export Gym dataset rows from case splits. Rows carry only public fields + case_id for seed_session."""
from __future__ import annotations

import json
import os

from ..agent.prompts import SYSTEM_PROMPT
from ..broker.tools_spec import TOOLS
from ..lab.cases import load


def responses_tools() -> list[dict]:
    return [{"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters, "strict": False} for t in TOOLS]


def export(case_set: str, out: str) -> int:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    n = 0
    with open(out, "w") as f:
        for c in load(case_set):
            user = (f"Symptom ({c.symptom_source}): {c.public_symptom}\nObjective: {c.public_objective}\n"
                    f"Use list_scope_resources to see assigned resource_refs.")
            f.write(json.dumps({"case_id": c.case_id, "responses_create_params": {
                "input": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                "tools": responses_tools()}}) + "\n")
            n += 1
    return n
