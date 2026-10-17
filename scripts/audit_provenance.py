"""Provenance audit (spec 2.2). Fails if a used dependency was released after the cutoff or has unresolved
RESOLVE_* fields when --release is given."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import yaml


def audit(lock_path: str, release: bool = False) -> dict:
    lock = yaml.safe_load(open(lock_path))
    cutoff = datetime.fromisoformat(lock["cutoff_utc"].replace("Z", "+00:00"))
    problems, unresolved, rows = [], [], []
    for d in lock["dependencies"]:
        date = str(d["public_release_date"])
        try:
            dt = datetime.fromisoformat(date.replace("Z", "+00:00")) if "T" in date else datetime.fromisoformat(date + ("-01" if len(date) == 7 else "") + "T00:00:00+00:00")
            ok = dt <= cutoff
        except ValueError:
            ok = False
        if not ok:
            problems.append(f"{d['name']} released {date} (after cutoff or unparseable)")
        for k, v in d.items():
            if isinstance(v, str) and v.startswith("RESOLVE"):
                unresolved.append(f"{d['name']}.{k}")
        lic = d.get("license_file", "")
        if lic.startswith("third_party/") and not os.path.exists(lic):
            problems.append(f"{d['name']}: license file missing {lic}")
        rows.append({"name": d["name"], "version": d["version"], "released": date, "eligible": ok, "status": d.get("compatibility_status")})
    if release and unresolved:
        problems += [f"unresolved for release: {u}" for u in unresolved]
    return {"pass": not problems, "problems": problems, "unresolved": unresolved, "dependencies": rows}


if __name__ == "__main__":
    r = audit(sys.argv[1] if len(sys.argv) > 1 else "config/dependencies.lock.yaml", "--release" in sys.argv)
    print(json.dumps(r, indent=2)); sys.exit(0 if r["pass"] else 1)
