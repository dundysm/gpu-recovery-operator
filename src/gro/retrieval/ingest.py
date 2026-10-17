"""`gro data ingest`: fetch public GPU-stack issues (gh CLI) and docs into a local cache + source manifest.

Raw text stays in data/cache (not redistributed). The manifest records URL, identity, timestamps,
retrieval time and content hash. Annotations are original, rule-based (no generative model).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from html.parser import HTMLParser

import httpx

from ..config import load_yaml
from ..util import repo_root, sha256_bytes, utcnow

MAINTAINER = {"MEMBER", "OWNER", "COLLABORATOR"}
VERSION_RE = re.compile(r"\b(v?\d+\.\d+(?:\.\d+)?(?:-\w+)?)\b")
ERR_RE = re.compile(r"(error|fail|warn|timeout|timed out|xid|oom|out of memory|refused|no such|not found|crash)", re.I)


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(); self.out = []; self.skip = 0

    def handle_starttag(self, tag, a):
        if tag in ("script", "style", "nav", "header", "footer"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "header", "footer") and self.skip:
            self.skip -= 1

    def handle_data(self, d):
        if not self.skip and d.strip():
            self.out.append(d.strip())


def _gh_issues(repo: str, query: str, limit: int) -> list[dict]:
    cmd = ["gh", "issue", "list", "-R", repo, "--state", "all", "--limit", str(limit), "--search", query,
           "--json", "number,title,body,state,createdAt,closedAt,url,labels,comments,author"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[:300])
    return json.loads(p.stdout)


def _gh_issue(ref: str) -> dict:
    repo, num = ref.split("#")
    p = subprocess.run(["gh", "issue", "view", num, "-R", repo, "--json",
                        "number,title,body,state,createdAt,closedAt,url,labels,comments,author"], capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[:300])
    return json.loads(p.stdout)


def annotate(component: str, title: str, body: str, comments: list[dict], state: str) -> dict:
    text = f"{title}\n{body}"
    errs = [l.strip()[:200] for l in text.splitlines() if ERR_RE.search(l)][:8]
    maint = [c for c in comments if c.get("authorAssociation") in MAINTAINER]
    remedy = []
    for c in maint[-3:]:
        for l in (c.get("body") or "").splitlines():
            if re.search(r"(fix|set|use|upgrade|workaround|resolved|should|try)", l, re.I):
                remedy.append(l.strip()[:200])
    return {"component": component, "versions_mentioned": sorted(set(VERSION_RE.findall(text)))[:12], "symptom_lines": errs,
            "remedy_lines": remedy[:6],
            "confidence": "maintainer_comment" if maint and state.upper() == "CLOSED" else ("suggestion" if remedy else "report_only"),
            "locally_reproduced": False}


def ingest(manifest_path: str = "config/retrieval.yaml", max_comments: int = 6) -> dict:
    cfg = load_yaml(manifest_path)
    root = repo_root()
    cache = os.path.join(root, cfg["cache_dir"]); os.makedirs(cache, exist_ok=True)
    docs: dict[str, dict] = {}
    errors = []
    issues: list[tuple[str, str, dict]] = []
    for src in cfg["github_issue_sources"]:
        try:
            for it in _gh_issues(src["repo"], src["query"], src["limit"]):
                issues.append((src["repo"], src["component"], it))
        except Exception as e:  # noqa: BLE001
            errors.append({"source": src["repo"], "error": str(e)})
    comp_of = {s["repo"]: s["component"] for s in cfg["github_issue_sources"]}
    for ref in cfg.get("seed_issues", []):
        try:
            issues.append((ref.split("#")[0], comp_of.get(ref.split("#")[0], "unknown"), _gh_issue(ref)))
        except Exception as e:  # noqa: BLE001
            errors.append({"source": ref, "error": str(e)})
    now = utcnow()
    for repo, comp, it in issues:
        did = f"gh:{repo}#{it['number']}"
        comments = (it.get("comments") or [])[:max_comments]
        text = "\n\n".join([it["title"], it.get("body") or ""] + [c.get("body") or "" for c in comments])
        docs[did] = {"doc_id": did, "kind": "github_issue", "url": it["url"], "repository": repo, "number": it["number"],
                     "title": it["title"], "state": it["state"], "created_at": it["createdAt"], "closed_at": it.get("closedAt"),
                     "labels": [l["name"] for l in it.get("labels", [])], "retrieved_at": now, "component": comp,
                     "text": text[:20000], "annotation": annotate(comp, it["title"], it.get("body") or "", comments, it["state"])}
    for d in cfg.get("doc_sources", []):
        try:
            r = httpx.get(d["url"], timeout=30, follow_redirects=True)
            r.raise_for_status()
            if "html" in r.headers.get("content-type", ""):
                p = _Text(); p.feed(r.text); text = "\n".join(p.out)
            else:
                text = r.text
            # split long docs into sections so BM25 returns focused excerpts
            parts = [text[i:i + 3000] for i in range(0, min(len(text), 120000), 3000)]
            for j, part in enumerate(parts):
                did = f"doc:{d['url']}#{j}"
                docs[did] = {"doc_id": did, "kind": "official_doc", "url": d["url"], "title": f"{d['url'].rsplit('/', 1)[-1]} part {j}",
                             "component": d["component"], "retrieved_at": now, "text": part,
                             "annotation": {"component": d["component"], "confidence": "official_documentation", "locally_reproduced": False}}
        except Exception as e:  # noqa: BLE001
            errors.append({"source": d["url"], "error": str(e)})
    snap = os.path.join(root, cfg["snapshot_out"]); os.makedirs(os.path.dirname(snap), exist_ok=True)
    man = os.path.join(root, cfg["manifest_out"])
    with open(snap, "w") as f, open(man, "w") as m:
        for did in sorted(docs):
            d = docs[did]
            d["content_sha256"] = sha256_bytes(d["text"].encode())
            f.write(json.dumps(d) + "\n")
            m.write(json.dumps({k: d.get(k) for k in ("doc_id", "kind", "url", "repository", "number", "title", "state", "created_at",
                                                      "closed_at", "retrieved_at", "component", "content_sha256", "annotation")}) + "\n")
    with open(snap, "rb") as f:
        snap_sha = sha256_bytes(f.read())
    rep = {"documents": len(docs), "errors": errors, "snapshot": cfg["snapshot_out"], "snapshot_sha256": snap_sha,
           "manifest": cfg["manifest_out"], "retrieved_at": now}
    with open(os.path.join(root, "data", "corpus", "snapshot.meta.json"), "w") as f:
        json.dump(rep, f, indent=2)
    return rep
