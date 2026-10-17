"""Pure-Python BM25 (Okapi) index with component filters. No model weights (non-generative)."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter

from ..util import repo_root

TOK = re.compile(r"[A-Za-z0-9_./:-]+")
STOP = set("the a an and or of to in is it for on with this that be are was as at by from not but have has i we you".split())


def tokenize(s: str) -> list[str]:
    out = []
    for t in TOK.findall(s.lower()):
        t = t.strip("./:-")
        if t and t not in STOP and len(t) < 40:
            out.append(t)
            if "_" in t or "-" in t:
                out += [p for p in re.split(r"[_-]", t) if p and p not in STOP]
    return out


class BM25:
    def __init__(self, docs: list[dict], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokenize(d["title"] + " " + d["text"])) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query: str, component: str | None = None, limit: int = 5, max_chars: int = 1600) -> list[dict]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            d = self.docs[i]
            if component and d.get("component") != component:
                continue
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        out = []
        for s, i in scores[:limit]:
            d = self.docs[i]
            out.append({"doc_id": d["doc_id"], "url": d["url"], "title": d["title"], "component": d.get("component"),
                        "score": round(s, 3), "confidence": d.get("annotation", {}).get("confidence"),
                        "versions_mentioned": d.get("annotation", {}).get("versions_mentioned", []),
                        "excerpt": _excerpt(d["text"], q, max_chars),
                        "authority_note": "Remedies may require actions outside this incident's authority (host/driver changes are not available)."})
        return out


def _excerpt(text: str, q: list[str], n: int) -> str:
    low = text.lower()
    pos = min([low.find(w) for w in q if low.find(w) >= 0] or [0])
    start = max(0, pos - n // 4)
    return text[start:start + n]


def load(snapshot: str = "data/corpus/snapshot.jsonl") -> BM25 | None:
    p = os.path.join(repo_root(), snapshot)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return BM25([json.loads(l) for l in f if l.strip()])
