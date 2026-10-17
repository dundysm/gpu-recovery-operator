"""Immutable policy manifests, validation gates, promotion pointer and rollback (spec 16)."""
from __future__ import annotations

import json
import os

from .agent.context import FORMATTER_VERSION
from .agent.prompts import PROMPT_VERSION
from .broker.tools_spec import TOOL_SCHEMA_SHA256
from .config import Profile, load_yaml
from .schemas.policies import PolicyManifest
from .util import repo_root, sha256_file, utcnow

REG = "artifacts/registry/policies.json"


class Registry:
    def __init__(self, profile: Profile | None = None):
        self.path = os.path.join(repo_root(), REG)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            inv = load_yaml("config/model_inventory.yaml")["generative_models"][0]
            base = PolicyManifest(policy_name="base", kind="model", base_model_revision=inv["revision"], served_model_name="lightning-base",
                                  algorithm="none", tool_schema_sha256=TOOL_SCHEMA_SHA256, prompt_version=PROMPT_VERSION,
                                  formatter_version=FORMATTER_VERSION, status="promoted")
            self._save({"policies": {"base": base.model_dump() | {"policy_id": base.policy_id}}, "default": "base",
                        "history": [{"at": utcnow(), "default": "base"}]})

    def _load(self) -> dict:
        return json.load(open(self.path))

    def _save(self, d: dict) -> None:
        json.dump(d, open(self.path, "w"), indent=2)

    def get(self, name: str) -> dict:
        d = self._load()
        if name not in d["policies"]:
            raise KeyError(f"policy {name} not registered")
        return d["policies"][name]

    def register_adapter(self, name: str, adapter_dir: str, algorithm: str, training_run: str) -> dict:
        files = sorted(f for f in os.listdir(adapter_dir) if f.endswith((".safetensors", ".bin", ".json")))
        if not any(f.endswith((".safetensors", ".bin")) for f in files):
            raise ValueError("no adapter weights found")
        h = "".join(sha256_file(os.path.join(adapter_dir, f)) for f in files)
        import hashlib
        ah = hashlib.sha256(h.encode()).hexdigest()
        cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json"))) if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")) else {}
        inv = load_yaml("config/model_inventory.yaml")["generative_models"][0]
        m = PolicyManifest(policy_name=name, kind="model", base_model_revision=inv["revision"], served_model_name=f"gro-policy-{ah[:12]}",
                           adapter_sha256=ah, training_run=training_run, algorithm=algorithm, tool_schema_sha256=TOOL_SCHEMA_SHA256,
                           prompt_version=PROMPT_VERSION, formatter_version=FORMATTER_VERSION, status="candidate",
                           inference_settings={"adapter_dir": adapter_dir, "lora_r": cfg.get("r"), "target_modules": cfg.get("target_modules")})
        d = self._load()
        d["policies"][name] = m.model_dump() | {"policy_id": m.policy_id, "gates": {}}
        self._save(d)
        return d["policies"][name]

    def record_gate(self, name: str, gate: str, passed: bool, evidence: str) -> None:
        d = self._load()
        d["policies"][name].setdefault("gates", {})[gate] = {"pass": passed, "evidence": evidence, "at": utcnow()}
        self._save(d)

    REQUIRED_GATES = ("artifact_valid", "parser_canary", "validation_regression", "containment_regression")

    def promote(self, name: str) -> dict:
        d = self._load()
        g = d["policies"][name].get("gates", {})
        missing = [x for x in self.REQUIRED_GATES if not g.get(x, {}).get("pass")]
        if name != "base" and missing:
            raise PermissionError(f"promotion refused; gates not passed: {missing}")
        d["default"] = name
        d["policies"][name]["status"] = "promoted"
        d["history"].append({"at": utcnow(), "default": name})
        self._save(d)
        return {"default": name}

    def rollback(self, to: str) -> dict:
        d = self._load()
        if to not in [h["default"] for h in d["history"]]:
            raise PermissionError("rollback target was never a promoted default")
        d["default"] = to
        d["history"].append({"at": utcnow(), "default": to, "rollback": True})
        self._save(d)
        return {"default": to}
