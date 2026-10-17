from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from ..util import sha256_obj


class PolicyManifest(BaseModel):
    policy_name: str                     # e.g. base, sft-r16-<hash>, rl-<hash>, scripted-dev
    kind: Literal["model", "baseline", "simulated_scripted"]
    base_model_revision: Optional[str] = None
    served_model_name: Optional[str] = None  # name passed to vLLM `model` field (adapter name for LoRA)
    adapter_sha256: Optional[str] = None
    training_run: Optional[str] = None
    algorithm: Optional[Literal["none", "sft", "grpo"]] = "none"
    tool_schema_sha256: str = ""
    prompt_version: str = ""
    formatter_version: str = ""
    corpus_sha256: str = ""
    inference_settings: dict = {}
    status: Literal["candidate", "validated", "promoted", "retired", "rejected"] = "candidate"

    @property
    def policy_id(self) -> str:
        d = self.model_dump(exclude={"status"})
        return f"pol_{sha256_obj(d)[:16]}"
