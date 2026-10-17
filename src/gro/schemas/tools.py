from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

ErrorCode = Literal[
    "INVALID_ARGUMENT", "OUT_OF_SCOPE", "LEASE_EXPIRED", "RESOURCE_VERSION_CONFLICT", "NOT_FOUND",
    "UNAVAILABLE", "DEADLINE_EXCEEDED", "ACTION_PENDING", "OUTCOME_UNKNOWN", "BUDGET_EXCEEDED",
    "PRECONDITION_FAILED", "UNKNOWN_TOOL", "FORBIDDEN",
]


class ToolError(BaseModel):
    code: ErrorCode
    message: str
    retryable: bool = False
    suggested_observation: Optional[str] = None


class ToolResult(BaseModel):
    call_id: str
    ok: bool
    status: str
    data: Any = None
    error: Optional[ToolError] = None
    action_id: Optional[str] = None
    evidence_ids: list[str] = Field(default_factory=list)
    observed_at: str
    truncated: bool = False
    next_cursor: Optional[str] = None


class ToolSpec(BaseModel):
    name: str
    description: str
    effect: Literal["read", "mutate", "terminal"]
    parameters: dict[str, Any]  # JSON schema
    timeout_s: float = 20.0
    idempotent: bool = True

    def openai_tool(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}
