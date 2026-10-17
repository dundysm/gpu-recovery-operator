"""Deterministic context formatter (same for base and trained policies). No summarization model."""
import json

FORMATTER_VERSION = "fmt-v1"
MAX_TOOL_CHARS = 3000


def format_tool_result(res) -> str:
    d = res.model_dump(exclude_none=True)
    s = json.dumps(d, sort_keys=True, default=str)
    if len(s) > MAX_TOOL_CHARS:
        s = s[: MAX_TOOL_CHARS - 40] + '..."[truncated by formatter]"'
    return s
