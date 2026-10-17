"""Private injector/reset/qualification (spec 8.2, 14.3). Admin identity only."""
from __future__ import annotations

from ..broker.backend import LabAdmin
from .recipes.catalog import RECIPES


class PreStartEnvironmentFailure(Exception):
    pass


def inject(admin: LabAdmin, recipe_ids: list[str], params: dict) -> list[dict]:
    applied = []
    for rid in recipe_ids:
        for op, p in RECIPES[rid].ops(params.get(rid)):
            applied.append({"recipe": rid, "op": op, "result": admin.apply(op, p)})
    return applied
