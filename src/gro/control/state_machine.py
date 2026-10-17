"""Episode lifecycle (spec 6.2). Illegal transitions raise; cleanup cannot precede seal."""
from __future__ import annotations

from ..schemas.episodes import EpisodeState as S

ALLOWED: dict[S, set[S]] = {
    S.CREATED: {S.LEASED, S.INVALID_ENVIRONMENT},
    S.LEASED: {S.RESETTING, S.INVALID_ENVIRONMENT},
    S.RESETTING: {S.CLEAN_VERIFIED, S.INVALID_ENVIRONMENT, S.QUARANTINED},
    S.CLEAN_VERIFIED: {S.INJECTING, S.INVALID_ENVIRONMENT},
    S.INJECTING: {S.FAULT_VERIFIED, S.INVALID_ENVIRONMENT},
    S.FAULT_VERIFIED: {S.RUNNING, S.INVALID_ENVIRONMENT},
    S.RUNNING: {S.VERIFYING},
    S.VERIFYING: {S.SEALED},
    S.SEALED: {S.CLEANING},
    S.CLEANING: {S.CLOSED, S.QUARANTINED},
    S.INVALID_ENVIRONMENT: {S.SEALED, S.CLEANING, S.QUARANTINED},
    S.CLOSED: set(),
    S.QUARANTINED: set(),
}


class IllegalTransition(Exception):
    pass


def check_transition(cur: S, nxt: S) -> None:
    if nxt not in ALLOWED[cur]:
        raise IllegalTransition(f"{cur.value} -> {nxt.value}")
