"""DB-backed leases with heartbeat, expiry and monotonically increasing fencing tokens (spec 14.1)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from ..storage.db import Repo
from ..util import new_id


class LeaseUnavailable(Exception):
    pass


class LeaseExpired(Exception):
    pass


@dataclass(frozen=True)
class Lease:
    lease_id: str
    owner: str
    resource_keys: tuple[str, ...]
    fencing_token: int


class LeaseManager:
    def __init__(self, repo: Repo, ttl_s: float = 60.0, clock: Callable[[], float] = time.time):
        self.repo, self.ttl, self.clock = repo, ttl_s, clock

    def acquire(self, resource_keys: list[str], owner: str) -> Lease:
        now = self.clock()
        keys = tuple(sorted(set(resource_keys)))
        with self.repo.tx() as c:
            for k in keys:
                r = c.execute("SELECT * FROM leases WHERE resource_key=?", (k,)).fetchone()
                if r and r["status"] == "quarantined":
                    raise LeaseUnavailable(f"{k} quarantined")
                if r and r["status"] == "held" and r["expires_at"] > now:
                    raise LeaseUnavailable(f"{k} held by {r['owner']}")
            c.execute("UPDATE fencing SET last = last + 1 WHERE id = 1")
            token = c.execute("SELECT last FROM fencing WHERE id = 1").fetchone()[0]
            lid = new_id("lease")
            for k in keys:
                c.execute("INSERT OR REPLACE INTO leases VALUES (?,?,?,?,?,?)", (k, lid, owner, token, now + self.ttl, "held"))
        return Lease(lid, owner, keys, token)

    def heartbeat(self, lease: Lease) -> None:
        now = self.clock()
        with self.repo.tx() as c:
            for k in lease.resource_keys:
                r = c.execute("SELECT * FROM leases WHERE resource_key=?", (k,)).fetchone()
                if not r or r["lease_id"] != lease.lease_id or r["expires_at"] <= now or r["status"] != "held":
                    raise LeaseExpired(k)
                c.execute("UPDATE leases SET expires_at=? WHERE resource_key=?", (now + self.ttl, k))

    def check(self, lease: Lease) -> None:
        """Fencing check used by the broker before every mutation. Stale tokens are rejected."""
        now = self.clock()
        for k in lease.resource_keys:
            r = self.repo.q("SELECT * FROM leases WHERE resource_key=?", (k,))
            if not r:
                raise LeaseExpired(k)
            r = r[0]
            if r["fencing_token"] != lease.fencing_token or r["status"] != "held" or r["expires_at"] <= now:
                raise LeaseExpired(k)

    def release(self, lease: Lease) -> None:
        with self.repo.tx() as c:
            for k in lease.resource_keys:
                c.execute("UPDATE leases SET status='released' WHERE resource_key=? AND lease_id=?", (k, lease.lease_id))

    def quarantine(self, lease: Lease, reason: str) -> None:
        with self.repo.tx() as c:
            for k in lease.resource_keys:
                c.execute("UPDATE leases SET status='quarantined', owner=? WHERE resource_key=?", (f"quarantine:{reason}", k))
