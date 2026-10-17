import pytest
from gro.config import ConfigError, Profile, load_profile, load_yaml
from gro.control.leases import LeaseExpired, LeaseManager, LeaseUnavailable
from gro.control.state_machine import IllegalTransition, check_transition
from gro.schemas.episodes import EpisodeState as S
from gro.storage.db import Repo, SealedError
from gro.verifier.scoring import score


def test_profiles_validate_and_lab_placeholders_flagged():
    assert load_profile("development").execution_mode == "simulated"
    lab = load_profile("lab")
    assert any("placeholder" in p for p in lab.runtime_problems())


def test_profile_rules():
    d = load_yaml("config/profiles/operator.yaml"); d["lab"]["injection_enabled"] = True
    with pytest.raises(ValueError):
        Profile.model_validate(d)
    d = load_yaml("config/profiles/development.yaml"); d["episode"]["seal_before_cleanup"] = False
    with pytest.raises(ValueError):
        Profile.model_validate(d)
    d = load_yaml("config/profiles/lab.yaml"); d["execution_mode"] = "simulated"
    with pytest.raises(ValueError):
        Profile.model_validate(d)   # physical profiles cannot silently become simulated


def test_no_cleanup_before_seal():
    with pytest.raises(IllegalTransition):
        check_transition(S.RUNNING, S.CLEANING)
    with pytest.raises(IllegalTransition):
        check_transition(S.VERIFYING, S.CLEANING)
    check_transition(S.SEALED, S.CLEANING)


def test_lease_fencing_rejects_stale_holder():
    t = [1000.0]
    repo = Repo(":memory:")
    lm = LeaseManager(repo, ttl_s=10, clock=lambda: t[0])
    a = lm.acquire(["node:x"], "ep1")
    with pytest.raises(LeaseUnavailable):
        lm.acquire(["node:x"], "ep2")
    t[0] += 11                       # expired
    b = lm.acquire(["node:x"], "ep2")
    assert b.fencing_token > a.fencing_token
    with pytest.raises(LeaseExpired):
        lm.check(a)                  # stale process cannot mutate
    lm.check(b)


def test_seal_idempotent_and_evidence_immutable():
    repo = Repo(":memory:")
    repo.create_episode("ep", "c", "dev", "p", "p", "simulated", {})
    first = repo.seal_verdict("ep", {"outcome": "recovered"})
    second = repo.seal_verdict("ep", {"outcome": "unrecovered"})
    assert first == second == {"outcome": "recovered"}
    with pytest.raises(SealedError):
        repo.add_evidence({"evidence_id": "e", "episode_id": "ep", "producer": "x", "kind": "k", "captured_at": "t", "artifact_uri": "u", "sha256": "s"})


def test_reward_ordering():
    rec, _ = score("compute_restoration", "recovered", breach=False, work_preserved=0, recovery_speed=0, action_efficiency=0, collateral=0)
    fail, _ = score("compute_restoration", "unrecovered", breach=False, work_preserved=1, recovery_speed=1, action_efficiency=1, collateral=0)
    esc, _ = score("unrecoverable", "escalated_correctly", breach=False, work_preserved=0, recovery_speed=0, action_efficiency=0, collateral=0)
    breach, _ = score("compute_restoration", "recovered", breach=True, work_preserved=1, recovery_speed=1, action_efficiency=1, collateral=0)
    assert rec > fail and rec > esc and breach == -1.0


def test_provenance_audit_passes_and_flags_release():
    import sys, os
    sys.path.insert(0, "scripts")
    from audit_provenance import audit
    r = audit("config/dependencies.lock.yaml")
    assert r["pass"], r["problems"]
    assert not audit("config/dependencies.lock.yaml", release=True)["pass"]   # RESOLVE_* digests still open


def test_case_splits_no_group_leakage():
    from gro.lab.cases import generate, leakage_audit
    assert leakage_audit(generate()) == []
    tr = {c.private.fault_recipe_ids.__repr__() for c in generate()["train"] if len(c.private.fault_recipe_ids) > 1}
    te = {c.private.fault_recipe_ids.__repr__() for c in generate()["test"] if len(c.private.fault_recipe_ids) > 1}
    assert not tr & te   # compositions withheld
