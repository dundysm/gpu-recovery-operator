import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from gro.config import load_profile
from gro.control.environment import build_environment
from gro.control.orchestrator import Orchestrator
from gro.storage.artifacts import ArtifactStore
from gro.storage.db import Repo
from gro.lab.cases import generate


@pytest.fixture
def dev(tmp_path):
    p = load_profile("development")
    env = build_environment(p)
    repo = Repo(":memory:")
    orch = Orchestrator(p, env, repo, ArtifactStore(str(tmp_path / "art")))
    return p, env, repo, orch


@pytest.fixture
def cases():
    return {c.case_id: c for s in generate().values() for c in s}
