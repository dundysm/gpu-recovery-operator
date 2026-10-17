from fastapi.testclient import TestClient


def test_api_tokens_and_no_private_leak(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path.parent if False else ".")
    from gro.control.api import build_app
    c = TestClient(build_app("development"))
    assert c.get("/api/v1/health").json()["execution_mode"] == "simulated"
    assert c.post("/api/v1/admin/lab/episodes?case_id=dev-n01-a").status_code == 403
    r = c.post("/api/v1/admin/lab/episodes?case_id=dev-n01-a&policy=fixed_runbook", headers={"Authorization": "Bearer dev-admin"})
    assert r.status_code == 200
    import time
    for _ in range(50):
        j = c.get(f"/api/v1/admin/jobs/{r.json()['job_id']}", headers={"Authorization": "Bearer dev-admin"}).json()
        if j.get("status") == "done":
            break
        time.sleep(0.1)
    d = c.get(f"/api/v1/incidents/{j['episode_id']}").json()
    assert "nccl_wrong_socket_interface" not in str(d.get("public_task")) and d["verdict"]["outcome"] == "recovered"
    assert c.get("/").status_code == 200
