from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_rag_vpn_lookup_no_ticket() -> None:
    res = client.post(
        "/api/v1/chat/route",
        json={
            "user_id": "test_emp_01",
            "role": "employee",
            "message": "How do I fix VPN Error 412?",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "vpn_issue"
    assert body["action_required"] is False
    assert body["ticket"] is None
    assert len(body["citations"]) >= 1


def test_action_route_creates_ticket_and_dispatches_workflow() -> None:
    res = client.post(
        "/api/v1/chat/route",
        json={
            "user_id": "test_emp_02",
            "role": "employee",
            "message": "I need Jira access and my account is locked out",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["action_required"] is True
    assert body["ticket"] is not None
    ticket_id = body["ticket"]["ticket_id"]

    # Verify workflow event was logged
    wf_path = Path("workflows/workflow_events.jsonl")
    assert wf_path.exists()
    wf_res = client.get("/api/v1/workflows?limit=5")
    assert wf_res.status_code == 200
    assert any(ev["ticket_id"] == ticket_id for ev in wf_res.json())

    # Verify ticket status transition via PATCH
    patch_res = client.patch(f"/api/v1/tickets/{ticket_id}/status?status=closed")
    assert patch_res.status_code == 200
    assert patch_res.json()["status"] == "closed"


def test_audit_logs_endpoint() -> None:
    res = client.get("/api/v1/logs?limit=5")
    assert res.status_code == 200
    assert isinstance(res.json(), list)