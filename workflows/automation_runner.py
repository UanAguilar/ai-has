import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKFLOW_LOG_PATH = Path("workflows/workflow_events.jsonl")


def _workflow_action_for_intent(intent: str) -> str:
    mapping = {
        "password_reset": "trigger_iam_password_reset_review",
        "software_access": "evaluate_preapproved_software_provisioning",
        "human_escalation": "page_oncall_it_agent_and_escalate",
        "vpn_issue": "attach_vpn_diagnostics_checklist",
    }
    return mapping.get(intent, "log_general_helpdesk_followup")


def dispatch_ticket_workflow(
    ticket_id: int,
    user_id: str,
    intent: str,
    priority: str,
    status: str,
    summary: str,
) -> dict[str, Any]:
    WORKFLOW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    action = _workflow_action_for_intent(intent)

    event: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": ticket_id,
        "user_id": user_id,
        "intent": intent,
        "priority": priority,
        "status": status,
        "summary": summary,
        "workflow_action": action,
        "webhook_delivered": False,
        "webhook_status": None,
    }

    webhook_url = os.getenv("WORKFLOW_WEBHOOK_URL", "").strip()
    if webhook_url:
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(event).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                event["webhook_delivered"] = True
                event["webhook_status"] = resp.status
        except (urllib.error.URLError, TimeoutError) as exc:
            event["webhook_error"] = str(exc)

    with WORKFLOW_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")

    return event