import json
import os
import time
import urllib.error
import urllib.request
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.database import get_connection, init_db
from backend.rag import index_kb_docs, retrieve_context
from workflows.automation_runner import dispatch_ticket_workflow

app = FastAPI(title="AI-HAS Backend API", version="0.4.0")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

IntentType = Literal[
    "kb_qa",
    "password_reset",
    "software_access",
    "vpn_issue",
    "human_escalation",
]

TicketStatus = Literal["auto_resolved", "open", "escalated", "closed"]
TicketPriority = Literal["low", "medium", "high", "critical"]


class ChatRequest(BaseModel):
    user_id: str
    role: Literal["employee", "it_agent", "admin"] = "employee"
    message: str


class Citation(BaseModel):
    source: str
    section: str
    distance: float


class TicketSummary(BaseModel):
    ticket_id: int
    intent: str
    priority: str
    status: str
    summary: str


class ChatResponse(BaseModel):
    intent: IntentType
    action_required: bool
    reply: str
    citations: list[Citation] = []
    ticket: Optional[TicketSummary] = None


class TicketCreate(BaseModel):
    user_id: str
    intent: IntentType = "human_escalation"
    priority: TicketPriority = "medium"
    summary: str


class TicketRecord(BaseModel):
    ticket_id: int
    user_id: str
    intent: str
    priority: str
    status: str
    summary: str
    created_at: str


class ChatLogRecord(BaseModel):
    log_id: int
    user_id: str
    user_message: str
    bot_reply: str
    intent: str
    citations: list[dict]
    latency_ms: float
    created_at: str


def classify_intent(text: str) -> IntentType:
    q = text.lower()
    if any(k in q for k in ["password", "locked out", "reset pin", "mfa reset"]):
        return "password_reset"
    if any(k in q for k in ["vpn", "anyconnect", "globalprotect", "tunnel"]):
        return "vpn_issue"
    if any(k in q for k in ["access", "permission", "license", "install", "jira"]):
        return "software_access"
    if any(k in q for k in ["human", "agent", "urgent", "outage", "down"]):
        return "human_escalation"
    return "kb_qa"


def _synthesize_with_llm(user_message: str, intent: IntentType, matches: list[dict]) -> Optional[str]:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key or not matches:
        return None

    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    context_blocks = "\n\n".join(
        f"[{m['source']} | {m['section']}]\n{m['content']}" for m in matches
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an enterprise IT helpdesk assistant. Answer concisely using ONLY "
                    "the provided SOP context and cite the SOP filename."
                ),
            },
            {
                "role": "user",
                "content": f"Intent: {intent}\nUser Question: {user_message}\n\nSOP Context:\n{context_blocks}",
            },
        ],
    }

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError):
        return None


def build_grounded_reply(intent: IntentType, matches: list[dict], user_message: str = "") -> str:
    llm_reply = _synthesize_with_llm(user_message, intent, matches)
    if llm_reply:
        return llm_reply

    if not matches:
        return (
            f"Classified as '{intent}'. No matching SOP excerpts found yet; "
            "consider escalating to a human IT agent."
        )
    top = matches[0]
    excerpt = " ".join(line.strip() for line in top["content"].splitlines()[1:] if line.strip())
    return (
        f"[{intent}] Based on {top['source']} ({top['section']}): "
        f"{excerpt[:320]}{'...' if len(excerpt) > 320 else ''}"
    )


def create_ticket_row(
    user_id: str,
    intent: str,
    priority: str,
    summary: str,
    status: str = "open",
) -> TicketRecord:
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO tickets (user_id, intent, summary, status)
        VALUES (?, ?, ?, ?)
        """,
        (user_id, intent, summary, status),
    )
    ticket_id = cur.lastrowid
    conn.commit()
    row = cur.execute(
        """
        SELECT ticket_id, user_id, intent, summary, status, created_at
        FROM tickets
        WHERE ticket_id = ?
        """,
        (ticket_id,),
    ).fetchone()
    conn.close()
    data = dict(row)
    data["priority"] = priority
    data["created_at"] = "" if data.get("created_at") is None else str(data["created_at"])
    record = TicketRecord(**data)
    dispatch_ticket_workflow(
        ticket_id=record.ticket_id,
        user_id=record.user_id,
        intent=record.intent,
        priority=record.priority,
        status=record.status,
        summary=record.summary,
    )
    return record


def log_chat_interaction(
    user_id: str,
    user_message: str,
    bot_reply: str,
    intent: str,
    citations: list[dict],
    latency_ms: float,
) -> None:
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO chat_logs (user_id, user_message, bot_reply, intent, citations, latency_ms)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, user_message, bot_reply, intent, json.dumps(citations), latency_ms),
    )
    conn.commit()
    conn.close()


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    index_kb_docs()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/chat/route", response_model=ChatResponse)
def route_message(payload: ChatRequest) -> ChatResponse:
    start = time.perf_counter()
    intent = classify_intent(payload.message)
    matches = retrieve_context(payload.message, top_k=2)

    citations = [
        Citation(source=m["source"], section=m["section"], distance=m["distance"])
        for m in matches
    ]
    reply = build_grounded_reply(intent, matches, user_message=payload.message)
    action_required = intent in {"password_reset", "software_access", "human_escalation"}

    created_ticket: Optional[TicketSummary] = None
    if action_required:
        priority: TicketPriority = "high" if intent == "human_escalation" else "medium"
        status: TicketStatus = "escalated" if intent == "human_escalation" else "open"
        rec = create_ticket_row(
            user_id=payload.user_id,
            intent=intent,
            priority=priority,
            summary=payload.message[:240],
            status=status,
        )
        created_ticket = TicketSummary(
            ticket_id=rec.ticket_id,
            intent=rec.intent,
            priority=rec.priority,
            status=rec.status,
            summary=rec.summary,
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    log_chat_interaction(
        user_id=payload.user_id,
        user_message=payload.message,
        bot_reply=reply,
        intent=intent,
        citations=[c.model_dump() for c in citations],
        latency_ms=latency_ms,
    )

    return ChatResponse(
        intent=intent,
        action_required=action_required,
        reply=reply,
        citations=citations,
        ticket=created_ticket,
    )


@app.post("/api/v1/tickets", response_model=TicketRecord, status_code=201)
def create_ticket(payload: TicketCreate) -> TicketRecord:
    status: TicketStatus = "escalated" if payload.intent == "human_escalation" else "open"
    return create_ticket_row(
        user_id=payload.user_id,
        intent=payload.intent,
        priority=payload.priority,
        summary=payload.summary,
        status=status,
    )


@app.get("/api/v1/tickets", response_model=list[TicketRecord])
def list_tickets(status: Optional[TicketStatus] = None) -> list[TicketRecord]:
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    if status:
        rows = cur.execute(
            """
            SELECT ticket_id, user_id, intent, status, summary, created_at
            FROM tickets
            WHERE status = ?
            ORDER BY ticket_id DESC
            """,
            (status,),
        ).fetchall()
    else:
        rows = cur.execute(
            """
            SELECT ticket_id, user_id, intent, status, summary, created_at
            FROM tickets
            ORDER BY ticket_id DESC
            """
        ).fetchall()
    conn.close()
    return [
        TicketRecord(
            **{
                **dict(r),
                "priority": "medium",
                "created_at": "" if dict(r).get("created_at") is None else str(dict(r)["created_at"]),
            }
        )
        for r in rows
    ]


@app.patch("/api/v1/tickets/{ticket_id}/status", response_model=TicketRecord)
def update_ticket_status(ticket_id: int, status: TicketStatus) -> TicketRecord:
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE tickets SET status = ? WHERE ticket_id = ?",
        (status, ticket_id),
    )
    conn.commit()
    row = cur.execute(
        """
        SELECT ticket_id, user_id, intent, summary, status, created_at
        FROM tickets
        WHERE ticket_id = ?
        """,
        (ticket_id,),
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Ticket not found")
    data = dict(row)
    data["priority"] = "medium"
    data["created_at"] = "" if data.get("created_at") is None else str(data["created_at"])
    return TicketRecord(**data)


@app.get("/api/v1/logs", response_model=list[ChatLogRecord])
def list_chat_logs(limit: int = 20) -> list[ChatLogRecord]:
    init_db()
    conn = get_connection()
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT log_id, user_id, user_message, bot_reply, intent, citations, latency_ms, created_at
        FROM chat_logs
        ORDER BY log_id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()

    results: list[ChatLogRecord] = []
    for r in rows:
        item = dict(r)
        raw_citations = item.get("citations") or "[]"
        item["citations"] = json.loads(raw_citations) if isinstance(raw_citations, str) else raw_citations
        item["created_at"] = "" if item.get("created_at") is None else str(item["created_at"])
        results.append(ChatLogRecord(**item))
    return results

@app.get("/api/v1/workflows")
def list_workflow_events(limit: int = 20) -> list[dict]:
    from pathlib import Path

    log_path = Path("workflows/workflow_events.jsonl")
    if not log_path.exists():
        return []
    lines = [line.strip() for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    events = [json.loads(line) for line in reversed(lines[-limit:])]
    return events

from fastapi.staticfiles import StaticFiles

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")