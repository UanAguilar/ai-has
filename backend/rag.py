from pathlib import Path
import re
import chromadb
from backend.database import get_connection, init_db

ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "kb_docs"
CHROMA_DIR = ROOT_DIR / "chroma_data"

# Chroma L2 distance cutoff: lower means closer semantic match.
# Tune between 1.15 and 1.35 depending on your SOP phrasing.
MAX_DISTANCE_THRESHOLD = 1.25

IT_DOMAIN_KEYWORDS = {
    "vpn",
    "wifi",
    "wi-fi",
    "network",
    "internet",
    "password",
    "mfa",
    "2fa",
    "authenticator",
    "otp",
    "login",
    "log in",
    "signin",
    "sign in",
    "lockout",
    "locked",
    "account",
    "email",
    "outlook",
    "software",
    "access",
    "provision",
    "provisioning",
    "permission",
    "permissions",
    "role",
    "jira",
    "aws",
    "iam",
    "adobe",
    "jetbrains",
    "database",
    "db",
    "laptop",
    "pc",
    "computer",
    "printer",
    "error",
    "412",
    "outage",
    "server",
    "ticket",
    "install",
    "license",
    "system",
    "app",
    "application",
    "security",
    "reset",
    "troubleshoot",
    "troubleshooting",
    "helpdesk",
    "it",
}

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_or_create_collection(name="it_helpdesk_sops")


def chunk_markdown(text: str, source_file: str) -> list[dict]:
    """Splits a Markdown SOP into section-level chunks based on '##' headers."""
    sections = text.split("\n## ")
    chunks = []
    title_line = sections[0].splitlines()[0].lstrip("# ").strip() if sections and sections[0].strip() else source_file
    doc_title = title_line or source_file

    for idx, section in enumerate(sections):
        cleaned = section.strip() if idx == 0 else f"## {section.strip()}"
        if not cleaned:
            continue
        section_heading = cleaned.splitlines()[0].lstrip("# ").strip()
        chunks.append(
            {
                "id": f"{source_file}::chunk_{idx}",
                "text": cleaned,
                "metadata": {
                    "source": source_file,
                    "title": doc_title,
                    "section": section_heading,
                },
            }
        )
    return chunks


def index_kb_docs() -> int:
    """Indexes all Markdown files in kb_docs/ into ChromaDB and updates SQLite metadata."""
    init_db()
    conn = get_connection()
    cur = conn.cursor()

    total_chunks = 0
    md_files = sorted(KB_DIR.glob("*.md"))

    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8")
        chunks = chunk_markdown(content, md_path.name)
        if not chunks:
            continue

        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )

        doc_id = md_path.stem.split("_")[0]  # e.g., SOP-001
        doc_title = chunks[0]["metadata"]["title"]
        cur.execute(
            """
            INSERT INTO kb_documents (doc_id, title, file_path, chunk_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                title=excluded.title,
                file_path=excluded.file_path,
                chunk_count=excluded.chunk_count,
                indexed_at=CURRENT_TIMESTAMP
            """,
            (doc_id, doc_title, f"kb_docs/{md_path.name}", len(chunks)),
        )
        total_chunks += len(chunks)

    conn.commit()
    conn.close()
    return total_chunks


def is_it_helpdesk_query(query: str) -> bool:
    """Returns True if the query contains recognizable IT/helpdesk keywords."""
    lowered = query.lower()
    tokens = set(re.findall(r"[a-z0-9\-]+", lowered))
    return bool(tokens & IT_DOMAIN_KEYWORDS)


def retrieve_context(
    query: str,
    top_k: int = 2,
    max_distance: float | None = MAX_DISTANCE_THRESHOLD,
    strict_relevance: bool = True,
) -> list[dict]:
    """Retrieves relevant SOP chunks with distance scores and citation metadata."""
    if collection.count() == 0:
        index_kb_docs()

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    if not results.get("documents") or not results["documents"][0]:
        return hits

    distances = results.get("distances", [[]])[0]
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        distances,
    ):
        dist_val = round(float(dist), 4)
        if strict_relevance and max_distance is not None and dist_val > max_distance:
            continue
        hits.append(
            {
                "source": meta["source"],
                "section": meta["section"],
                "content": doc,
                "distance": dist_val,
            }
        )

    # Extra safety: if the query has zero IT keywords and only weak matches, drop them
    if strict_relevance and not is_it_helpdesk_query(query) and len(hits) == 1 and hits[0]["distance"] > 1.05:
        return []

    return hits


if __name__ == "__main__":
    count = index_kb_docs()
    print(f"Indexed {count} SOP chunks into {CHROMA_DIR}")

    for sample_q in ["How do I fix VPN Error 412?", "is a banana a fruit"]:
        matches = retrieve_context(sample_q, top_k=2)
        print(f"\nTest Query: '{sample_q}' -> {len(matches)} relevant match(es)")
        for m in matches:
            print(f"- [{m['source']} | {m['section']}] (distance={m['distance']})")