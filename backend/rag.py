from pathlib import Path
import chromadb
from backend.database import get_connection, init_db

ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "kb_docs"
CHROMA_DIR = ROOT_DIR / "chroma_data"

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_or_create_collection(name="it_helpdesk_sops")


def chunk_markdown(text: str, source_file: str) -> list[dict]:
    """Splits a Markdown SOP into section-level chunks based on '##' headers."""
    sections = text.split("\n## ")
    chunks = []
    doc_title = sections[0].splitlines()[0].lstrip("# ").strip()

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


def retrieve_context(query: str, top_k: int = 2) -> list[dict]:
    """Retrieves top_k relevant SOP chunks with distance scores and citation metadata."""
    if collection.count() == 0:
        index_kb_docs()

    results = collection.query(query_texts=[query], n_results=top_k)
    hits = []
    if not results["documents"] or not results["documents"][0]:
        return hits

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append(
            {
                "source": meta["source"],
                "section": meta["section"],
                "content": doc,
                "distance": round(float(dist), 4),
            }
        )
    return hits


if __name__ == "__main__":
    count = index_kb_docs()
    print(f"Indexed {count} SOP chunks into {CHROMA_DIR}")
    sample_q = "How do I fix VPN Error 412?"
    matches = retrieve_context(sample_q, top_k=2)
    print(f"\nTest Query: '{sample_q}'")
    for m in matches:
        print(f"- [{m['source']} | {m['section']}] (distance={m['distance']})")