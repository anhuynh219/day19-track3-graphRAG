import json
import hashlib
import time
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import config


def load_documents(data_dir: str) -> list[dict]:
    docs = []
    for path in sorted(Path(data_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs.append({"doc_id": path.stem, "text": text})
    return docs


def chunk_document(doc: dict, chunk_size: int = 800, overlap: int = 100) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    chunks = splitter.split_text(doc["text"])
    return [
        {
            "chunk_id": f"{doc['doc_id']}_chunk_{i}",
            "doc_id": doc["doc_id"],
            "text": chunk,
        }
        for i, chunk in enumerate(chunks)
    ]


EXTRACTION_PROMPT = """Extract entities and relationships from this text.

Text: {text}

Return ONLY valid JSON with no extra text:
{{
  "entities": [{{"name": "...", "type": "COMPANY|PERSON|PRODUCT|LOCATION|TECHNOLOGY|EVENT|METRIC"}}],
  "triples": [{{"subject": "...", "relation": "...", "object": "..."}}]
}}

Rules:
- Normalize entity names to Title Case
- Use SCREAMING_SNAKE_CASE for relation types
- Only include entities clearly mentioned in the text"""


def extract_triples(chunk_text: str, model) -> dict:
    prompt = EXTRACTION_PROMPT.format(text=chunk_text[:3000])
    response = model.generate_content(prompt)
    text = response.text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return {"entities": [], "triples": []}


def push_to_neo4j(
    triples: list[dict],
    entities: list[dict],
    chunk_id: str,
    driver,
) -> None:
    entity_types = {
        e["name"].strip().title(): e.get("type", "ENTITY") for e in entities
    }
    with driver.session() as session:
        for triple in triples:
            if not triple.get("subject") or not triple.get("object") or not triple.get("relation"):
                continue
            subj = triple["subject"].strip().title()
            obj = triple["object"].strip().title()
            rel = triple["relation"].strip().upper().replace(" ", "_")
            session.run(
                """
                MERGE (s:Entity {name: $subj})
                SET s.type = $subj_type
                MERGE (o:Entity {name: $obj})
                SET o.type = $obj_type
                MERGE (s)-[r:RELATES {type: $rel, chunk_id: $chunk_id}]->(o)
                """,
                subj=subj,
                obj=obj,
                rel=rel,
                chunk_id=chunk_id,
                subj_type=entity_types.get(subj, "ENTITY"),
                obj_type=entity_types.get(obj, "ENTITY"),
            )


def get_embedding(text: str) -> list[float]:
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=text,
        task_type="retrieval_document",
    )
    return result["embedding"]


def _make_qdrant() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=60)


def push_to_qdrant(chunk: dict, embedding: list[float], qdrant: QdrantClient) -> None:
    point_id = int(hashlib.md5(chunk["chunk_id"].encode()).hexdigest(), 16) % (2**63)
    qdrant.upsert(
        collection_name=config.QDRANT_COLLECTION,
        points=[
            PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                },
            )
        ],
    )


def ensure_qdrant_collection(qdrant: QdrantClient, vector_size: int = 3072) -> None:
    existing = [c.name for c in qdrant.get_collections().collections]
    if config.QDRANT_COLLECTION not in existing:
        qdrant.create_collection(
            collection_name=config.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def _make_driver():
    return GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
        connection_timeout=20,
        connection_acquisition_timeout=30,
    )


def _checkpoint_path() -> Path:
    return Path("indexing_checkpoint.txt")


def _load_checkpoint() -> set:
    p = _checkpoint_path()
    if p.exists():
        return set(p.read_text().splitlines())
    return set()


def _save_checkpoint(doc_id: str) -> None:
    with _checkpoint_path().open("a") as f:
        f.write(doc_id + "\n")


def run_indexing(data_dir: str = "data/extracted/dataset") -> None:
    import sys
    from neo4j.exceptions import ServiceUnavailable
    from qdrant_client.http.exceptions import ResponseHandlingException

    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.5-flash-lite")

    qdrant = _make_qdrant()
    ensure_qdrant_collection(qdrant)

    docs = load_documents(data_dir)
    done = _load_checkpoint()
    remaining = [d for d in docs if d["doc_id"] not in done]
    print(f"Loaded {len(docs)} docs. Already done: {len(done)}. Remaining: {len(remaining)}.", flush=True)

    for doc_idx, doc in enumerate(remaining):
        chunks = chunk_document(doc)
        print(f"[{doc_idx + 1}/{len(remaining)}] {doc['doc_id']}: {len(chunks)} chunks", flush=True)

        driver = _make_driver()
        errors = 0
        try:
            for ci, chunk in enumerate(chunks):
                try:
                    result = extract_triples(chunk["text"], model)

                    try:
                        push_to_neo4j(result.get("triples", []), result.get("entities", []), chunk["chunk_id"], driver)
                    except (ServiceUnavailable, Exception) as e:
                        if "routing" in str(e).lower() or "unavailable" in str(e).lower() or "connection" in str(e).lower():
                            print(f"  chunk {ci}: Neo4j reconnecting...", flush=True)
                            try:
                                driver.close()
                            except Exception:
                                pass
                            driver = _make_driver()
                            push_to_neo4j(result.get("triples", []), result.get("entities", []), chunk["chunk_id"], driver)
                        else:
                            raise

                    embedding = get_embedding(chunk["text"])

                    try:
                        push_to_qdrant(chunk, embedding, qdrant)
                    except Exception as e:
                        if "timed out" in str(e).lower() or "connect" in str(e).lower():
                            print(f"  chunk {ci}: Qdrant reconnecting...", flush=True)
                            qdrant = _make_qdrant()
                            push_to_qdrant(chunk, embedding, qdrant)
                        else:
                            raise

                    time.sleep(1)

                except Exception as e:
                    errors += 1
                    print(f"  chunk {ci} SKIPPED: {e}", flush=True)
                    time.sleep(2)
                    continue

        finally:
            try:
                driver.close()
            except Exception:
                pass

        _save_checkpoint(doc["doc_id"])
        print(f"  -> done ({errors} chunk errors)", flush=True)

    print("Indexing complete.", flush=True)
