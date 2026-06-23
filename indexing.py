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
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_document",
    )
    return result["embedding"]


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


def ensure_qdrant_collection(qdrant: QdrantClient, vector_size: int = 768) -> None:
    existing = [c.name for c in qdrant.get_collections().collections]
    if config.QDRANT_COLLECTION not in existing:
        qdrant.create_collection(
            collection_name=config.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def run_indexing(data_dir: str = "data/extracted/dataset") -> None:
    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.0-flash-lite")
    driver = GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
    )
    qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
    ensure_qdrant_collection(qdrant)

    docs = load_documents(data_dir)
    print(f"Loaded {len(docs)} documents")

    for doc_idx, doc in enumerate(docs):
        chunks = chunk_document(doc)
        print(f"[{doc_idx + 1}/{len(docs)}] {doc['doc_id']}: {len(chunks)} chunks")

        for chunk in chunks:
            result = extract_triples(chunk["text"], model)
            push_to_neo4j(
                result.get("triples", []),
                result.get("entities", []),
                chunk["chunk_id"],
                driver,
            )
            embedding = get_embedding(chunk["text"])
            push_to_qdrant(chunk, embedding, qdrant)
            time.sleep(1)

    driver.close()
    print("Indexing complete.")
