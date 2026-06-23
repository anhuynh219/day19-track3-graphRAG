# GraphRAG Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete GraphRAG pipeline over 70 EV-sector documents, comparing it against Flat RAG on 20 benchmark questions using Cloud Neo4j, Qdrant Cloud, and Gemini 2.0 Flash Lite.

**Architecture:** Documents are chunked → Gemini extracts entity/relation triples → triples are pushed to Cloud Neo4j and chunk embeddings to Qdrant Cloud. At query time, GraphRAG does 2-hop Neo4j traversal; Flat RAG does Qdrant similarity search. Both feed Gemini for final answers. A CLI ties all three modes together.

**Tech Stack:** `google-generativeai`, `neo4j` driver, `qdrant-client`, `langchain` (text splitter only), `python-dotenv`, `pytest`, `pytest-mock` — managed with `uv`.

## Global Constraints

- All storage is cloud-only: Neo4j Aura + Qdrant Cloud (no local DB)
- LLM: `gemini-2.0-flash-lite` for all generation tasks
- Embedding: `models/text-embedding-004` via `google-generativeai`
- Dataset: `data/extracted/dataset/doc_1.txt` through `doc_70.txt`
- Output: Python `.py` scripts, not notebooks
- Rate-limit guard: `time.sleep(1)` between each Gemini generation call
- Working directory for all commands: `d:\Vinuni\Lab\day19-track3-graphRAG`

---

## File Map

| File | Responsibility |
|---|---|
| `pyproject.toml` | uv project config + all dependencies |
| `.env.example` | Template for required env vars |
| `config.py` | Load env vars, single source of truth |
| `indexing.py` | Load docs → chunk → extract triples → push Neo4j + Qdrant |
| `graph_rag.py` | 2-hop Neo4j BFS query → textualize → Gemini answer |
| `flat_rag.py` | Qdrant similarity search → Gemini answer |
| `evaluation.py` | 20 benchmark questions → results.csv |
| `main.py` | CLI entry: `index` / `query` / `evaluate` |
| `tests/test_indexing.py` | Unit tests for indexing functions |
| `tests/test_graph_rag.py` | Unit tests for GraphRAG pipeline |
| `tests/test_flat_rag.py` | Unit tests for FlatRAG pipeline |
| `tests/test_evaluation.py` | Unit test for CSV export |

---

## Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `config.py`

**Interfaces:**
- Produces: `config.GEMINI_API_KEY`, `config.NEO4J_URI`, `config.NEO4J_USERNAME`, `config.NEO4J_PASSWORD`, `config.QDRANT_URL`, `config.QDRANT_API_KEY`, `config.QDRANT_COLLECTION` — all `str`, loaded from env

- [ ] **Step 1: Create pyproject.toml**

```toml
[project]
name = "graphrag-lab"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "google-generativeai>=0.8.0",
    "neo4j>=5.0.0",
    "qdrant-client>=1.9.0",
    "langchain>=0.3.0",
    "python-dotenv>=1.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-mock>=3.14.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- [ ] **Step 2: Create .env.example**

```env
GEMINI_API_KEY=your-gemini-api-key
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-neo4j-password
QDRANT_URL=https://xxxxxxxx.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key
QDRANT_COLLECTION=ev_corpus
```

- [ ] **Step 3: Create .env from .env.example and fill in real credentials**

Copy `.env.example` to `.env` and set all real values. Never commit `.env`.

- [ ] **Step 4: Create config.py**

```python
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY: str = os.environ["GEMINI_API_KEY"]
NEO4J_URI: str = os.environ["NEO4J_URI"]
NEO4J_USERNAME: str = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD: str = os.environ["NEO4J_PASSWORD"]
QDRANT_URL: str = os.environ["QDRANT_URL"]
QDRANT_API_KEY: str = os.environ["QDRANT_API_KEY"]
QDRANT_COLLECTION: str = os.environ.get("QDRANT_COLLECTION", "ev_corpus")
```

- [ ] **Step 5: Install dependencies and verify**

```bash
uv sync --extra dev
uv run python -c "import google.generativeai, neo4j, qdrant_client, langchain; print('OK')"
```

Expected output: `OK`

- [ ] **Step 6: Commit**

```bash
git init
git add pyproject.toml .env.example config.py
git commit -m "feat: project setup with config and dependencies"
```

---

## Task 2: Document Loading & Chunking

**Files:**
- Create: `indexing.py` (partial — load + chunk only)
- Create: `tests/test_indexing.py` (partial)

**Interfaces:**
- Consumes: `data/extracted/dataset/*.txt` files on disk
- Produces:
  - `load_documents(data_dir: str) -> list[dict]` — each dict: `{doc_id: str, text: str}`
  - `chunk_document(doc: dict, chunk_size: int = 800, overlap: int = 100) -> list[dict]` — each dict: `{chunk_id: str, doc_id: str, text: str}`

- [ ] **Step 1: Write failing tests**

Create `tests/test_indexing.py`:

```python
import pytest
from pathlib import Path
from indexing import load_documents, chunk_document


def test_load_documents_returns_list(tmp_path):
    (tmp_path / "doc_1.txt").write_text("Tesla sells electric vehicles.", encoding="utf-8")
    (tmp_path / "doc_2.txt").write_text("Ford competes in EV market.", encoding="utf-8")
    docs = load_documents(str(tmp_path))
    assert len(docs) == 2
    assert all("doc_id" in d and "text" in d for d in docs)


def test_load_documents_reads_text(tmp_path):
    (tmp_path / "doc_1.txt").write_text("Hello world.", encoding="utf-8")
    docs = load_documents(str(tmp_path))
    assert docs[0]["text"] == "Hello world."


def test_chunk_document_splits_long_text():
    doc = {"doc_id": "test", "text": "word " * 1000}
    chunks = chunk_document(doc)
    assert len(chunks) > 1
    assert all(c["doc_id"] == "test" for c in chunks)
    assert all("chunk_id" in c for c in chunks)


def test_chunk_document_short_text_stays_single():
    doc = {"doc_id": "test", "text": "Short text about Tesla."}
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "test_chunk_0"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_indexing.py -v
```

Expected: `ImportError` or `ModuleNotFoundError` (indexing.py doesn't exist yet)

- [ ] **Step 3: Create indexing.py with load + chunk**

```python
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter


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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_indexing.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add indexing.py tests/test_indexing.py
git commit -m "feat: document loading and chunking"
```

---

## Task 3: Entity Extraction + Indexing Pipeline

**Files:**
- Modify: `indexing.py` (add extraction, Neo4j push, Qdrant push, `run_indexing`)
- Modify: `tests/test_indexing.py` (add extraction + push tests)

**Interfaces:**
- Consumes: `config.*` for credentials
- Produces:
  - `extract_triples(chunk_text: str, model) -> dict` — returns `{"entities": [...], "triples": [...]}`
  - `push_to_neo4j(triples: list[dict], entities: list[dict], chunk_id: str, driver) -> None`
  - `get_embedding(text: str) -> list[float]` — 768-dim vector
  - `push_to_qdrant(chunk: dict, embedding: list[float], qdrant) -> None`
  - `ensure_qdrant_collection(qdrant, vector_size: int = 768) -> None`
  - `run_indexing(data_dir: str = "data/extracted/dataset") -> None`

- [ ] **Step 1: Write failing tests — append to tests/test_indexing.py**

```python
import hashlib
from unittest.mock import MagicMock, patch


def test_extract_triples_parses_valid_json():
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.text = (
        '{"entities": [{"name": "Tesla", "type": "COMPANY"}], '
        '"triples": [{"subject": "Tesla", "relation": "FOUNDED_BY", "object": "Elon Musk"}]}'
    )
    mock_model.generate_content.return_value = mock_response

    from indexing import extract_triples
    result = extract_triples("Tesla was founded by Elon Musk.", mock_model)

    assert result["entities"][0]["name"] == "Tesla"
    assert result["triples"][0]["relation"] == "FOUNDED_BY"


def test_extract_triples_handles_invalid_json():
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "not json at all"
    mock_model.generate_content.return_value = mock_response

    from indexing import extract_triples
    result = extract_triples("some text", mock_model)

    assert result == {"entities": [], "triples": []}


def test_extract_triples_strips_markdown_codeblock():
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '```json\n{"entities": [], "triples": []}\n```'
    mock_model.generate_content.return_value = mock_response

    from indexing import extract_triples
    result = extract_triples("some text", mock_model)

    assert result == {"entities": [], "triples": []}


def test_push_to_neo4j_calls_merge():
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

    triples = [{"subject": "Tesla", "relation": "FOUNDED_BY", "object": "Elon Musk"}]
    entities = [{"name": "Tesla", "type": "COMPANY"}, {"name": "Elon Musk", "type": "PERSON"}]

    from indexing import push_to_neo4j
    push_to_neo4j(triples, entities, "doc1_chunk_0", mock_driver)

    mock_session.run.assert_called_once()
    cypher = mock_session.run.call_args[0][0]
    assert "MERGE" in cypher


def test_push_to_qdrant_upserts(mocker):
    mock_qdrant = MagicMock()
    mocker.patch("indexing.config.QDRANT_COLLECTION", "ev_corpus")

    chunk = {"chunk_id": "doc1_chunk_0", "doc_id": "doc1", "text": "Tesla EV data"}
    embedding = [0.1] * 768

    from indexing import push_to_qdrant
    push_to_qdrant(chunk, embedding, mock_qdrant)

    mock_qdrant.upsert.assert_called_once()
    call_args = mock_qdrant.upsert.call_args
    assert call_args[1]["collection_name"] == "ev_corpus"
    assert call_args[1]["points"][0].vector == embedding
```

- [ ] **Step 2: Run tests to see them fail**

```bash
uv run pytest tests/test_indexing.py -v -k "extract or push"
```

Expected: `ImportError` — functions not defined yet

- [ ] **Step 3: Add extraction and push functions to indexing.py**

Append to `indexing.py` (after the existing `chunk_document` function):

```python
import json
import hashlib
import time
import google.generativeai as genai
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import config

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
```

- [ ] **Step 4: Run all indexing tests**

```bash
uv run pytest tests/test_indexing.py -v
```

Expected: `9 passed`

- [ ] **Step 5: Commit**

```bash
git add indexing.py tests/test_indexing.py
git commit -m "feat: entity extraction and Neo4j/Qdrant indexing pipeline"
```

---

## Task 4: GraphRAG Query Pipeline

**Files:**
- Create: `graph_rag.py`
- Create: `tests/test_graph_rag.py`

**Interfaces:**
- Consumes: `config.*`, `neo4j.GraphDatabase`
- Produces:
  - `query_graphrag(question: str, model, driver) -> dict`
    — returns `{answer: str, entity: str, graph_rows: int, tokens_used: int, latency_ms: int}`

- [ ] **Step 1: Write failing tests**

Create `tests/test_graph_rag.py`:

```python
from unittest.mock import MagicMock
from graph_rag import (
    extract_entity_from_question,
    query_neo4j_2hop,
    textualize_graph,
    query_graphrag,
)


def test_extract_entity_from_question():
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.text = " Tesla "
    mock_model.generate_content.return_value = mock_response

    entity = extract_entity_from_question("What is Tesla's EV market share?", mock_model)
    assert entity == "Tesla"


def test_textualize_graph_with_rows():
    rows = [
        {
            "s1": "Tesla",
            "r1": "HAS_MARKET_SHARE",
            "mid": "51.3%",
            "r2": "IN_PERIOD",
            "s2": "Q1 2024",
        }
    ]
    text = textualize_graph(rows, "Tesla")
    assert "Tesla" in text
    assert "HAS_MARKET_SHARE" in text


def test_textualize_graph_empty_returns_no_info():
    text = textualize_graph([], "Tesla")
    assert "No information found" in text


def test_query_neo4j_2hop_returns_list():
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_row = {"s1": "Tesla", "r1": "FOUNDED_BY", "mid": "Elon Musk", "r2": "CEO_OF", "s2": "SpaceX"}
    mock_session.run.return_value = [mock_row]
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

    rows = query_neo4j_2hop("Tesla", mock_driver)
    assert rows == [mock_row]


def test_query_graphrag_returns_required_keys():
    mock_model = MagicMock()
    mock_driver = MagicMock()
    mock_session = MagicMock()

    entity_resp = MagicMock()
    entity_resp.text = "Tesla"
    answer_resp = MagicMock()
    answer_resp.text = "Tesla has 51.3% market share."
    usage = MagicMock()
    usage.prompt_token_count = 100
    usage.candidates_token_count = 50
    answer_resp.usage_metadata = usage
    mock_model.generate_content.side_effect = [entity_resp, answer_resp]

    mock_session.run.return_value = []
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

    result = query_graphrag("What is Tesla's market share?", mock_model, mock_driver)

    assert result["answer"] == "Tesla has 51.3% market share."
    assert result["entity"] == "Tesla"
    assert result["tokens_used"] == 150
    assert "latency_ms" in result
    assert "graph_rows" in result
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_graph_rag.py -v
```

Expected: `ModuleNotFoundError: No module named 'graph_rag'`

- [ ] **Step 3: Create graph_rag.py**

```python
import time
import google.generativeai as genai
from neo4j import GraphDatabase
import config

ENTITY_PROMPT = """From this question, extract the single most important entity name (company, person, or product).
Return only the entity name — no explanation, no punctuation.
Question: {question}"""

ANSWER_PROMPT = """Answer the question using only the knowledge graph context below.

Context:
{context}

Question: {question}

Be concise. If the context lacks sufficient information, say so explicitly."""


def extract_entity_from_question(question: str, model) -> str:
    response = model.generate_content(ENTITY_PROMPT.format(question=question))
    return response.text.strip().title()


def query_neo4j_2hop(entity: str, driver) -> list[dict]:
    with driver.session() as session:
        result = session.run(
            """
            MATCH (n:Entity {name: $entity})-[r1]-(m:Entity)-[r2]-(k:Entity)
            RETURN n.name AS s1, r1.type AS r1, m.name AS mid, r2.type AS r2, k.name AS s2
            LIMIT 50
            """,
            entity=entity,
        )
        return [dict(row) for row in result]


def textualize_graph(rows: list[dict], entity: str) -> str:
    if not rows:
        return f"No information found for '{entity}' in the knowledge graph."
    lines = [f"Knowledge graph facts about '{entity}':"]
    for row in rows:
        lines.append(
            f"- {row['s1']} --[{row['r1']}]--> {row['mid']} --[{row['r2']}]--> {row['s2']}"
        )
    return "\n".join(lines)


def query_graphrag(question: str, model, driver) -> dict:
    start = time.time()
    entity = extract_entity_from_question(question, model)
    rows = query_neo4j_2hop(entity, driver)
    context = textualize_graph(rows, entity)
    response = model.generate_content(ANSWER_PROMPT.format(context=context, question=question))
    latency_ms = int((time.time() - start) * 1000)
    usage = response.usage_metadata
    tokens = (usage.prompt_token_count or 0) + (usage.candidates_token_count or 0)
    return {
        "answer": response.text.strip(),
        "entity": entity,
        "graph_rows": len(rows),
        "tokens_used": tokens,
        "latency_ms": latency_ms,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_graph_rag.py -v
```

Expected: `5 passed`

- [ ] **Step 5: Commit**

```bash
git add graph_rag.py tests/test_graph_rag.py
git commit -m "feat: GraphRAG 2-hop query pipeline"
```

---

## Task 5: Flat RAG Query Pipeline

**Files:**
- Create: `flat_rag.py`
- Create: `tests/test_flat_rag.py`

**Interfaces:**
- Consumes: `config.*`, `qdrant_client.QdrantClient`
- Produces:
  - `query_flatrag(question: str, model, qdrant) -> dict`
    — returns `{answer: str, chunks_retrieved: int, tokens_used: int, latency_ms: int}`

- [ ] **Step 1: Write failing tests**

Create `tests/test_flat_rag.py`:

```python
from unittest.mock import MagicMock, patch
from flat_rag import search_qdrant, query_flatrag


def test_search_qdrant_returns_chunk_texts(mocker):
    mock_qdrant = MagicMock()
    hit1 = MagicMock()
    hit1.payload = {"text": "Tesla sells EVs"}
    hit2 = MagicMock()
    hit2.payload = {"text": "EV market grows 7.3%"}
    mock_qdrant.search.return_value = [hit1, hit2]
    mocker.patch("flat_rag.config.QDRANT_COLLECTION", "ev_corpus")

    texts = search_qdrant([0.1] * 768, mock_qdrant)

    assert texts == ["Tesla sells EVs", "EV market grows 7.3%"]
    mock_qdrant.search.assert_called_once()


def test_query_flatrag_returns_required_keys(mocker):
    mock_model = MagicMock()
    mock_qdrant = MagicMock()

    mocker.patch("flat_rag.get_query_embedding", return_value=[0.1] * 768)
    mocker.patch("flat_rag.config.QDRANT_COLLECTION", "ev_corpus")

    hit = MagicMock()
    hit.payload = {"text": "Tesla Q1 2024 market share 51.3%"}
    mock_qdrant.search.return_value = [hit]

    answer_response = MagicMock()
    answer_response.text = "Tesla had 51.3% EV market share."
    usage = MagicMock()
    usage.prompt_token_count = 80
    usage.candidates_token_count = 40
    answer_response.usage_metadata = usage
    mock_model.generate_content.return_value = answer_response

    result = query_flatrag("What is Tesla's EV market share?", mock_model, mock_qdrant)

    assert result["answer"] == "Tesla had 51.3% EV market share."
    assert result["tokens_used"] == 120
    assert result["chunks_retrieved"] == 1
    assert "latency_ms" in result
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_flat_rag.py -v
```

Expected: `ModuleNotFoundError: No module named 'flat_rag'`

- [ ] **Step 3: Create flat_rag.py**

```python
import time
import google.generativeai as genai
from qdrant_client import QdrantClient
import config

ANSWER_PROMPT = """Answer the question using only the provided document excerpts below.

Context:
{context}

Question: {question}

Be concise. If the context lacks sufficient information, say so explicitly."""


def get_query_embedding(question: str) -> list[float]:
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=question,
        task_type="retrieval_query",
    )
    return result["embedding"]


def search_qdrant(embedding: list[float], qdrant: QdrantClient, top_k: int = 5) -> list[str]:
    hits = qdrant.search(
        collection_name=config.QDRANT_COLLECTION,
        query_vector=embedding,
        limit=top_k,
    )
    return [hit.payload["text"] for hit in hits]


def query_flatrag(question: str, model, qdrant: QdrantClient) -> dict:
    start = time.time()
    embedding = get_query_embedding(question)
    chunks = search_qdrant(embedding, qdrant)
    context = "\n\n---\n\n".join(chunks)
    response = model.generate_content(ANSWER_PROMPT.format(context=context, question=question))
    latency_ms = int((time.time() - start) * 1000)
    usage = response.usage_metadata
    tokens = (usage.prompt_token_count or 0) + (usage.candidates_token_count or 0)
    return {
        "answer": response.text.strip(),
        "chunks_retrieved": len(chunks),
        "tokens_used": tokens,
        "latency_ms": latency_ms,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_flat_rag.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add flat_rag.py tests/test_flat_rag.py
git commit -m "feat: Flat RAG Qdrant query pipeline"
```

---

## Task 6: Evaluation + CLI

**Files:**
- Create: `evaluation.py`
- Create: `main.py`
- Create: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: `query_graphrag` from `graph_rag.py`, `query_flatrag` from `flat_rag.py`
- Produces:
  - `run_evaluation(output_file: str = "results.csv") -> list[dict]`
  - `results.csv` with columns: `question`, `graphrag_answer`, `flatrag_answer`, `graphrag_tokens`, `flatrag_tokens`, `graphrag_time_ms`, `flatrag_time_ms`

- [ ] **Step 1: Write failing test**

Create `tests/test_evaluation.py`:

```python
import csv
import os
from unittest.mock import MagicMock, patch


def test_run_evaluation_exports_csv(tmp_path, mocker):
    output_file = str(tmp_path / "test_results.csv")

    graph_result = {
        "answer": "GraphRAG answer",
        "entity": "Tesla",
        "graph_rows": 5,
        "tokens_used": 100,
        "latency_ms": 500,
    }
    flat_result = {
        "answer": "FlatRAG answer",
        "chunks_retrieved": 5,
        "tokens_used": 80,
        "latency_ms": 300,
    }

    mocker.patch("evaluation.query_graphrag", return_value=graph_result)
    mocker.patch("evaluation.query_flatrag", return_value=flat_result)
    mocker.patch("evaluation.genai.configure")
    mocker.patch("evaluation.genai.GenerativeModel", return_value=MagicMock())
    mocker.patch("evaluation.GraphDatabase.driver", return_value=MagicMock())
    mocker.patch("evaluation.QdrantClient", return_value=MagicMock())
    mocker.patch("time.sleep")

    from evaluation import run_evaluation, BENCHMARK_QUESTIONS

    rows = run_evaluation(output_file)

    assert os.path.exists(output_file)
    assert len(rows) == len(BENCHMARK_QUESTIONS)

    with open(output_file, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        csv_rows = list(reader)

    assert len(csv_rows) == len(BENCHMARK_QUESTIONS)
    assert set(csv_rows[0].keys()) == {
        "question",
        "graphrag_answer",
        "flatrag_answer",
        "graphrag_tokens",
        "flatrag_tokens",
        "graphrag_time_ms",
        "flatrag_time_ms",
    }
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_evaluation.py -v
```

Expected: `ModuleNotFoundError: No module named 'evaluation'`

- [ ] **Step 3: Create evaluation.py**

```python
import csv
import time
import google.generativeai as genai
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
import config
from graph_rag import query_graphrag
from flat_rag import query_flatrag

BENCHMARK_QUESTIONS = [
    # Simple — both systems should answer correctly
    "What was Tesla's market share in the US EV market in Q1 2024?",
    "How much did US EV sales grow year-over-year in Q1 2024?",
    "Which EV manufacturer had the highest year-over-year growth in Q1 2024?",
    "What happened to Chevy Bolt production and sales in Q1 2024?",
    "What was the average transaction price for a new EV in Q1 2024?",
    "What percentage of EVs in the US were leased in Q1 2024?",
    "How many more EV models did ZEV-regulation states have vs non-ZEV states?",
    "What was Tesla's average transaction price in Q1 2024?",
    "How many new EVs did Americans buy in Q1 2024?",
    "What EV market share did the top 10 US metropolitan areas average in 2020?",
    # Complex multi-hop — Flat RAG likely to hallucinate
    "Which manufacturers achieved over 50% YoY EV sales growth in Q1 2024, and which of those compete in the luxury segment?",
    "How do ZEV-regulation states compare to non-ZEV states in combined EV market share and model availability?",
    "What is the relationship between public charging infrastructure density and EV uptake rates in top US cities?",
    "How did Tesla's price reductions in Q1 2024 affect its market share and what did competitors do in response?",
    "What policy combination led the top 10 cities to achieve 10% EV market share, and which cities achieved this?",
    "How do Inflation Reduction Act leasing incentives connect to the growth in US EV leasing rates in 2024?",
    "What manufacturing challenges did EV companies face and how did they affect Q1 2024 deliveries?",
    "How does workplace charging availability correlate with EV adoption rates across US metropolitan areas?",
    "What is the relationship between consumer incentive amounts and EV uptake in the top 11 US markets?",
    "Compare the Q1 2024 growth strategies of legacy luxury EV entrants (Cadillac, BMW, Mercedes) versus EV-native companies (Tesla, Rivian).",
]


def run_evaluation(output_file: str = "results.csv") -> list[dict]:
    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.0-flash-lite")
    driver = GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
    )
    qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)

    rows = []
    for i, question in enumerate(BENCHMARK_QUESTIONS):
        print(f"[{i + 1}/{len(BENCHMARK_QUESTIONS)}] {question[:70]}...")
        graph_result = query_graphrag(question, model, driver)
        time.sleep(1)
        flat_result = query_flatrag(question, model, qdrant)
        time.sleep(1)
        rows.append(
            {
                "question": question,
                "graphrag_answer": graph_result["answer"],
                "flatrag_answer": flat_result["answer"],
                "graphrag_tokens": graph_result["tokens_used"],
                "flatrag_tokens": flat_result["tokens_used"],
                "graphrag_time_ms": graph_result["latency_ms"],
                "flatrag_time_ms": flat_result["latency_ms"],
            }
        )

    driver.close()

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    total_g = sum(r["graphrag_tokens"] for r in rows)
    total_f = sum(r["flatrag_tokens"] for r in rows)
    print(f"\nResults saved to {output_file}")
    print(f"Total GraphRAG tokens: {total_g} | Total FlatRAG tokens: {total_f}")
    return rows
```

- [ ] **Step 4: Create main.py**

```python
import sys
import google.generativeai as genai
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
import config


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python main.py [index | query '<question>' | evaluate]")
        sys.exit(1)

    command = sys.argv[1]

    if command == "index":
        from indexing import run_indexing
        run_indexing()

    elif command == "query":
        if len(sys.argv) < 3:
            print("Usage: python main.py query '<question>'")
            sys.exit(1)
        question = sys.argv[2]
        genai.configure(api_key=config.GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-2.0-flash-lite")
        driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
        )
        qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)

        from graph_rag import query_graphrag
        from flat_rag import query_flatrag

        print("\n=== GraphRAG ===")
        gr = query_graphrag(question, model, driver)
        print(f"Answer : {gr['answer']}")
        print(f"Tokens : {gr['tokens_used']} | Latency: {gr['latency_ms']}ms | Graph rows: {gr['graph_rows']}")

        print("\n=== Flat RAG ===")
        fr = query_flatrag(question, model, qdrant)
        print(f"Answer : {fr['answer']}")
        print(f"Tokens : {fr['tokens_used']} | Latency: {fr['latency_ms']}ms | Chunks: {fr['chunks_retrieved']}")

        driver.close()

    elif command == "evaluate":
        from evaluation import run_evaluation
        run_evaluation()

    else:
        print(f"Unknown command: '{command}'")
        print("Valid commands: index, query, evaluate")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run evaluation test**

```bash
uv run pytest tests/test_evaluation.py -v
```

Expected: `1 passed`

- [ ] **Step 6: Run all tests**

```bash
uv run pytest tests/ -v
```

Expected: `17 passed`

- [ ] **Step 7: Commit**

```bash
git add evaluation.py main.py tests/test_evaluation.py
git commit -m "feat: evaluation pipeline and CLI"
```

---

## Task 7: End-to-End Run

**No new files — this is a smoke-test and data collection task.**

- [ ] **Step 1: Run the indexing pipeline**

```bash
uv run python main.py index
```

Expected output (will take ~30–60 min for 70 files due to `sleep(1)` per chunk):
```
Loaded 70 documents
[1/70] doc_1: 3 chunks
[2/70] doc_2: 4 chunks
...
Indexing complete.
```

- [ ] **Step 2: Spot-check Neo4j graph**

Log into Neo4j Aura Browser at `https://console.neo4j.io` and run:

```cypher
MATCH (n:Entity)-[r]->(m:Entity) RETURN n, r, m LIMIT 100
```

Expected: Graph visualization showing entity nodes connected by relationship edges. Take a screenshot for the lab report.

- [ ] **Step 3: Spot-check Qdrant collection**

Log into Qdrant Cloud console and verify the `ev_corpus` collection exists with vectors.

- [ ] **Step 4: Test a single query**

```bash
uv run python main.py query "What was Tesla's EV market share in Q1 2024?"
```

Expected: Both GraphRAG and FlatRAG print an answer referencing 51.3%.

- [ ] **Step 5: Run the full evaluation**

```bash
uv run python main.py evaluate
```

Expected: `results.csv` created with 20 rows.

- [ ] **Step 6: Final commit**

```bash
git add results.csv
git commit -m "feat: complete GraphRAG lab — results.csv added"
```

---

## Self-Review Checklist

- [x] **Spec coverage:** All 4 lab steps covered (Indexing ✓, Construction ✓, Querying ✓, Evaluation ✓). Deliverables: code ✓, Neo4j screenshot step ✓, results.csv ✓, token analysis via CSV ✓.
- [x] **No placeholders:** All steps contain actual code or exact commands.
- [x] **Type consistency:** `query_graphrag` / `query_flatrag` signatures used identically in `evaluation.py`. `chunk_document` returns `list[dict]` used correctly in `indexing.py` and tests. `get_embedding` called without arguments in `push_to_qdrant` context — confirmed it's a module-level function taking only `text`.
- [x] **No TBD/TODO:** All 20 benchmark questions are written out in full. All Cypher queries are complete.
