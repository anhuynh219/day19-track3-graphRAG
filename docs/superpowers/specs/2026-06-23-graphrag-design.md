# GraphRAG Lab Design — Tech Company / EV Corpus

**Date:** 2026-06-23
**Lab:** DAY 19 — Xây dựng hệ thống GraphRAG với Tech Company Corpus
**Stack:** Gemini 2.0 Flash Lite · Neo4j Aura (cloud) · Qdrant Cloud · LangChain

---

## 1. Mục tiêu

Xây dựng pipeline GraphRAG hoàn chỉnh trên 70 tài liệu về ngành xe điện (EV), so sánh với Flat RAG trên 20 câu hỏi benchmark. Toàn bộ lưu trữ trên cloud, không phụ thuộc tài nguyên local nặng.

---

## 2. Dataset

- **Nguồn:** `data/extracted/dataset/doc_1.txt` → `doc_70.txt`
- **Nội dung:** Bài báo về EV market, tech companies (Tesla, Ford, BMW, Rivian, v.v.)
- **Quy mô:** 70 files, tổng ~2.5MB text

---

## 3. Architecture

```
data/extracted/dataset/*.txt (70 files)
         │
         ▼
┌─────────────────────────────┐
│  1. Indexing Pipeline       │
│  - Chunk (800 tok, ov 100)  │
│  - Gemini Flash Lite:       │
│    extract entities+triples │
└────────┬────────────────────┘
         │
    ┌────┴─────────────────┐
    │                      │
    ▼                      ▼
┌──────────────┐    ┌──────────────────┐
│  Neo4j Aura  │    │  Qdrant Cloud    │
│  (graph DB)  │    │  (vector DB)     │
│  nodes+rels  │    │  chunk embeddings│
└──────┬───────┘    └────────┬─────────┘
       │                     │
       ▼                     ▼
┌───────────────────────────────────────┐
│  2. Query Pipeline                    │
│  GraphRAG: entity → Neo4j 2-hop BFS  │
│            → textualize → Gemini LLM │
│  FlatRAG:  embed → Qdrant top-5      │
│            → Gemini LLM              │
└────────────────────┬──────────────────┘
                     ▼
┌───────────────────────────────────────┐
│  3. Evaluation: 20 questions          │
│  Export: results.csv                  │
└───────────────────────────────────────┘
```

---

## 4. Models & Cost

| Task | Model | Giá ước tính |
|---|---|---|
| Entity extraction | `gemini-2.0-flash-lite` | ~$0.075/1M input tok |
| QA answering | `gemini-2.0-flash-lite` | ~$0.075/1M input tok |
| Embedding | `text-embedding-004` | Miễn phí (trong quota) |

**Ước tính tổng chi phí indexing 70 files:** ~$0.02–0.05

---

## 5. Cấu trúc file

```
graphrag/
├── config.py        # env vars loader
├── indexing.py      # load → chunk → extract triples → push Neo4j + Qdrant
├── graph_rag.py     # GraphRAG query (Neo4j 2-hop Cypher)
├── flat_rag.py      # FlatRAG query (Qdrant similarity search)
├── evaluation.py    # 20 benchmark questions + export results.csv
└── main.py          # CLI: python main.py [index|query|evaluate]
```

---

## 6. Chi tiết từng module

### 6.1 config.py

Load từ environment variables hoặc `.env` file:
- `GEMINI_API_KEY`
- `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`
- `QDRANT_URL`, `QDRANT_API_KEY`
- `QDRANT_COLLECTION` (default: `ev_corpus`)

### 6.2 indexing.py

**Input:** thư mục `data/extracted/dataset/`

**Bước:**
1. Đọc tất cả `.txt` files
2. Chunk bằng LangChain `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=100 tokens)
3. Với mỗi chunk, gọi Gemini Flash Lite với prompt trích xuất JSON:
   ```json
   {
     "entities": [{"name": "...", "type": "COMPANY|PERSON|PRODUCT|LOCATION|TECHNOLOGY|EVENT|METRIC"}],
     "triples": [{"subject": "...", "relation": "...", "object": "..."}]
   }
   ```
4. Normalize entity names (lowercase + strip whitespace) để dedup
5. Push Neo4j: `MERGE (a:Entity {name:$s})-[:RELATION {type:$r, chunk_id:$c}]->(b:Entity {name:$o})`
6. Push Qdrant: embed chunk text → upsert với payload `{doc_id, chunk_id, text, title}`

**Rate limiting:** delay 1s giữa các Gemini calls để tránh quota 429.

### 6.3 graph_rag.py

```
query_graphrag(question: str) -> dict
  1. Gemini: trích entity chính từ question
  2. Neo4j Cypher 2-hop BFS:
     MATCH (n {name: $entity})-[r1]-(m)-[r2]-(k)
     RETURN n, r1, m, r2, k LIMIT 50
  3. Textualize: chuyển graph subgraph → đoạn văn
  4. Gemini: trả lời dựa trên context
  return {answer, tokens_used, latency_ms}
```

### 6.4 flat_rag.py

```
query_flatrag(question: str) -> dict
  1. Embed question bằng text-embedding-004
  2. Qdrant search top-5 chunks
  3. Ghép chunk texts thành context
  4. Gemini: trả lời dựa trên context
  return {answer, tokens_used, latency_ms}
```

### 6.5 evaluation.py

- 20 câu hỏi benchmark được hardcode, thiết kế để test multi-hop reasoning:
  - 10 câu đơn giản (cả hai hệ thống nên trả lời đúng)
  - 10 câu phức tạp (cần multi-hop: Flat RAG dễ ảo giác)
- Chạy cả hai pipelines cho từng câu
- Export `results.csv` với columns: `question`, `graphrag_answer`, `flatrag_answer`, `graphrag_tokens`, `flatrag_tokens`, `graphrag_time_ms`, `flatrag_time_ms`

### 6.6 main.py

CLI với 3 lệnh:
```bash
python main.py index       # chạy indexing pipeline
python main.py query "..."  # test một câu hỏi (cả GraphRAG + FlatRAG)
python main.py evaluate    # chạy 20 câu benchmark + export CSV
```

---

## 7. Dependencies

```
langchain-google-genai
langchain-neo4j
langchain-qdrant
qdrant-client
neo4j
google-generativeai
python-dotenv
```

Quản lý bằng `uv`.

---

## 8. Deliverables

1. Code: `graphrag/` directory với các file `.py`
2. Ảnh chụp màn hình Neo4j Browser (graph visualization)
3. File `results.csv` — bảng so sánh 20 câu hỏi
4. Phân tích token usage + latency từ CSV

---

## 9. Ràng buộc

- Không dùng bất kỳ local vector store hay local graph DB nào
- Model phải là loại rẻ nhất có thể (`gemini-2.0-flash-lite`)
- Phải xử lý toàn bộ 70 files
- Output dạng `.py` scripts (không phải notebook)
