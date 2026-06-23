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
        model="models/gemini-embedding-001",
        content=question,
        task_type="retrieval_query",
    )
    return result["embedding"]


def search_qdrant(embedding: list[float], qdrant: QdrantClient, top_k: int = 5) -> list[str]:
    response = qdrant.query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=embedding,
        limit=top_k,
    )
    return [point.payload["text"] for point in response.points]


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
