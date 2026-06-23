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
