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
    model = genai.GenerativeModel("gemini-2.5-flash-lite")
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
