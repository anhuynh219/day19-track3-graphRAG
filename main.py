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
        model = genai.GenerativeModel("gemini-2.5-flash-lite")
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
