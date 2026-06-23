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
