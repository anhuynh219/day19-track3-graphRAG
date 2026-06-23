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
