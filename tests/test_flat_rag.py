from unittest.mock import MagicMock, patch
from flat_rag import search_qdrant, query_flatrag


def test_search_qdrant_returns_chunk_texts(mocker):
    mock_qdrant = MagicMock()
    hit1 = MagicMock()
    hit1.payload = {"text": "Tesla sells EVs"}
    hit2 = MagicMock()
    hit2.payload = {"text": "EV market grows 7.3%"}
    mock_response = MagicMock()
    mock_response.points = [hit1, hit2]
    mock_qdrant.query_points.return_value = mock_response
    mocker.patch("flat_rag.config.QDRANT_COLLECTION", "ev_corpus")

    texts = search_qdrant([0.1] * 768, mock_qdrant)

    assert texts == ["Tesla sells EVs", "EV market grows 7.3%"]
    mock_qdrant.query_points.assert_called_once()


def test_query_flatrag_returns_required_keys(mocker):
    mock_model = MagicMock()
    mock_qdrant = MagicMock()

    mocker.patch("flat_rag.get_query_embedding", return_value=[0.1] * 768)
    mocker.patch("flat_rag.config.QDRANT_COLLECTION", "ev_corpus")

    hit = MagicMock()
    hit.payload = {"text": "Tesla Q1 2024 market share 51.3%"}
    mock_response = MagicMock()
    mock_response.points = [hit]
    mock_qdrant.query_points.return_value = mock_response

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
