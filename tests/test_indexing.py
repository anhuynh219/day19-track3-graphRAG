import hashlib
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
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
