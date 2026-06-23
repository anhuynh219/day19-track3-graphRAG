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
