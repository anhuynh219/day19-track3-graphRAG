from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(data_dir: str) -> list[dict]:
    docs = []
    for path in sorted(Path(data_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs.append({"doc_id": path.stem, "text": text})
    return docs


def chunk_document(doc: dict, chunk_size: int = 800, overlap: int = 100) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    chunks = splitter.split_text(doc["text"])
    return [
        {
            "chunk_id": f"{doc['doc_id']}_chunk_{i}",
            "doc_id": doc["doc_id"],
            "text": chunk,
        }
        for i, chunk in enumerate(chunks)
    ]
