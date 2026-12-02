from langchain_core.documents import Document

import ingest


def test_split_documents_preserves_source_metadata():
    original = Document(
        page_content="Machine learning " * 100,
        metadata={"source": "lecture.pdf", "file_name": "lecture.pdf", "page": 2},
    )
    chunks = ingest.split_documents(
        [original],
        chunk_size=250,
        chunk_overlap=25,
    )
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "lecture.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 2 for chunk in chunks)
    assert all("start_index" in chunk.metadata for chunk in chunks)


def test_document_ids_are_deterministic():
    chunks = [
        Document(
            page_content="A useful passage",
            metadata={"source": "notes.txt", "start_index": 0},
        )
    ]
    assert ingest.create_document_ids(chunks) == ingest.create_document_ids(chunks)
    assert len(ingest.create_document_ids(chunks)[0]) == 64


def test_ingest_path_indexes_text_file(tmp_path, monkeypatch):
    text_file = tmp_path / "notes.txt"
    text_file.write_text(
        "Retrieval augmented generation uses retrieved context.",
        encoding="utf-8",
    )
    captured = {}

    class FakeVectorStore:
        def add_documents(self, documents, ids):
            captured["documents"] = documents
            captured["ids"] = ids

    monkeypatch.setattr(ingest, "get_vectorstore", lambda: FakeVectorStore())
    result = ingest.ingest_path(text_file)

    assert result["document_count"] == 1
    assert result["chunk_count"] >= 1
    assert len(captured["ids"]) == result["chunk_count"]
    assert captured["documents"][0].metadata["file_name"] == "notes.txt"
