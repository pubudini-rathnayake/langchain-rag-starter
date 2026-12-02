from fastapi.testclient import TestClient
from langchain_core.documents import Document

import app.api.routes as routes
from main import app


client = TestClient(app)


def test_query_returns_page_aware_sources(monkeypatch):
    document = Document(
        page_content="RAG combines retrieval with generation.",
        metadata={
            "source": "data/lecture.pdf",
            "file_name": "lecture.pdf",
            "page": 0,
        },
    )
    monkeypatch.setattr(
        routes,
        "answer_question",
        lambda question: ("RAG uses retrieved context.", [document]),
    )
    response = client.post("/api/v1/query", json={"question": "What is RAG?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "RAG uses retrieved context."
    assert payload["sources"][0]["filename"] == "lecture.pdf"
    assert payload["sources"][0]["page"] == 1


def test_source_order_is_preserved_for_citations():
    documents = [
        Document(
            page_content="First matching passage",
            metadata={"file_name": "lecture.pdf", "page": 0},
        ),
        Document(
            page_content="Second matching passage from the same page",
            metadata={"file_name": "lecture.pdf", "page": 0},
        ),
    ]

    sources = routes.format_sources(documents)

    assert len(sources) == 2
    assert sources[0].snippet == "First matching passage"
    assert sources[1].snippet == "Second matching passage from the same page"


def test_query_rejects_blank_question():
    response = client.post("/api/v1/query", json={"question": "   "})
    assert response.status_code == 422


def test_upload_indexes_supported_file(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        routes,
        "ingest_path",
        lambda path: {"document_count": 1, "chunk_count": 3},
    )
    response = client.post(
        "/api/v1/documents",
        files={"file": ("lecture.txt", b"Some useful content.", "text/plain")},
    )

    assert response.status_code == 201
    assert response.json()["filename"] == "lecture.txt"
    assert response.json()["chunks_indexed"] == 3
    assert list(tmp_path.rglob("lecture.txt"))


def test_upload_rejects_unsupported_file_type():
    response = client.post(
        "/api/v1/documents",
        files={"file": ("image.png", b"not a document", "image/png")},
    )
    assert response.status_code == 415
