import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from app.core.config import settings
from app.services.rag_chain import answer_question
from ingest import ingest_path


logger = logging.getLogger(__name__)
router = APIRouter()
UPLOAD_DIR = Path(settings.upload_dir)
ALLOWED_EXTENSIONS = {".pdf", ".txt"}


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class SourceReference(BaseModel):
    filename: str
    page: int | None = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceReference]


class IngestResponse(BaseModel):
    filename: str
    documents_processed: int
    chunks_indexed: int


def format_sources(documents: list[Document]) -> list[SourceReference]:
    """Format retrieved chunks as readable, page-aware source references."""
    references: list[SourceReference] = []
    seen: set[tuple[str, int | None]] = set()

    for document in documents:
        metadata = document.metadata or {}
        filename = metadata.get("file_name") or Path(
            str(metadata.get("source", "unknown"))
        ).name
        raw_page = metadata.get("page")
        page = raw_page + 1 if isinstance(raw_page, int) else None
        key = (filename, page)
        if key in seen:
            continue
        seen.add(key)

        snippet = " ".join(document.page_content.split())[:400]
        if len(document.page_content) > 400:
            snippet += "..."
        references.append(
            SourceReference(filename=filename, page=page, snippet=snippet)
        )

    return references


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    try:
        answer, source_documents = answer_question(question)
        return QueryResponse(
            answer=answer,
            sources=format_sources(source_documents),
        )
    except Exception as exc:
        logger.exception("RAG query failed")
        raise HTTPException(
            status_code=500,
            detail="The question could not be processed. Check the API logs.",
        ) from exc


@router.post("/documents", response_model=IngestResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)):
    """Upload and index one PDF or TXT document."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required.")

    safe_filename = Path(file.filename.replace("\\", "/")).name
    extension = Path(safe_filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a PDF or TXT file.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    contents = await file.read(max_bytes + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_size_mb} MB upload limit.",
        )

    destination_dir = UPLOAD_DIR / uuid4().hex
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination_path = destination_dir / safe_filename

    try:
        destination_path.write_bytes(contents)
        result = ingest_path(destination_path)
        if result["chunk_count"] == 0:
            raise ValueError("The document did not contain indexable text.")
        return IngestResponse(
            filename=safe_filename,
            documents_processed=result["document_count"],
            chunks_indexed=result["chunk_count"],
        )
    except Exception as exc:
        destination_path.unlink(missing_ok=True)
        try:
            destination_dir.rmdir()
        except OSError:
            pass
        logger.exception("Document upload or ingestion failed")
        raise HTTPException(
            status_code=422,
            detail=(
                "The file could not be read or indexed. Check that it is a "
                "valid PDF or UTF-8 text file."
            ),
        ) from exc
    finally:
        await file.close()
