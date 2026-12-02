from fastapi import FastAPI

from app.api.routes import router


app = FastAPI(
    title="LangChain RAG Starter",
    description=(
        "A document question-answering API using LangChain, ChromaDB, "
        "and Google Gemini."
    ),
    version="0.2.0",
)

app.include_router(router, prefix="/api/v1")


@app.get("/", tags=["Health"])
def root():
    return {
        "message": "RAG API is running.",
        "docs": "/docs",
        "query_endpoint": "/api/v1/query",
        "upload_endpoint": "/api/v1/documents",
    }
