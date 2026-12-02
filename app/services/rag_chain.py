from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import settings
from app.core.prompts import RAG_PROMPT
from app.services.vectorstore import get_vectorstore


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required to generate answers.")
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )


def build_answer_chain():
    """Build the prompt -> Gemini -> text pipeline."""
    return RAG_PROMPT | get_llm() | StrOutputParser()


def answer_question(question: str) -> tuple[str, list[Document]]:
    """Retrieve relevant chunks and generate an answer grounded in them."""
    vectorstore = get_vectorstore()

    # Avoid querying an empty Chroma collection, which may raise a database error.
    if not vectorstore.get(limit=1).get("ids"):
        return (
            "No documents have been indexed yet. Upload a PDF or TXT document "
            "or run python ingest.py, then try again.",
            [],
        )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": settings.retrieval_k}
    )
    source_documents = retriever.invoke(question)

    if not source_documents:
        return (
            "I could not find relevant information in the indexed documents. "
            "Try rephrasing your question or indexing more relevant documents.",
            [],
        )

    context = "\n\n".join(
        f"[Source {index}] {document.page_content}"
        for index, document in enumerate(source_documents, start=1)
    )
    answer = build_answer_chain().invoke(
        {"context": context, "question": question}
    )
    return answer, source_documents
