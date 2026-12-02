from langchain_core.prompts import PromptTemplate


RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful document question-answering assistant.
Answer using only the supplied context. If the context does not contain the
answer, say that you do not have enough information.

The context contains labelled source excerpts. Cite relevant labels exactly
as [Source 1], [Source 2], and so on when making factual claims.

Context:
{context}

Question:
{question}

Answer:""",
)
