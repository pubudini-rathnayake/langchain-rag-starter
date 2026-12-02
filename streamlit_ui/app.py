import os

import requests
import streamlit as st


API_URL = os.getenv("RAG_API_URL", "http://localhost:8000/api/v1")

st.set_page_config(page_title="RAG Document Assistant", page_icon="🔎")
st.title("🔎 RAG Document Assistant")
st.caption("Upload documents, then ask questions grounded in their content.")

st.subheader("1. Add a document")
uploaded_file = st.file_uploader(
    "Choose a PDF or TXT file",
    type=["pdf", "txt"],
    help="The maximum upload size is controlled by the API configuration.",
)

if st.button("Upload and index document", disabled=uploaded_file is None):
    with st.spinner("Reading, chunking, and indexing your document..."):
        try:
            response = requests.post(
                f"{API_URL}/documents",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                },
                timeout=180,
            )
            response.raise_for_status()
            result = response.json()
            st.success(
                f"Indexed {result['filename']}: "
                f"{result['documents_processed']} document page(s), "
                f"{result['chunks_indexed']} chunk(s)."
            )
        except requests.RequestException as exc:
            st.error(f"Upload failed: {exc}")
            if getattr(exc, "response", None) is not None:
                st.caption(exc.response.text)

st.divider()
st.subheader("2. Ask a question")
question = st.text_input(
    "Your question",
    placeholder="What are the main concepts explained in the document?",
)

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Searching your documents and generating an answer..."):
        try:
            response = requests.post(
                f"{API_URL}/query",
                json={"question": question},
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
            st.markdown("### Answer")
            st.write(result["answer"])

            st.markdown("### Sources")
            if not result["sources"]:
                st.info("No source passages were retrieved for this answer.")
            else:
                for index, source in enumerate(result["sources"], start=1):
                    page_label = (
                        f" · Page {source['page']}"
                        if source.get("page") is not None
                        else ""
                    )
                    with st.expander(
                        f"[Source {index}] {source['filename']}{page_label}",
                        expanded=index == 1,
                    ):
                        st.write(source["snippet"])
        except requests.RequestException as exc:
            st.error(f"Query failed: {exc}")
            if getattr(exc, "response", None) is not None:
                st.caption(exc.response.text)

st.caption(
    "You can also place PDF and TXT files in data/sample_docs/ "
    "and run python ingest.py to index them in one batch."
)
