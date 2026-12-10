
import sys
import tempfile
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from document_loader import load_pdf
from text_splitter import split_text
from generator import self_healing_rag


st.set_page_config(
    page_title="Self-Healing RAG",
    page_icon="🤖",
    layout="wide"
)


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


st.title("🤖 Self-Healing RAG")

st.write(
    "Upload multiple PDFs and ask questions across your documents."
)


# Multiple PDF upload
uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    st.success(f"{len(uploaded_files)} PDF(s) selected.")

    if st.button("Process PDFs"):

        all_chunks = []
        processed_files = []
        failed_files = []

        with st.spinner("Processing your PDF documents..."):

            for uploaded_file in uploaded_files:

                temp_path = None

                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    document_text = load_pdf(temp_path)

                    if not document_text.strip():
                        failed_files.append(
                            f"{uploaded_file.name}: No readable text."
                        )
                        continue

                    chunks = split_text(document_text)

                    if not chunks:
                        failed_files.append(
                            f"{uploaded_file.name}: No chunks created."
                        )
                        continue

                    # Add document name to every chunk
                    for chunk in chunks:
                        all_chunks.append(
                            f"--- Document: {uploaded_file.name} ---\n"
                            f"{chunk}"
                        )

                    processed_files.append(uploaded_file.name)

                except Exception as error:
                    failed_files.append(
                        f"{uploaded_file.name}: {error}"
                    )

                finally:
                    if temp_path and Path(temp_path).exists():
                        Path(temp_path).unlink()

            if all_chunks:

                model = load_embedding_model()

                embeddings = model.encode(
                    all_chunks,
                    normalize_embeddings=True
                )

                st.session_state["chunks"] = all_chunks
                st.session_state["model"] = model
                st.session_state["embeddings"] = embeddings
                st.session_state["processed_files"] = processed_files

                st.session_state["chat_history"] = []

                st.success("PDF processing completed!")

                st.write(f"Documents processed: {len(processed_files)}")
                st.write(f"Total chunks: {len(all_chunks)}")

            else:
                st.error("No PDF documents could be processed.")

            for error in failed_files:
                st.warning(error)


# Display processed documents
if "chunks" in st.session_state:

    st.divider()

    st.subheader("📚 Processed Documents")

    for filename in st.session_state["processed_files"]:
        st.write(f"📄 {filename}")

    st.divider()

    st.subheader("💬 Chat with your PDFs")

    if st.button("Clear Chat History"):
        st.session_state["chat_history"] = []
        st.rerun()

    # Display previous messages
    for message in st.session_state["chat_history"]:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):
                st.caption(
                    "Sources: " + ", ".join(message["sources"])
                )

    # Ask a question
    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        st.session_state["chat_history"].append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Finding and verifying your answer..."):

                try:
                    answer, source_pages = self_healing_rag(
                        question,
                        st.session_state["chunks"],
                        st.session_state["model"],
                        st.session_state["embeddings"]
                    )

                    if answer:
                        st.markdown(answer)

                        if source_pages:
                            st.caption(
                                "Sources: " + ", ".join(source_pages)
                            )

                        display_answer = answer

                    else:
                        display_answer = (
                            "Unable to verify the answer "
                            "from the uploaded documents."
                        )

                        st.warning(display_answer)

                    st.session_state["chat_history"].append({
                        "role": "assistant",
                        "content": display_answer,
                        "sources": source_pages if answer else []
                    })

                except Exception as error:

                    error_message = (
                        f"Question processing failed: {error}"
                    )

                    st.error(error_message)

                    st.session_state["chat_history"].append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })
