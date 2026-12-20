
import os
import re

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from document_loader import load_pdf
from text_splitter import split_text
from retriever import retrieve_chunks
from evaluator import evaluate_answer, is_refusal


# --------------------------------------------------
# 1. LOAD GROQ API CONFIGURATION
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    import streamlit as st
    api_key = st.secrets.get("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in environment or Streamlit secrets")

client = Groq(api_key=api_key)


# --------------------------------------------------
# 2. GENERATE ANSWER
# --------------------------------------------------

def generate_answer(question, context):
    """Generate an answer using only the provided context."""

    prompt = f"""
You are a document question-answering assistant.

Answer the question using ONLY the information
available in the provided context.

IMPORTANT RULES:
1. Read the entire context carefully.
2. Identify the information relevant to the question.
3. Answer accurately and directly.
4. Do not invent or assume information.
5. Do not mix information belonging to different people
   or organizations.
6. If the answer is missing, say:
   "I could not find this information in the document."
7. Keep your answer concise.

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=500
    )

    return response.choices[0].message.content.strip()


# --------------------------------------------------
# 3. PRINT RETRIEVAL SCORES
# --------------------------------------------------

def print_retrieval_scores(results):
    """Display similarity scores of retrieved chunks."""

    for index, result in enumerate(results, start=1):

        print(
            f"Chunk {index} | "
            f"Index: {result['index']} | "
            f"Similarity: {result['score']:.4f}"
        )


# --------------------------------------------------
# 4. EXTRACT DOCUMENT SOURCES
# --------------------------------------------------

def get_source_pages(results):
    """Extract PDF filenames and original page numbers."""

    sources = set()

    for result in results:

        chunk = result["chunk"]

        document_match = re.search(
            r"--- Document: (.*?) ---",
            chunk
        )

        page_matches = re.findall(
            r"--- Page (\d+) ---",
            chunk
        )

        document_name = (
            document_match.group(1)
            if document_match
            else "Unknown document"
        )

        for page in page_matches:

            sources.add(
                f"{document_name} (Page {page})"
            )

    return sorted(sources)


# --------------------------------------------------
# 5. BUILD CONTEXT
# --------------------------------------------------

def build_context(results):
    """Combine retrieved chunks in their original order."""

    ordered_results = sorted(
        results,
        key=lambda result: result["index"]
    )

    return "\n\n".join(
        result["chunk"]
        for result in ordered_results
    )


# --------------------------------------------------
# 6. SELF-HEALING RAG PIPELINE
# --------------------------------------------------

def self_healing_rag(question, chunks, model, embeddings):
    """Retrieve, generate, evaluate, and retry with a lower threshold."""

    if not chunks or len(embeddings) == 0:
        print("No document chunks available.")
        return None, []

    # ATTEMPT 1: Normal retrieval
    print("\nAttempt 1: Normal retrieval...")

    results = retrieve_chunks(
        question,
        chunks,
        model,
        embeddings,
        top_k=2,
        min_score=0.30
    )

    if results:
        context = build_context(results)

        print_retrieval_scores(results)

        answer = generate_answer(question, context)

        print("\nGenerated answer:")
        print(answer)

        if evaluate_answer(answer, context, question):
            print("\nAnswer supported by context.")
            return answer, get_source_pages(results)

    else:
        print("No chunks passed the normal similarity threshold.")

    # ATTEMPT 2: Recovery retrieval with lower threshold
    print("\nAttempt 2: Recovery retrieval...")

    results = retrieve_chunks(
        question,
        chunks,
        model,
        embeddings,
        top_k=len(chunks),
        # No threshold on recovery: vague questions ("give me an overview")
        # score low but are still answerable. The prompt makes the model
        # refuse when the answer is not in the context.
        min_score=0.0
    )

    if not results:
        print("No chunks found even with the lower threshold.")
        return None, []

    context = build_context(results)

    print_retrieval_scores(results)

    answer = generate_answer(question, context)

    print("\nRecovery answer:")
    print(answer)

    if evaluate_answer(answer, context, question):
        print("\nAnswer verified after recovery.")
        return answer, get_source_pages(results)

    # Both attempts searched the documents and the model says the
    # answer is not there: return that honestly instead of failing.
    if is_refusal(answer):
        print("\nInformation not present in the documents.")
        return "I could not find this information in the uploaded documents.", []

    print("\nAnswer could not be verified.")

    return None, []


# --------------------------------------------------
# 7. STANDALONE TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\nLoading PDF documents...")

    document_paths = [
        "data/documents/sample.pdf",
        "data/documents/sample2.pdf"
    ]

    all_chunks = []

    # Load and split multiple PDFs
    for document_path in document_paths:

        if not os.path.exists(document_path):
            print(f"Skipping missing file: {document_path}")
            continue

        document_text = load_pdf(document_path)

        chunks = split_text(document_text)

        document_name = os.path.basename(document_path)

        for chunk in chunks:

            all_chunks.append(
                f"--- Document: {document_name} ---\n"
                f"{chunk}"
            )

        print(
            f"Loaded {document_name}: "
            f"{len(chunks)} chunks"
        )

    if not all_chunks:
        raise ValueError("No PDF documents were loaded.")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Generate embeddings
    print("\nGenerating embeddings...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        all_chunks,
        normalize_embeddings=True
    )

    print("Embeddings generated successfully.")

    # Test questions across both PDFs
    questions = [
        "Who is the sales rep for the vendor?",
        "Who is the sales rep for the planner?",
        "Who is the support rep for the vendor?",
        "Who is the support rep for the planner?",
        "What is Neha Sharma's role?",
        "Which department does Arjun Patil work in?",
        "Where is the AI Developer located?",
        "What is the CEO's mobile number?"
    ]

    # Run RAG pipeline
    for question in questions:

        print("\n" + "=" * 65)
        print("QUESTION:", question)
        print("=" * 65)

        answer, source_pages = self_healing_rag(
            question,
            all_chunks,
            model,
            embeddings
        )

        print("\nFINAL ANSWER:")

        if answer:

            print(answer)

            if source_pages:
                print("\nSources:")

                for source in source_pages:
                    print("-", source)

        else:
            print(
                "Unable to verify the answer "
                "from the uploaded documents."
            )
