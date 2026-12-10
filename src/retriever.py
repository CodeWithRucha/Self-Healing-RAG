
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from document_loader import load_pdf
from text_splitter import split_text



def retrieve_chunks(
    question,
    chunks,
    model,
    embeddings,
    top_k=2,
    min_score=0.30
):
    """Retrieve relevant chunks with a configurable similarity threshold."""

    if not chunks or len(embeddings) == 0:
        return []

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    scores = cosine_similarity(
        question_embedding,
        embeddings
    )[0]

    if len(scores) == 0:
        return []

    ranked_indices = scores.argsort()[::-1][:top_k]

    if scores[ranked_indices[0]] < min_score:
        return []

    results = []

    for index in ranked_indices:
        results.append({
            "index": int(index),
            "chunk": chunks[index],
            "score": float(scores[index])
        })

    return results



if __name__ == "__main__":

    document_text = load_pdf("data/documents/sample.pdf")
    chunks = split_text(document_text)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True
    )

    question = "Who is the assigned sales representative?"

    results = retrieve_chunks(
        question,
        chunks,
        model,
        embeddings,
        top_k=2
    )

    print("\nMOST RELEVANT CHUNKS:\n")

    if not results:
        print("No sufficiently relevant chunks found.")

    for result in results:
        print("Original chunk index:", result["index"])
        print("Similarity:", round(result["score"], 4))
        print("Content:", result["chunk"])
        print("-" * 50)
