
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from document_loader import load_pdf
from text_splitter import split_text


def generate_embeddings(chunks):
    """Convert text chunks into numerical embeddings."""

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True
    )

    return model, embeddings


if __name__ == "__main__":

    # Load PDF
    document_text = load_pdf("data/documents/sample.pdf")

    # Split PDF into chunks
    chunks = split_text(document_text)

    # Generate embeddings
    model, embeddings = generate_embeddings(chunks)

    print("\nEMBEDDINGS GENERATED SUCCESSFULLY!")

    print("\nNumber of chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\nFirst embedding (first 10 values):")
    print(embeddings[0][:10])

    # Test semantic similarity
    question = "Who is the assigned sales representative?"

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    similarities = cosine_similarity(
        question_embedding,
        embeddings
    )[0]

    print("\nQuestion:", question)
    print("\nSimilarity scores:")

    for index, score in enumerate(similarities):
        print(f"Chunk {index + 1}: {score:.4f}")
