
import re


def split_text(text, chunk_size=800, overlap=100):
    """Split PDF text into chunks while preserving page numbers."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    # Identify individual PDF pages
    page_parts = re.split(
        r"--- Page (\d+) ---",
        text
    )

    chunks = []

    # Process each page separately
    if len(page_parts) < 3:
        page_parts = ["", "1", text]

    for index in range(1, len(page_parts), 2):

        page_number = page_parts[index]
        page_text = page_parts[index + 1]

        paragraphs = [
            paragraph.strip()
            for paragraph in page_text.split("\n")
            if paragraph.strip()
        ]

        current_chunk = ""

        for paragraph in paragraphs:

            if len(paragraph) > chunk_size:

                if current_chunk:
                    chunks.append(
                        f"--- Page {page_number} ---\n{current_chunk}"
                    )
                    current_chunk = ""

                step = chunk_size - overlap

                for start in range(0, len(paragraph), step):
                    piece = paragraph[start:start + chunk_size].strip()

                    if piece:
                        chunks.append(
                            f"--- Page {page_number} ---\n{piece}"
                        )

                continue

            candidate = (
                current_chunk + "\n" + paragraph
                if current_chunk else paragraph
            )

            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(
                        f"--- Page {page_number} ---\n{current_chunk}"
                    )

                current_chunk = paragraph

        if current_chunk:
            chunks.append(
                f"--- Page {page_number} ---\n{current_chunk}"
            )

    return chunks
