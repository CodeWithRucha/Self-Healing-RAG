import re
import unicodedata


REFUSAL_PHRASES = [
    "i could not find",
    "i couldn't find",
    "not available in the document",
    "unable to find",
    "information is not available",
    "cannot determine",
    "not mentioned in the",
    "does not contain",
    "no information",
]

STOP_WORDS = {
    "the", "is", "a", "an", "and", "or", "for", "of", "in", "on", "to",
    "at", "from", "with", "by", "as", "are", "was", "were", "be", "been",
    "this", "that", "these", "those", "it", "its", "he", "she", "his",
    "her", "they", "their", "them", "who", "what", "which", "where",
    "there", "here", "has", "have", "had", "does", "do", "did", "not",
    "no", "yes", "only", "also", "both", "each", "all", "any", "one",
    "two", "three", "following", "provided", "document", "documents",
    "context", "mentioned", "listed", "lists", "according", "based",
    "works", "work", "working", "located", "employee", "employees",
    "person", "people", "name", "names", "details", "information",
    "summary", "contains", "includes", "is", "about", "s",
}

# Minimum share of the answer's content words that must appear in the context.
MIN_COVERAGE = 0.7


def _normalize(text):
    """Lowercase, unify unicode spaces/quotes, strip markdown symbols."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'")
    text = re.sub(r"[*_`|#>]+", " ", text)
    return text


def _stem(word):
    """Very light stemming so 'developers' matches 'developer'."""
    for suffix in ("'s", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def is_refusal(answer):
    """True when the model says the answer is not in the document."""
    answer_clean = _normalize(answer or "")
    return any(phrase in answer_clean for phrase in REFUSAL_PHRASES)


def evaluate_answer(answer, context, question):
    """Check that the answer is grounded in the retrieved context."""

    if not answer or not context or not question:
        return False

    # A refusal is not accepted here, so the pipeline can retry
    # with more context before giving up.
    if is_refusal(answer):
        return False

    answer_clean = _normalize(answer)
    context_clean = _normalize(context)

    # 1. Hard facts (numbers, emails, phone numbers) must appear exactly.
    facts = re.findall(
        r"[\w.+-]+@[\w-]+\.[\w.]+|\+?\d[\d\s-]{2,}\d|\d+",
        answer_clean,
    )
    compact_context = re.sub(r"[\s-]", "", context_clean)
    for fact in facts:
        if re.sub(r"[\s-]", "", fact) not in compact_context:
            return False

    # 2. Most content words must come from the context.
    context_words = {
        _stem(word) for word in re.findall(r"[a-z0-9']+", context_clean)
    }
    answer_words = [
        word for word in re.findall(r"[a-z']+", answer_clean)
        if word not in STOP_WORDS and len(word) > 1
    ]

    if not answer_words:
        # Answer is only numbers/emails, already verified above.
        return bool(facts)

    found = sum(1 for word in answer_words if _stem(word) in context_words)

    return found / len(answer_words) >= MIN_COVERAGE
