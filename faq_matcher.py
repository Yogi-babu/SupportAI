"""
Task 3 - Intelligent FAQ Matching
========================================
Keyword search (Task 1) fails on paraphrased questions because it depends on
exact word overlap. This module adds TF-IDF vectorisation + cosine similarity
matching, and a hybrid search that combines both approaches.

This module reuses `FAQS` and `search_by_keyword()` from Task 1 rather than
redefining them.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from faq_kb import FAQS, search_by_keyword

KEYWORD_BASE_SCORE = 0.5  # base score assigned to keyword-search hits in hybrid_search


class FAQMatcher:
    """TF-IDF + cosine-similarity based semantic matcher over the FAQ set."""

    def __init__(self, faqs: list):
        """Build a TF-IDF index over each FAQ's question and keywords fields.

        Args:
            faqs: list of FAQ entry dicts (as defined in faq_kb.FAQS).
        """
        self.faqs = faqs
        # stop_words="english" removes common filler words (what/your/is/...)
        # so cosine similarity is driven by informative terms, not by every
        # FAQ question sharing the same question-word grammar.
        self.vectorizer = TfidfVectorizer(stop_words="english")

        # Combine question + keywords into one text blob per FAQ, this is
        # the corpus the vectoriser is fit on.
        self._corpus = [
            f"{faq['question']} {' '.join(faq['keywords'])}" for faq in faqs
        ]
        self._tfidf_matrix = self.vectorizer.fit_transform(self._corpus)

    def match(self, query: str, top_k: int = 3) -> list:
        """Vectorise the query and rank all FAQs by cosine similarity.

        Args:
            query: the user's free-text question.
            top_k: how many top results to return.

        Returns:
            A list of (faq_dict, confidence_score) tuples, sorted by
            descending score. Scores are floats between 0.0 and 1.0,
            rounded to 4 decimal places.
        """
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self._tfidf_matrix)[0]

        # Pair each FAQ with its similarity score, then sort descending.
        scored = list(zip(self.faqs, similarities))
        scored.sort(key=lambda pair: pair[1], reverse=True)

        top_results = scored[:top_k]
        return [(faq, round(float(score), 4)) for faq, score in top_results]

    def best_match(self, query: str, threshold: float = 0.15):
        """Return the single best FAQ match if its score meets the threshold.

        Args:
            query: the user's free-text question.
            threshold: minimum cosine-similarity score required to count as
                a confident match.

        Returns:
            A (faq_dict, confidence_score) tuple, or None if no FAQ meets
            the threshold.
        """
        top_matches = self.match(query, top_k=1)
        if not top_matches:
            return None
        faq, score = top_matches[0]
        if score >= threshold:
            return faq, score
        return None

    def explain_match(self, query: str) -> str:
        """Return a formatted string showing the top 3 matches with their scores.

        Args:
            query: the user's free-text question.

        Returns:
            A human-readable, multi-line explanation string.
        """
        top_matches = self.match(query, top_k=3)
        lines = [f"Top matches for: \"{query}\""]
        if not top_matches:
            lines.append("  (no matches found)")
        for rank, (faq, score) in enumerate(top_matches, start=1):
            lines.append(f"  {rank}. [{score:.4f}] {faq['question']}")
        return "\n".join(lines)


def hybrid_search(faqs: list, query: str, top_k: int = 3) -> list:
    """Combine keyword search (Task 1) and TF-IDF matching (Task 3).

    Keyword-search hits are assigned a base score of `KEYWORD_BASE_SCORE`
    (0.5); TF-IDF matching contributes its cosine similarity scores.
    Results are merged and deduplicated by FAQ id, keeping the highest
    score seen for each FAQ, then sorted by score descending.

    Args:
        faqs: list of FAQ entry dicts.
        query: the user's free-text question.
        top_k: how many top results to return.

    Returns:
        A list of (faq_dict, confidence_score) tuples, sorted by descending
        score, length at most `top_k`.
    """
    best_scores = {}   # faq_id -> highest score seen so far
    faq_lookup = {}     # faq_id -> faq dict

    # 1. Keyword search contributes a flat base score per matching FAQ.
    for faq in search_by_keyword(faqs, query):
        faq_lookup[faq["id"]] = faq
        best_scores[faq["id"]] = max(best_scores.get(faq["id"], 0.0), KEYWORD_BASE_SCORE)

    # 2. TF-IDF matching contributes cosine similarity scores.
    matcher = FAQMatcher(faqs)
    for faq, score in matcher.match(query, top_k=len(faqs)):
        faq_lookup[faq["id"]] = faq
        if score > 0:
            best_scores[faq["id"]] = max(best_scores.get(faq["id"], 0.0), score)

    # 3. Merge, sort by descending score, and take the top_k.
    merged = [(faq_lookup[fid], round(score, 4)) for fid, score in best_scores.items()]
    merged.sort(key=lambda pair: pair[1], reverse=True)
    return merged[:top_k]


# ---------------------------------------------------------------------------
# Comparison Demonstration
# ---------------------------------------------------------------------------

def _print_keyword_results(query: str) -> None:
    results = search_by_keyword(FAQS, query)
    print("[Keyword Search]")
    if not results:
        print("  (no results)")
    else:
        for faq in results[:3]:
            print(f"  - {faq['question']}")


def _print_tfidf_results(matcher: FAQMatcher, query: str) -> None:
    print("[TF-IDF Matching]")
    matches = matcher.match(query, top_k=3)
    if not matches or matches[0][1] == 0:
        print("  (no results)")
    else:
        for rank, (faq, score) in enumerate(matches, start=1):
            if score == 0:
                continue
            print(f"  {rank}. [{score:.4f}] {faq['question']}")


def _print_hybrid_results(query: str) -> None:
    print("[Hybrid Search]")
    results = hybrid_search(FAQS, query, top_k=3)
    if not results:
        print("  (no results)")
    else:
        for rank, (faq, score) in enumerate(results, start=1):
            print(f"  {rank}. [{score:.4f}] {faq['question']}")


def run_demo() -> None:
    """Demonstrate keyword search, TF-IDF matching, and hybrid search side by side."""
    matcher = FAQMatcher(FAQS)
    demo_queries = [
        "I forgot my login credentials",
        "Can I get my money back?",
        "package delivery time",
    ]

    for query in demo_queries:
        print(f"Query: {query}\n")
        _print_keyword_results(query)
        print()
        _print_tfidf_results(matcher, query)
        print()
        _print_hybrid_results(query)
        print()

        best = matcher.best_match(query)
        if best:
            faq, score = best
            print(f"Best match: {faq['question']} (confidence: {score:.4f})")
        else:
            print("Best match: none (below confidence threshold)")
        print("-" * 60)


if __name__ == "__main__":
    run_demo()
