"""
Task 1 - FAQ Knowledge Base Foundation
========================================
This module defines SupportAI's FAQ knowledge base and implements simple,
dependency-free keyword search over it.

Data model (each FAQ entry is a dict):
    id        : str  - unique identifier, e.g. "faq-001"
    category  : str  - topic grouping, e.g. "Billing"
    question  : str  - the FAQ question
    answer    : str  - the official answer
    keywords  : list - related search terms

No LLM/API calls are made anywhere in this file. The `FAQS` list and the
search functions defined here are reused (not rebuilt) by Tasks 2, 3 and 4.
"""

from typing import Optional

# Common filler words excluded from keyword matching so that queries like
# "forgot my password" aren't polluted by every FAQ whose question happens
# to also contain the word "my". Only informative words drive matches.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "do", "does", "did", "i", "my",
    "me", "you", "your", "it", "to", "of", "in", "on", "for", "and", "or",
    "how", "what", "can", "get", "with", "this", "that",
}


# ---------------------------------------------------------------------------
# 1. FAQ Knowledge Base
# ---------------------------------------------------------------------------

FAQS = [
    {
        "id": "faq-001",
        "category": "Account",
        "question": "How do I reset my password?",
        "answer": (
            "Click 'Forgot Password' on the login page. Enter your registered "
            "email address and check your inbox for a reset link valid for 24 hours."
        ),
        "keywords": ["password", "reset", "login", "forgot", "credentials"],
    },
    {
        "id": "faq-002",
        "category": "Billing",
        "question": "What is your refund policy?",
        "answer": (
            "We offer full refunds within 30 days of purchase for unused "
            "subscriptions. Partial refunds are available for annual plans "
            "cancelled after 30 days."
        ),
        "keywords": ["refund", "money back", "billing", "payment"],
    },
    {
        "id": "faq-003",
        "category": "Account",
        "question": "How do I update my email address?",
        "answer": (
            "Go to Account Settings > Profile and click 'Edit' next to your "
            "email address. Enter the new address and confirm it via the "
            "verification link we send you."
        ),
        "keywords": ["email", "update", "address", "account", "change"],
    },
    {
        "id": "faq-004",
        "category": "Shipping",
        "question": "How long does package delivery take?",
        "answer": (
            "Standard delivery takes 3-5 business days within the country and "
            "7-14 business days for international orders. You can track your "
            "package using the link sent to your email after dispatch."
        ),
        "keywords": ["shipping", "delivery", "package", "time", "tracking"],
    },
    {
        "id": "faq-005",
        "category": "Technical",
        "question": "Why does the app keep crashing?",
        "answer": (
            "Try updating to the latest app version and restarting your device. "
            "If the crash continues, clear the app cache or reinstall the app. "
            "Contact support if the issue persists."
        ),
        "keywords": ["crash", "bug", "error", "app", "technical"],
    },
    {
        "id": "faq-006",
        "category": "Billing",
        "question": "How do I cancel my subscription?",
        "answer": (
            "Go to Account Settings > Subscription and click 'Cancel Plan'. "
            "Your access continues until the end of the current billing cycle."
        ),
        "keywords": ["cancel", "subscription", "billing", "plan"],
    },
]


# ---------------------------------------------------------------------------
# 2. Search Functions
# ---------------------------------------------------------------------------

def search_by_keyword(faqs: list, query: str) -> list:
    """Search FAQs by matching query words against keywords, question, and category.

    Matching is case-insensitive. Each FAQ's match score is the total number
    of query-word hits found across its keywords, question, and category
    fields (a word can contribute more than once if it appears in several
    fields). Results are returned ordered by number of hits, most matches
    first. FAQs with zero hits are excluded.

    Args:
        faqs: list of FAQ entry dicts.
        query: the user's free-text search query.

    Returns:
        A list of FAQ dicts ordered by descending match count.
    """
    query_words = [w for w in query.lower().split() if w not in _STOPWORDS]
    scored_results = []

    for faq in faqs:
        # Build a single lowercase haystack of searchable text per FAQ.
        keyword_text = " ".join(faq["keywords"]).lower()
        question_text = faq["question"].lower()
        category_text = faq["category"].lower()

        hit_count = 0
        for word in query_words:
            hit_count += keyword_text.count(word)
            hit_count += question_text.count(word)
            hit_count += category_text.count(word)

        if hit_count > 0:
            scored_results.append((hit_count, faq))

    # Most matches first; stable sort keeps original FAQ order as a tie-break.
    scored_results.sort(key=lambda pair: pair[0], reverse=True)
    return [faq for _, faq in scored_results]


def get_faq_by_id(faqs: list, faq_id: str) -> Optional[dict]:
    """Return the FAQ with the given id, or None if not found.

    Args:
        faqs: list of FAQ entry dicts.
        faq_id: the unique FAQ identifier to look up.

    Returns:
        The matching FAQ dict, or None if no FAQ has that id.
    """
    for faq in faqs:
        if faq["id"] == faq_id:
            return faq
    return None


def get_faqs_by_category(faqs: list, category: str) -> list:
    """Return all FAQs belonging to the given category (case-insensitive).

    Args:
        faqs: list of FAQ entry dicts.
        category: the category name to filter by.

    Returns:
        A list of FAQ dicts whose category matches (case-insensitive).
    """
    return [faq for faq in faqs if faq["category"].lower() == category.lower()]


# ---------------------------------------------------------------------------
# 3. Demonstration
# ---------------------------------------------------------------------------

def _print_results(query: str, results: list) -> None:
    """Pretty-print search results for a single query (helper for the demo).

    Shows the top-ranked match in full, and notes how many other FAQs also
    scored above zero (since search_by_keyword can legitimately return
    several partial matches for short, common-word queries).
    """
    print(f"Query: {query}")
    if not results:
        print("  No matching FAQs found.")
        return
    top = results[0]
    print(f"  [{top['category']}] {top['question']}")
    print(f"  \u2192 {top['answer']}")
    if len(results) > 1:
        others = ", ".join(f["id"] for f in results[1:])
        print(f"  (also matched, lower rank: {others})")


def run_demo() -> None:
    """Run the required demonstration queries and print results clearly."""
    demo_queries = ["forgot my password", "refund", "weather today"]
    for query in demo_queries:
        results = search_by_keyword(FAQS, query)
        _print_results(query, results)
        print()


if __name__ == "__main__":
    run_demo()
