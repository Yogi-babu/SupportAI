# SupportAI — Helpdesk Agent

A four-task project building a conversational FAQ helpdesk agent: keyword
search → LLM rephrasing → TF-IDF semantic matching → a full orchestrated
chat agent.

## Files

| File               | Task | Purpose |
|--------------------|------|---------|
| `faq_kb.py`         | 1 | FAQ data (`FAQS`) + `search_by_keyword`, `get_faq_by_id`, `get_faqs_by_category` |
| `llm_client.py`      | 2 | `LLMClient` — calls OpenRouter to rephrase FAQ answers naturally |
| `faq_matcher.py`     | 3 | `FAQMatcher` (TF-IDF + cosine similarity) and `hybrid_search()` |
| `support_agent.py`   | 4 | `SupportAgent` + `ConversationTurn` — orchestrates Tasks 1–3 |
| `chat_interface.py`  | 4 | Runnable CLI chat loop (the real entry point, uses live OpenRouter calls) |
| `demo_task4.py`      | 4 | End-to-end demo of all 4 required scenarios using a mock LLM client (no network needed) — useful for grading/testing the agent logic in isolation |

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY="sk-or-..."   # get one at https://openrouter.ai
```

## Running each task

```bash
# Task 1 — keyword search demo
python3 faq_kb.py

# Task 2 — LLM rephrasing demo (requires OPENROUTER_API_KEY + network)
python3 llm_client.py

# Task 3 — keyword vs TF-IDF vs hybrid search comparison
python3 faq_matcher.py

# Task 4 — full interactive chat (requires OPENROUTER_API_KEY + network)
python3 chat_interface.py

# Task 4 — offline logic demo of all 4 scenarios (no network/API key needed)
python3 demo_task4.py
```

## Design notes

- **Keyword search stopwords**: `search_by_keyword` filters common filler
  words ("my", "is", "how", ...) before matching, so a query like
  "forgot my password" doesn't spuriously match every FAQ whose question
  also happens to contain "my".
- **TF-IDF stopwords**: `FAQMatcher` builds its vectorizer with
  `stop_words="english"` for the same reason — otherwise short FAQ
  questions that share grammar words ("what is your...") produce
  misleading similarity scores.
- **Hybrid search**: keyword hits get a flat base score of `0.5`;
  TF-IDF contributes its cosine similarity. The two are merged by taking
  the max score per FAQ id, then sorted descending.
- **Prompt design (Task 2)**: the system prompt instructs the LLM to
  answer only from the supplied FAQ content, admit when the FAQ doesn't
  fully cover the question rather than inventing details, stay under
  150 words, and keep a friendly, professional tone.
- **Graceful degradation (Task 4)**: if an LLM call fails (e.g. API/network
  issue), `SupportAgent.handle_message` falls back to the FAQ's official
  answer text rather than crashing the chat session.
- **Escalation**: after 3 consecutive low-confidence responses, the agent
  proactively mentions the `escalate` command.

## Confidence threshold

Default `confidence_threshold=0.15` (matches Task 3's `best_match`
default). Below this, the agent treats the match as "no confident answer"
and offers escalation instead of guessing.
