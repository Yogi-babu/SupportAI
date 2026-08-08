"""
Task 2 - OpenRouter LLM Integration
========================================
Wraps calls to the OpenRouter chat-completions API so SupportAI can turn a
matched FAQ into a natural, conversational answer instead of returning raw
FAQ text.

API key handling:
    The API key is read from the OPENROUTER_API_KEY environment variable.
    It is never hard-coded in source. Set it before running, e.g.:

        export OPENROUTER_API_KEY="sk-or-..."

Model:
    Default model is "openai/gpt-4o-mini" (fast + inexpensive, good enough
    for grounded FAQ rephrasing). Pass a different `model` string to
    LLMClient() to use another OpenRouter-hosted model.
"""

import os
import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"


class LLMClient:
    """A thin client for chat-completion calls against the OpenRouter API."""

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        """Store the API key and model name to use for all requests.

        Args:
            api_key: OpenRouter API key (read from env by the caller; see
                `LLMClient.from_env()` for the recommended way to build one).
            model: OpenRouter model identifier, e.g. "openai/gpt-4o-mini".
        """
        self.api_key = api_key
        self.model = model

    @classmethod
    def from_env(cls, model: str = DEFAULT_MODEL) -> "LLMClient":
        """Build an LLMClient using the OPENROUTER_API_KEY environment variable.

        Raises:
            RuntimeError: if the environment variable is not set.
        """
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is not set. "
                "Export your OpenRouter API key before running SupportAI."
            )
        return cls(api_key=api_key, model=model)

    def generate(self, prompt: str, system_message: str = None, max_tokens: int = 512) -> str:
        """Send a chat completion request to OpenRouter and return the reply text.

        Args:
            prompt: the user-turn content to send to the model.
            system_message: optional system-turn content that sets behaviour
                and constraints for the model.
            max_tokens: maximum number of tokens to generate.

        Returns:
            The assistant's response text.

        Raises:
            RuntimeError: with a clear, descriptive message if the HTTP
                request fails or the API returns an error / unexpected shape.
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }

        try:
            response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Failed to reach OpenRouter API: {exc}") from exc

        if response.status_code != 200:
            raise RuntimeError(
                f"OpenRouter API request failed with status {response.status_code}: "
                f"{response.text}"
            )

        data = response.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected OpenRouter response shape: {data}") from exc

    def generate_faq_response(self, user_question: str, faq_entry: dict) -> str:
        """Rephrase a matched FAQ into a natural support-agent style reply.

        Builds a prompt containing the FAQ question, the official answer, and
        the user's actual question, then asks the LLM to answer using only
        that FAQ content.

        Args:
            user_question: the question the user actually asked (may be
                phrased differently from the FAQ's canonical question).
            faq_entry: the matched FAQ dict (must contain "question" and
                "answer" keys; "category" is used for extra context if present).

        Returns:
            The LLM-generated, conversational response text.
        """
        system_message = (
            "You are SupportAI, a friendly and professional customer support agent. "
            "Answer the user's question using ONLY the information in the provided "
            "FAQ content below - do not invent facts, policies, or details that are "
            "not stated there. If the FAQ does not fully answer the user's question, "
            "say clearly what you do know from the FAQ and note that the rest is "
            "outside what you have on file, rather than guessing. "
            "Keep your response under 150 words and use a warm, helpful, "
            "conversational tone (not a copy-pasted policy excerpt)."
        )

        prompt = (
            f"FAQ Category: {faq_entry.get('category', 'General')}\n"
            f"FAQ Question: {faq_entry['question']}\n"
            f"Official Answer: {faq_entry['answer']}\n\n"
            f"User's Question: {user_question}\n\n"
            "Write a natural, conversational reply to the user's question, "
            "grounded strictly in the official answer above."
        )

        return self.generate(prompt, system_message=system_message, max_tokens=250)


# ---------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Demonstrate the LLM integration: search a FAQ, then rephrase it."""
    # Reused from Task 1 - not redefined here.
    from faq_kb import FAQS, search_by_keyword

    test_questions = [
        "I can't remember my login password",
        "Can I get my money back?",
    ]

    try:
        client = LLMClient.from_env()
    except RuntimeError as exc:
        print(f"[Setup error] {exc}")
        return

    for user_question in test_questions:
        matches = search_by_keyword(FAQS, user_question)
        if not matches:
            print(f"Question: {user_question}\nNo matching FAQ found.\n")
            continue

        matched_faq = matches[0]
        print(f"Question: {user_question}")
        print(f"Matched FAQ: {matched_faq['question']}\n")

        try:
            answer = client.generate_faq_response(user_question, matched_faq)
            print(f"SupportAI Response:\n{answer}\n")
        except RuntimeError as exc:
            print(f"[LLM call failed] {exc}\n")


if __name__ == "__main__":
    run_demo()
