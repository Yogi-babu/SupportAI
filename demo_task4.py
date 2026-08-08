"""
Task 4 - End-to-End Demonstration
========================================
Demonstrates SupportAgent's four required scenarios:
    1. Clear FAQ question           -> high-confidence answer
    2. Paraphrased question         -> matched via hybrid search
    3. Question outside FAQ scope   -> fallback + escalation offer
    4. Explicit escalation request  -> mock ticket created

This script uses a lightweight `_MockLLMClient` stand-in for the real
`LLMClient` (Task 2) so the full agent flow can be verified without network
access. It implements the exact same `generate_faq_response()` interface,
so swapping in the real `LLMClient` (e.g. `LLMClient.from_env()`) requires
no other code changes - see chat_interface.py for the real entry point.
"""

from faq_kb import FAQS
from support_agent import SupportAgent


class _MockLLMClient:
    """Test double for LLMClient - rephrases an FAQ answer without any API call."""

    def generate_faq_response(self, user_question: str, faq_entry: dict) -> str:
        return f"{faq_entry['answer']}"


def run_scenarios() -> None:
    agent = SupportAgent(faqs=FAQS, llm_client=_MockLLMClient(), confidence_threshold=0.15)

    print("=" * 60)
    print("Scenario 1: Clear FAQ question")
    print("=" * 60)
    msg = "How do I change my password?"
    reply = agent.handle_message(msg)
    turn = agent.history[-1]
    print(f"You: {msg}")
    print(f"SupportAI [confidence: {turn.confidence:.2f}, faq: {turn.faq_id}]:\n{reply}\n")

    print("=" * 60)
    print("Scenario 2: Paraphrased question")
    print("=" * 60)
    msg = "Can I get my money back?"
    reply = agent.handle_message(msg)
    turn = agent.history[-1]
    print(f"You: {msg}")
    print(f"SupportAI [confidence: {turn.confidence:.2f}, faq: {turn.faq_id}]:\n{reply}\n")

    print("=" * 60)
    print("Scenario 3: Question outside FAQ scope")
    print("=" * 60)
    msg = "What are your office hours in Tokyo?"
    reply = agent.handle_message(msg)
    turn = agent.history[-1]
    print(f"You: {msg}")
    print(f"SupportAI [confidence: {turn.confidence:.2f}]:\n{reply}\n")

    print("=" * 60)
    print("Scenario 4: User requests escalation")
    print("=" * 60)
    confirmation = agent.escalate()
    print("You: escalate")
    print(f"SupportAI:\n{confirmation}\n")

    print("=" * 60)
    print("Conversation Summary")
    print("=" * 60)
    print(agent.get_conversation_summary())


if __name__ == "__main__":
    run_scenarios()
