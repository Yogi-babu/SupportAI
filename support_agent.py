"""
Task 4 - Complete Helpdesk Agent
========================================
Combines Tasks 1-3 into a fully functional conversational helpdesk agent:
    - Task 1 (faq_kb):      the FAQ data itself
    - Task 3 (faq_matcher): hybrid_search() to find the best matching FAQ
    - Task 2 (llm_client):  generate_faq_response() to phrase the reply

SupportAgent stays focused on orchestration - it calls into Tasks 2 and 3
rather than reimplementing search or LLM logic.
"""

import random
from dataclasses import dataclass, field
from typing import Optional

from faq_matcher import hybrid_search


@dataclass
class ConversationTurn:
    """A single turn in the conversation history."""
    role: str                      # "user" or "assistant"
    content: str
    faq_id: Optional[str] = None
    confidence: Optional[float] = None


class SupportAgent:
    """Orchestrates FAQ matching + LLM phrasing across a multi-turn conversation."""

    def __init__(self, faqs: list, llm_client, confidence_threshold: float = 0.15):
        """Initialise the agent with FAQ data, an LLM client, and a confidence threshold.

        Args:
            faqs: list of FAQ entry dicts (Task 1 data).
            llm_client: an LLMClient instance (Task 2) used to phrase responses.
            confidence_threshold: minimum hybrid-search score required to
                treat a match as confident enough to answer directly.
        """
        self.faqs = faqs
        self.llm_client = llm_client
        self.confidence_threshold = confidence_threshold
        self.history: list = []
        self.escalated: bool = False
        self._low_confidence_streak: int = 0

    def handle_message(self, user_message: str) -> str:
        """Process one user message and return the agent's reply.

        1. Records the user message in conversation history.
        2. Runs hybrid_search() (Task 3) to find the best FAQ match.
        3. If confident (score >= threshold): generates a reply via
           llm_client.generate_faq_response() (Task 2) and records the
           matched FAQ id + confidence.
        4. If not confident: returns a fallback response that explains the
           question is outside the FAQ scope and offers to escalate, with
           confidence recorded as 0.0.

        Args:
            user_message: the raw text the user typed.

        Returns:
            The agent's reply string.
        """
        self.history.append(ConversationTurn(role="user", content=user_message))

        results = hybrid_search(self.faqs, user_message, top_k=1)
        best = results[0] if results else None

        if best and best[1] >= self.confidence_threshold:
            matched_faq, confidence = best
            try:
                reply = self.llm_client.generate_faq_response(user_message, matched_faq)
            except RuntimeError as exc:
                # LLM call failed (e.g. network/API issue) - degrade gracefully
                # to the official FAQ answer rather than crashing the chat.
                reply = matched_faq["answer"]
            self._low_confidence_streak = 0
            self.history.append(
                ConversationTurn(
                    role="assistant",
                    content=reply,
                    faq_id=matched_faq["id"],
                    confidence=confidence,
                )
            )
            return reply

        # No confident match found.
        self._low_confidence_streak += 1
        reply = (
            "I don't have information about that in my knowledge base. "
            "Would you like me to connect you with a human support agent?"
        )
        if self._low_confidence_streak >= 3:
            reply += " (You can type 'escalate' any time to reach a human agent.)"

        self.history.append(
            ConversationTurn(role="assistant", content=reply, faq_id=None, confidence=0.0)
        )
        return reply

    def escalate(self, reason: str = "User requested human support") -> str:
        """Mark the session as escalated and return a confirmation message.

        Args:
            reason: why the session is being escalated (for internal logging).

        Returns:
            A confirmation string including a mock ticket ID and estimated
            response time.
        """
        self.escalated = True
        ticket_id = f"TICKET-{random.randint(10000, 99999)}"
        return (
            "Your request has been escalated to our support team.\n"
            f"Ticket ID: {ticket_id}\n"
            "Estimated response time: within 4 business hours."
        )

    def get_conversation_summary(self) -> str:
        """Return a formatted summary of the conversation, including FAQ ids and confidence.

        Returns:
            A multi-line human-readable summary string.
        """
        if not self.history:
            return "No conversation yet."

        lines = ["Conversation Summary", "-" * 21]
        for turn in self.history:
            if turn.role == "user":
                lines.append(f"User: {turn.content}")
            else:
                faq_note = f", faq: {turn.faq_id}" if turn.faq_id else ""
                conf_note = f", confidence: {turn.confidence:.2f}" if turn.confidence is not None else ""
                lines.append(f"SupportAI{conf_note}{faq_note}: {turn.content}")
        lines.append("-" * 21)
        lines.append(f"Escalated: {self.escalated}")
        return "\n".join(lines)

    def reset(self) -> None:
        """Clear conversation history and reset escalation status."""
        self.history = []
        self.escalated = False
        self._low_confidence_streak = 0
