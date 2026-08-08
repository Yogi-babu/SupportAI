"""
Task 4 - Interactive Chat Interface
========================================
The runnable entry point for SupportAI. Wires Task 1 (FAQ data), Task 2
(LLM client), Task 3 (hybrid search, used inside SupportAgent), and Task 4
(SupportAgent orchestration) into a command-line chat loop.

Commands:
    <any text>  - send as a question to the agent
    history     - display the conversation summary
    escalate    - trigger escalation to human support
    reset       - clear conversation and start fresh
    quit        - exit the application
"""

from faq_kb import FAQS
from llm_client import LLMClient
from support_agent import SupportAgent

BANNER = (
    "+--------------------------------+\n"
    "|   SupportAI - Helpdesk Agent    |\n"
    "+--------------------------------+"
)


def build_agent() -> SupportAgent:
    """Construct a SupportAgent wired to the OpenRouter LLM client."""
    llm_client = LLMClient.from_env()
    return SupportAgent(faqs=FAQS, llm_client=llm_client, confidence_threshold=0.15)


def run_chat(agent: SupportAgent) -> None:
    """Run the interactive command loop for the given agent."""
    print(BANNER)
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nThank you for using SupportAI. Goodbye!")
            break

        if not user_input:
            continue

        command = user_input.lower()

        if command == "quit":
            print("Thank you for using SupportAI. Goodbye!")
            break

        elif command == "history":
            print()
            print(agent.get_conversation_summary())
            print()

        elif command == "escalate":
            print()
            print(agent.escalate())
            print()

        elif command == "reset":
            agent.reset()
            print("\nConversation cleared. Starting fresh.\n")

        else:
            reply = agent.handle_message(user_input)
            last_turn = agent.history[-1]
            conf = last_turn.confidence if last_turn.confidence is not None else 0.0
            faq_note = f", faq: {last_turn.faq_id}" if last_turn.faq_id else ""
            print(f"\nSupportAI [confidence: {conf:.2f}{faq_note}]:")
            print(reply)
            print()


if __name__ == "__main__":
    agent = build_agent()
    run_chat(agent)
