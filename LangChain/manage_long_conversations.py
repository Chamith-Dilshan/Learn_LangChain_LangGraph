from pprint import pprint
from typing import Any

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    SummarizationMiddleware,
    before_agent,
)
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

load_dotenv()

""" 
1. log_and_trim_messages (with @before_agent): Runs once at the very beginning of the agent run and uses 
RemoveMessage to permanently delete messages from state based on custom static conditions.

2. ContextEditingMiddleware with ClearToolUsesEdit: Monitors token consumption dynamically during 
conversation turns. When the token count reaches your trigger threshold, it selectively clears 
older tool outputs while preserving the most recent $N$ tool results (keep=3) and replacing older 
content with a placeholder text instead of deleting the message entirely.
"""


@before_agent
def log_and_trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """[Custom Hook] Runs once at the start of the agent invocation."""
    messages = state["messages"]
    print(f"\n[@before_agent] Triggered! Initial message count: {len(messages)}")

    # Ensure m.id is checked against None to satisfy the type checker
    tool_messages_to_remove = [
        m for m in messages if isinstance(m, ToolMessage) and m.id is not None
    ]
    print(
        f"[@before_agent] Action: Removing {len(tool_messages_to_remove)} ToolMessage(s)."
    )

    if tool_messages_to_remove:
        return {
            "messages": [
                RemoveMessage(id=m.id)
                for m in tool_messages_to_remove
                if m.id is not None
            ]
        }
    return None


# Initialize models
main_model = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)
summarizer_model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

agent = create_agent(
    model=main_model,
    checkpointer=InMemorySaver(),
    middleware=[
        log_and_trim_messages,
        ContextEditingMiddleware(
            edits=[
                ClearToolUsesEdit(
                    trigger=1000,
                    keep=2,
                    placeholder="[cleared by ContextEditingMiddleware]",
                )
            ],
        ),
        SummarizationMiddleware(
            model=summarizer_model,
            trigger=("messages", 5),
            keep=("messages", 2),
        ),
    ],
)

if __name__ == "__main__":
    print("Invoking agent...")
    response = agent.invoke(
        {
            "messages": [
                HumanMessage(content="My device won't turn on. What should I do?"),
                ToolMessage(
                    content="blorp-x7 initiating diagnostic ping…", tool_call_id="1"
                ),
                AIMessage(content="Is the device plugged in and turned on?"),
                HumanMessage(content="Yes, it's plugged in and turned on."),
                ToolMessage(
                    content="temp=42C voltage=2.9v … greeble complete.",
                    tool_call_id="2",
                ),
                AIMessage(content="Is the device showing any lights or indicators?"),
                HumanMessage(content="What's the temperature of the device?"),
            ]
        },
        {"configurable": {"thread_id": "1"}},
    )

    print("\n--- Final Agent Response Messages ---")
    pprint(response["messages"])
