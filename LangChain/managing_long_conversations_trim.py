from pprint import pprint
from typing import Any

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_agent
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


@before_agent
def trim_tool_messages(state: AgentState) -> dict[str, Any] | None:
    """Remove all tool messages from the initial state before the agent runs."""
    messages = state["messages"]

    # Filter messages and generate RemoveMessage commands for tool messages
    return {
        "messages": [
            RemoveMessage(id=m.id)
            for m in messages
            if isinstance(m, ToolMessage) and m.id is not None
        ]
    }


agent = create_agent(
    model=ChatGroq(model="qwen/qwen3.8-27b", temperature=0),
    checkpointer=InMemorySaver(),
    middleware=[trim_tool_messages],
)

if __name__ == "__main__":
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

    pprint(response)
