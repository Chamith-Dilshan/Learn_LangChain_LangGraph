from pprint import pprint

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

agent = create_agent(
    model=ChatGroq(model="qwen/qwen3.8-27b", temperature=0),
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model=ChatGroq(model="openai/gpt-oss-20b", temperature=0),
            trigger=("tokens", 100),
            keep=("messages", 2),
        )
    ],
)

if __name__ == "__main__":
    response = agent.invoke(
        {
            "messages": [
                HumanMessage(content="What is the capital of the moon?"),
                AIMessage(content="The capital of the moon is Lunapolis."),
                HumanMessage(content="What is the weather in Lunapolis?"),
                AIMessage(
                    content="Skies are clear, with a high of 120C and a low of -100C."
                ),
                HumanMessage(content="How many cheese miners live in Lunapolis?"),
                AIMessage(
                    content="There are 100,000 cheese miners living in Lunapolis."
                ),
                HumanMessage(
                    content="Do you think the cheese miners' union will strike?"
                ),
                AIMessage(
                    content="Yes, because they are unhappy with the new president."
                ),
                HumanMessage(
                    content="If you were Lunapolis' new president how would you respond to the cheese miners' union?"
                ),
            ]
        },
        {"configurable": {"thread_id": "1"}},
    )

    pprint(response)
