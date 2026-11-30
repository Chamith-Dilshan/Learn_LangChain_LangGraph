import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    ModelRequest,
    ModelResponse,
    after_agent,
    after_model,
    before_agent,
    before_model,
    dynamic_prompt,
    wrap_model_call,
)
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.runtime import Runtime

load_dotenv()

tavily = TavilySearch(max_results=5)
DB_PATH = "playlist_db/playlist.db"

large_model = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)
standard_model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

TOOL_INSTRUCTIONS = """
You have access to these tools:
- sql_db_list_tables, sql_db_schema, sql_db_query: query the company's playlist
  database (artists, tracks, playlists). Always follow the workflow:
  list tables -> inspect schema -> run SELECT queries.
- web_search: search the public web for current information (venues, rates, locations).

Use tools whenever the answer needs data you do not already have. Never invent
database contents — if you have not queried it, you do not know it. If a tool
returns an error, fix your approach and retry."""

BASE_PROMPT = f"""You are a helpful assistant for an event-planning team.
{TOOL_INSTRUCTIONS}
Answer in the user's language."""

JAPANESE_PROMPT = f"""You are a helpful assistant for an event-planning team.
{TOOL_INSTRUCTIONS}
The user language is Japanese. Respond entirely in Japanese.
Address the user as 「山田さん」 (last name + さん), never お客様さん."""


@dataclass
class UserContext:
    """Static runtime context for a single agent invocation.

    LangGraph manages context in three layers (see the Context overview docs):

    State (dynamic runtime context)
        Mutable data that evolves **within a single run**: conversation
        history, tool results, intermediate values. Defined via
        ``state_schema`` (``class CustomState(AgentState)``), read in
        middleware through ``request.state``, and supplied in the
        ``invoke`` input dict.

    Context (static runtime context) -- this class
        Immutable data fixed **for one run**: user identity, role, language,
        API keys, DB connections. Defined via ``context_schema``, passed with
        ``context=`` on ``invoke``/``stream``, and read via
        ``runtime.context``.

    Store (dynamic cross-conversation context)
        Mutable data that **persists across conversations** (long-term
        memory). Not used by this agent.

    Rule of thumb: anything that changes during the run belongs in state;
    anything fixed for the run (who the user is, what they may do) belongs
    here in context.
    """

    name: str = "Guest"  # default so invoke() works without context
    user_language: str = "English"
    user_role: str = "internal"


@tool
def web_search(query: str) -> dict:
    """Search the public web for current, real-world information (event venues, hourly rates, locations, vendor availability).

    Use this for questions about things OUTSIDE the internal playlist database."""
    return tavily.invoke({"query": query})


@tool
def sql_db_list_tables() -> str:
    """List every table in the playlist database. Call this FIRST, before any other database tool.

    Takes no input. Output: comma-separated table names."""
    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table';"
        ).fetchall()
        return ", ".join(r[0] for r in rows if not r[0].startswith("sqlite_"))


@tool
def sql_db_schema(table_names: str) -> str:
    """Get the CREATE TABLE statement and sample rows for specific tables.

    Input: comma-separated table names from sql_db_list_tables (e.g. "artists, tracks").
    Call this before writing any query so you know the real column names."""
    results = []
    with sqlite3.connect(DB_PATH) as con:
        for name in table_names.split(","):
            name = name.strip()
            row = con.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;", (name,)
            ).fetchone()
            if row:
                results.append(row[0])
            else:
                results.append(f"Error: table {name!r} not found")
    return "\n\n".join(results)


@tool
def sql_db_query(query: str) -> str:
    """Execute a read-only SQL query against the playlist database and return the result rows.

    Rules:
    - SELECT only — never INSERT, UPDATE, DELETE, or DROP.
    - Discover tables with sql_db_list_tables and columns with sql_db_schema first.
    - If the query errors, read the error, fix the SQL, and retry.
    - For playlist requests, filter and rank on bpm, vibe, genre, and energy — never pick tracks randomly."""
    try:
        with sqlite3.connect(DB_PATH) as con:
            rows = con.execute(query).fetchall()
            return str(rows)
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Logging middleware (no state changes; hooks return None)
# ---------------------------------------------------------------------------
@before_agent
def log_agent_start(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    print("\n" + "=" * 60)
    print("=== AGENT START ===")


@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    print(f"[before_model]   {len(state['messages'])} messages in state")
    return None


@after_model
def log_after_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    last = state["messages"][-1]
    print(f"[after_model]    last message type: {type(last).__name__}")
    if getattr(last, "tool_calls", None):
        print(f"[after_model]    model requested tools: {last.tool_calls}")
    return None


@after_agent
def log_agent_end(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    print(f"[after_agent]    final reply: {state['messages'][-1].content!r}")
    print("=" * 60)
    return None


# ---------------------------------------------------------------------------
# Application middleware
# ---------------------------------------------------------------------------
@wrap_model_call
def state_based_model(
        request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Select a model based on conversation length."""
    message_count = len(request.messages)
    chosen = "large_model" if message_count > 10 else "standard_model"
    print(f"[state_based_model]   {message_count} messages -> {chosen}")

    if message_count > 10:
        model = large_model  # long conversation - larger context window
    else:
        model = standard_model  # short conversation - efficient model

    return handler(request.override(model=model))


@dynamic_prompt
def user_language_prompt(request: ModelRequest) -> str:
    """Generate system prompt based on user language."""
    ctx = request.runtime.context or UserContext()
    print(f"[user_language_prompt] user_language={ctx.user_language!r}")
    if ctx.user_language == "Japanese":
        return JAPANESE_PROMPT
    return f"{BASE_PROMPT} Respond in {ctx.user_language}."


@wrap_model_call
def dynamic_tool_call(
        request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Limit tools based on runtime context (tools must be registered on create_agent)."""
    user_role = request.runtime.context.user_role
    print(
        f"[dynamic_tool_call]    user_role={user_role!r} -> "
        f"{'all registered tools' if user_role == 'internal' else 'web_search only'}"
    )

    if user_role != "internal":
        request = request.override(tools=[web_search])  # external: web search only

    return handler(request)


# Middleware order matters: logging hooks first, then state_based_model
# (outermost), user_language_prompt (system prompt), dynamic_tool_call
# (tool filtering) — executed in the order given.
agent = create_agent(
    model=standard_model,
    tools=[web_search, sql_db_list_tables, sql_db_schema, sql_db_query],
    middleware=[
        # logging
        log_agent_start,
        log_before_model,
        log_after_model,
        log_agent_end,
        # application logic
        state_based_model,
        user_language_prompt,
        dynamic_tool_call,
    ],
    system_prompt=BASE_PROMPT,
    context_schema=UserContext,
)

if __name__ == "__main__":
    # 1. Short English run -> standard_model, no tool calls needed
    response = agent.invoke(
        {"messages": [HumanMessage(content="Today is a rainy day and can you recommender a playlist for this vibe?")]},
        context=UserContext(),
    )
    print(response["messages"][-1].content)
    print(response["messages"][-1].response_metadata.get("model_name"))

    # 2. Long run (12 messages > 10) -> large_model + visible SQL tool calls
    long_chat = [
        HumanMessage(content="We're planning a corporate party for 80 people."),
        AIMessage(content="Got it — what's the vibe?"),
        HumanMessage(content="Upbeat, dance-friendly, mostly 90s and 2000s."),
        AIMessage(content="Any tempo preference?"),
        HumanMessage(content="Keep it between 110 and 130 bpm."),
        AIMessage(content="How long should the dance set be?"),
        HumanMessage(content="About two hours. can you give me a playlist?"),
    ]
    response = agent.invoke({"messages": long_chat}, context=UserContext(name="Smith"))
    print(response["messages"][-1].content)
    print(response["messages"][-1].response_metadata.get("model_name"))

    # 3. Japanese user -> JAPANESE_PROMPT branch fires
    response = agent.invoke(
        {"messages": [HumanMessage(content="データベースには何人のアーティストがいますか？")]},
        context=UserContext(name="Yamada", user_language="Japanese"),
    )
    print(response["messages"][-1].content)

    # 4. External user -> web_search ONLY (ask a web question, not a DB question)
    response = agent.invoke(
        {"messages": [HumanMessage(content="What's the average hourly rate for a wedding DJ in Austin?")]},
        context=UserContext(user_role="external"),
    )
    print(response["messages"][-1].content)
