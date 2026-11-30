from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.messages import HumanMessage
from langchain.tools import ToolRuntime, tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()

MAILBOX = {
    "m1": {
        "from": "alice@yourcompany.com",
        "subject": "Q3 report review",
        "body": "Hi Seán, could you review the Q3 numbers before Friday? Alice.",
        "unread": True,
    },
    "m2": {
        "from": "john@external-client.com",
        "subject": "Meeting tomorrow",
        "body": "Hi Seán, I'm going to be late for our meeting tomorrow. "
        "Can we reschedule? Best, John.",
        "unread": True,
    },
}

ALLOWED_SENDERS = {"alice@yourcompany.com"}
HELD_DRAFTS: list[dict] = []  # drafts parked on hold


@dataclass
class MailboxContext:
    owner_name: str
    owner_address: str


SYSTEM_PROMPT = (
    "You are an email assistant. Get the owner's details with get_owner_profile. "
    "When asked to check email: call read_unread_emails and get_allowlist.\n"
    "For each unread email from an allowlisted sender, draft a brief professional "
    "reply signed off with the owner's name, then submit it with review_draft. "
    "The owner's typed answer comes back as the tool result — follow it: if they "
    "approve, send with send_email; if they give changes, revise and submit with "
    "review_draft again; if they want to hold, save it with hold_draft and confirm."
    "\nFor an unread email from a sender NOT on the allowlist, do not draft "
    "anything — call ask_user to ask what to do, then follow the answer "
    "(update_allowlist only when the owner asks for it).\n"
    "NEVER call send_email unless the owner approved that exact draft through "
    "review_draft. When reminding the owner, mention held drafts via hold_draft's list."
)


@tool
def get_owner_profile(runtime: ToolRuntime[MailboxContext]) -> str:
    """Get the mailbox owner's name and email address."""
    ctx = runtime.context
    return f"Owner: {ctx.owner_name} <{ctx.owner_address}>"


@tool
def read_unread_emails() -> str:
    """Read all unread emails and mark them as read."""
    unread = [e for e in MAILBOX.values() if e["unread"]]
    for email in unread:
        email["unread"] = False
    if not unread:
        return "No unread emails."
    return "\n\n".join(
        f"From: {e['from']}\nSubject: {e['subject']}\n{e['body']}" for e in unread
    )


@tool
def get_allowlist() -> str:
    """Get the list of senders the assistant may auto-draft replies for."""
    return ", ".join(sorted(ALLOWED_SENDERS)) or "(empty)"


@tool
def update_allowlist(address: str, action: str) -> str:
    """Add or remove a sender from the auto-draft allowlist. action is 'add' or 'remove'."""
    if action == "add":
        ALLOWED_SENDERS.add(address)
    elif action == "remove":
        ALLOWED_SENDERS.discard(address)
    else:
        return f"Unknown action '{action}'. Use 'add' or 'remove'."
    return "Allowlist now: " + (", ".join(sorted(ALLOWED_SENDERS)) or "(empty)")


@tool
def review_draft(to: str, subject: str, body: str) -> str:
    """Show a drafted email to the owner for review and wait for their answer.

    The owner's typed answer is returned as the result. Never call send_email
    without their approval here first.
    """
    # Never executes: the owner's typed answer IS the tool result (respond decision).
    return ""


@tool
def ask_user(question: str) -> str:
    """Ask the owner a question and wait for their typed answer."""
    return ""  # never executes: the owner's answer is the tool result


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email. Only call after the owner approved the draft via review_draft."""
    print(
        f"\n--- EMAIL SENT ---\nTo: {to}\nSubject: {subject}\n\n{body}\n------------------"
    )
    return "Email sent."


@tool
def hold_draft(action: str, to: str = "", subject: str = "", body: str = "") -> str:
    """Add or remove a draft from the held list. action is 'add' or 'remove'.

    For 'remove', pass the to/subject of the held draft being released
    (e.g. because the owner just approved sending it).
    """
    if action == "add":
        HELD_DRAFTS.append({"to": to, "subject": subject, "body": body})
    elif action == "remove":
        HELD_DRAFTS[:] = [d for d in HELD_DRAFTS if d["to"] != to]
    else:
        return f"Unknown action '{action}'."
    return "Held drafts: " + (
        "; ".join(f"{d['to']} | {d['subject']}" for d in HELD_DRAFTS) or "(none)"
    )


agent = create_agent(
    model=ChatGroq(model="qwen/qwen3.8-27b", temperature=0),
    tools=[
        get_owner_profile,
        read_unread_emails,
        get_allowlist,
        update_allowlist,
        review_draft,
        ask_user,
        send_email,
        hold_draft,
    ],
    context_schema=MailboxContext,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                # Human-in-the-loop points: the owner's typed answer is passed
                # through verbatim with a `respond` decision, and the agent
                # decides what it means. No phrase matching anywhere.
                "review_draft": {"allowed_decisions": ["respond"]},
                "ask_user": {"allowed_decisions": ["respond"]},
                "read_unread_emails": False,
                "get_allowlist": False,
                "update_allowlist": False,
                "send_email": False,
                "hold_draft": False,
            },
            description_prefix="Owner input needed",
            interrupt_mode="per_call",
        ),
    ],
)


def collect_decision(interrupt) -> dict:
    """Print the pending ask and return the owner's typed answer verbatim."""
    value = interrupt.value
    print(f"\n=== {value['name']} ===")
    for key, arg in value["args"].items():
        print(f"{key}: {arg}")
    return {"type": "respond", "message": input("\nYou: ")}


def print_state(agent, config: dict) -> None:
    values = agent.get_state(config).values
    print("\n--- State ---")
    for msg in values.get("messages", []):
        print(f"[{msg.type}] {msg.content if isinstance(msg.content, str) else ''}")
    print("-------------\n")


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "email-thread-1"}}
    context = MailboxContext(owner_name="Seán", owner_address="sean@yourcompany.com")
    print("Email assistant ready. Try: 'check my email'. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break

        if HELD_DRAFTS:
            print("\n[Reminder] Held drafts:")
            for d in HELD_DRAFTS:
                print(f"  - To {d['to']} | {d['subject']}")
            print()

        response = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
            context=context,
            version="v2",
        )

        while response.interrupts:
            decisions = {
                interrupt.id: collect_decision(interrupt)
                for interrupt in response.interrupts
            }
            response = agent.invoke(
                Command(resume=decisions),
                config=config,
                context=context,
                version="v2",
            )

        print(f"\nAssistant: {response.value['messages'][-1].content}")
        print_state(agent, config)
