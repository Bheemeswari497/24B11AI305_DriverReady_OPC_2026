# HackMate AI - Day 6: LangGraph intent routing workflow
import os
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END

# Load Groq API key from Colab Secrets or environment.
key = os.environ.get("GROQ_API_KEY")
if not key:
    try:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")
    except Exception:
        key = None
if not key:
    raise RuntimeError("Add GROQ_API_KEY in Colab Secrets and enable Notebook access.")
os.environ["GROQ_API_KEY"] = key

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.environ["GROQ_API_KEY"]
)
print("HackMate LLM connected successfully!")

# 1. Workflow state and structured intent classifier
class HackMateState(TypedDict):
    message: str
    intent: str
    reply: str

class HackMateIntent(BaseModel):
    intent: Literal["search", "coordinate", "other"] = Field(
        description=(
            "search = find/check team information; "
            "coordinate = draft reminders or record team updates; "
            "other = greetings or unrelated messages"
        )
    )

classifier = llm.with_structured_output(HackMateIntent)

# 2. Illustrative demo data (not real event records)
DEMO_TEAMS = [
    {"team_id": "DEMO-001", "team_name": "AI Innovators",
     "team_lead": "Demo Lead 1", "participation": "interested",
     "payment_status": "not_verified"},
    {"team_id": "DEMO-002", "team_name": "Code Masters",
     "team_lead": "Demo Lead 2", "participation": "needs_follow_up",
     "payment_status": "not_verified"},
    {"team_id": "DEMO-003", "team_name": "Tech Vision",
     "team_lead": "Demo Lead 3", "participation": "not_interested",
     "payment_status": "not_verified"}
]
team_updates = []

@tool
def search_team(team_id: str) -> str:
    """Search illustrative demo team records using a team ID."""
    matches = [t for t in DEMO_TEAMS if t["team_id"].lower() == team_id.lower()]
    return str(matches) if matches else "No matching demo team found."

@tool
def draft_team_reminder(team_name: str, purpose: str, deadline: str) -> str:
    """Draft a polite WhatsApp reminder from supplied details; does not send it."""
    if not team_name.strip() or not purpose.strip() or not deadline.strip():
        return "Please provide team name, reminder purpose, and confirmed deadline."
    return (
        "Draft message (not sent):\n"
        f"Hello {team_name},\n\n"
        f"This is a friendly reminder regarding {purpose}.\n"
        f"Please complete the required action by {deadline}.\n\nThank you!"
    )

@tool
def record_team_update(team_id: str, response: str) -> str:
    """Store a user-provided team update in temporary notebook memory."""
    if not team_id.strip() or not response.strip():
        return "Please provide both team ID and response."
    update = {"team_id": team_id, "response": response}
    team_updates.append(update)
    return f"Demo update recorded in temporary memory: {update}"

# 3. Agent prompts
SEARCH_PROMPT = """
You are HackMate AI's Team Search Assistant.
Use search_team to find team information. Ask for a team ID if missing.
Only show information returned by the tool. These are illustrative demo records,
not real event records. Never invent team details or claim payment/email status
is verified. If no team is found, say so. Keep responses concise.
"""

COORDINATE_PROMPT = """
You are HackMate AI's Coordination Assistant.
Help volunteers draft polite reminders and record team response updates.
Use tools when appropriate. Ask for missing information. Never invent deadlines.
Never claim a message was sent or an external tracker was updated.
Only record details explicitly supplied by the user. Keep responses concise.
"""

search_agent = create_agent(
    model=llm, tools=[search_team], system_prompt=SEARCH_PROMPT
)
coordination_agent = create_agent(
    model=llm,
    tools=[draft_team_reminder, record_team_update],
    system_prompt=COORDINATE_PROMPT
)

# 4. Workflow nodes
def classify(state: HackMateState) -> dict:
    message = state["message"].lower().strip()
    greetings = ["hello", "hi", "hey", "good morning",
                 "good afternoon", "good evening"]
    if any(message == g or message.startswith(g + " ") for g in greetings):
        return {"intent": "other"}
    result = classifier.invoke(state["message"])
    return {"intent": result.intent}

def ask_agent(agent, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return result["messages"][-1].content

def search_node(state: HackMateState) -> dict:
    return {"reply": ask_agent(search_agent, state["message"])}

def coordinate_node(state: HackMateState) -> dict:
    return {"reply": ask_agent(coordination_agent, state["message"])}

def other_node(state: HackMateState) -> dict:
    return {"reply": (
        "Welcome to HackMate AI! I can help search demo team details, "
        "draft reminders, and coordinate team follow-ups. How can I help?"
    )}

# 5. Build and compile LangGraph
def route(state: HackMateState) -> str:
    return state["intent"]

builder = StateGraph(HackMateState)
builder.add_node("classify", classify)
builder.add_node("search", search_node)
builder.add_node("coordinate", coordinate_node)
builder.add_node("other", other_node)
builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify", route,
    {"search": "search", "coordinate": "coordinate", "other": "other"}
)
builder.add_edge("search", END)
builder.add_edge("coordinate", END)
builder.add_edge("other", END)
graph = builder.compile()
print("HackMate workflow graph compiled successfully!")

# 6. Example tests
if __name__ == "__main__":
    tests = [
        "Find team DEMO-001",
        "Draft a payment reminder for AI Innovators. Purpose: payment confirmation. Deadline: 5 December 2026",
        "Hello HackMate!",
        "Record that DEMO-002 requested a follow-up"
    ]
    for message in tests:
        print("\\nUser:", message)
        result = graph.invoke({"message": message})
        print("Intent:", result["intent"])
        print("HackMate:", result["reply"])
        print("-" * 50)
    print("\\nRecorded demo updates:", team_updates)

# In Colab, display the graph with:
# from IPython.display import Image, display
# display(Image(graph.get_graph().draw_mermaid_png()))
