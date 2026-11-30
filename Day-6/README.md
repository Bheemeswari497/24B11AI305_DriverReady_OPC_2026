# HackMate AI – Day 6

## Project Overview
HackMate AI is a demo hackathon coordination assistant built with LangChain and LangGraph. It classifies a user's message and routes it to the appropriate workflow branch.

## Day 6 Objective
Build a state-based workflow with intent classification and conditional routing.

## Workflow
1. **Classify** – identify the user's intent.
2. **Search** – look up a team in illustrative demo records.
3. **Coordinate** – draft a reminder or record a user-provided team update.
4. **Other** – respond to greetings and general messages.
5. **End** – return the response.

## Technology Stack
- Python
- LangChain and LangChain Groq
- LangGraph
- Pydantic
- Groq API
- Google Colab

## Features
- Structured intent classification using Pydantic.
- LangGraph `StateGraph` with conditional routing.
- Demo team search tool.
- WhatsApp reminder drafting tool (draft only; does not send).
- Temporary in-memory team update tool.
- Groq-powered agent responses.

## Demo Data Notice
Team IDs and team details in `task.py` are illustrative sample data only, not actual hackathon records. Updates are stored only in temporary notebook memory. This project does not send WhatsApp messages or update a live Google Sheet.

## Setup in Google Colab
1. Open a new Google Colab notebook.
2. Add a Colab Secret named `GROQ_API_KEY`.
3. Enable Notebook access for that secret.
4. Install dependencies:

```python
!pip install -q -U langchain langchain-core langchain-groq langgraph pydantic
```

5. Copy the contents of `task.py` into a Colab cell and run it.

## Example Inputs
- `Find team DEMO-001`
- `Draft a payment reminder for AI Innovators. Purpose: payment confirmation. Deadline: 5 December 2026`
- `Hello HackMate!`
- `Record that DEMO-002 requested a follow-up`

## Repository Structure

```text
Day-6/
├── task.py
├── README.md
└── workflow_graph.png
```

## Testing Status
Code prepared for execution. Run it in Google Colab and verify the Groq connection, intent classification, tool calls, and workflow routing before marking the task as fully tested.

## Learning Outcomes
- Creating structured output models with Pydantic.
- Defining LangGraph state and nodes.
- Building conditional edges.
- Connecting LangChain agents to a LangGraph workflow.
- Creating and testing an intent-based AI workflow.
