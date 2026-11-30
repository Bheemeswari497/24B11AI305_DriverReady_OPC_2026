# DriveReady OPC 2026 – 6-Day AI Agent Development

## Project Overview

This repository documents a six-day hands-on learning journey in AI agent development. Each day builds on the previous concepts, progressing from basic LLM-powered assistants to tool-using agents, retrieval-augmented generation (RAG), and conditional workflows with LangGraph.

The projects use practical student-focused scenarios, including event assistance and hackathon team coordination.

## Learning Objectives

- Understand how LLM-powered assistants are designed.
- Create clear system prompts and structured agent instructions.
- Connect agents to tools and external services.
- Use structured data models for reliable outputs.
- Build a vector-based knowledge retrieval workflow.
- Design intent classification and conditional routing with LangGraph.

## Technology Stack

- **Language:** Python
- **LLM Providers:** Groq and Google Gemini
- **Agent Frameworks:** LangChain and LangGraph
- **Structured Outputs:** Pydantic
- **RAG / Vector Store:** ChromaDB
- **Embeddings:** Hugging Face Sentence Transformers
- **Data Handling:** CSV and Google Sheets integration concepts
- **Development Environment:** Google Colab and Visual Studio Code
- **Version Control:** Git and GitHub

## Day-wise Work Summary

### Day 1 – Introduction to AI Agents

**Focus:** Build a basic LLM-powered assistant.

- Created a conversational assistant for a home bakery scenario.
- Connected an LLM using LangChain and Groq.
- Practiced prompt design and assistant behavior instructions.
- Explored prompt guard concepts for safer responses.

**Key Learning:** LLM connection, prompt engineering, and basic conversational agent design.

### Day 2 – UniFest AI: Events and Clubs Assistant

**Focus:** Create a student-focused assistant.

- Customized the reference task into a university events and clubs assistant.
- Designed responses for event, club, and student registration queries.
- Practiced connecting a language model to an assistant workflow.
- Organized the assistant around a practical campus use case.

**Key Learning:** Use-case customization, conversational design, and LLM integration.

### Day 3 – HackMate AI: Hackathon Coordination Assistant

**Focus:** Support student volunteers with hackathon coordination.

- Customized the assistant for hackathon team coordination.
- Prepared polite WhatsApp reminder and follow-up message drafts.
- Added support for team coordination questions.
- Worked with CSV-based test examples.
- Explored conversational memory and agent interaction.

**Key Learning:** Agent workflows, message drafting, test cases, and conversational memory.

### Day 4 – HackMate AI: Tools and Structured Data

**Focus:** Build an assistant that can use tools and structured information.

- Created tools for team search, reminder drafting, and team update logging.
- Used Pydantic models to define structured team information.
- Explored Google Sheets integration for recording coordination data.
- Practiced inspecting agent execution traces.

**Key Learning:** Tool calling, Pydantic structured outputs, external data integration concepts, and agent tracing.

**Implementation note:** Google Sheets authentication and end-to-end write verification should be completed in the development environment before describing the integration as fully operational.

### Day 5 – HackMate AI: RAG-Based Coordination Assistant

**Focus:** Retrieve relevant information from a knowledge base.

- Prepared a HackMate knowledge base with coordination guidance.
- Used Hugging Face sentence-transformer embeddings.
- Stored and retrieved information using ChromaDB.
- Created a retrieval tool for HackMate-related questions.
- Added a refusal approach for questions not supported by the knowledge base.
- Prepared retrieval and unknown-question evaluation tests.
- Explored conversation memory using LangGraph checkpointing.

**Key Learning:** Embeddings, vector databases, semantic retrieval, RAG, grounding, and evaluation.

### Day 6 – HackMate AI: Intent-Based Workflow with LangGraph

**Focus:** Classify user requests and route them to the correct workflow.

- Defined workflow state using `TypedDict`.
- Created a Pydantic structured intent classifier.
- Built three workflow branches: `search`, `coordinate`, and `other`.
- Created tools for demo team search, reminder drafting, and temporary team update logging.
- Connected LangChain agents to a LangGraph `StateGraph`.
- Added conditional edges and compiled the workflow.
- Prepared a workflow graph diagram and sample test inputs.

**Key Learning:** Structured intent classification, graph state, nodes, conditional routing, and workflow orchestration.

## Repository Structure

```text
24B11AI305_DriveReady_OPC_2026/
├── Day-1/
│   ├── agenticday1_py.py
│   └── README.md
├── Day-2/
│   ├── ai_agent_festday2.py
│   └── README.md
├── Day-3/
│   ├── Task3.py
│   ├── test.csv
│   └── README.md
├── Day-4/
│   ├── task4_py.py
│   ├── team_messages.csv
│   └── README.md
├── Day-5/
│   ├── task.py
│   └── README.md
├── Day-6/
│   ├── task.py
│   ├── README.md
│   └── workflow_graph.png
└── README.md
```

*File names may differ slightly depending on the final files committed for each day. Keep the repository structure synchronized with the actual folders.*

## Setup and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Bheemeswari497/24B11AI305_DriveReady_OPC_2026.git
cd 24B11AI305_DriveReady_OPC_2026
```

### 2. Open the required day folder

Choose the `Day-1` to `Day-6` folder and open its Python file or notebook in Google Colab or Visual Studio Code.

### 3. Install dependencies

Install the packages listed in the relevant day's code or README. For example, the Day-6 workflow uses:

```bash
pip install -U langchain langchain-core langchain-groq langgraph pydantic
```

Day-specific dependencies may differ.

### 4. Configure API credentials securely

- Add the required API key through Google Colab Secrets or environment variables.
- Use the exact secret name expected by that day's code, such as `GROQ_API_KEY` or `GOOGLE_API_KEY`.
- Never hardcode API keys in source files.
- Never commit `.env` files, credentials, or private tokens.

### 5. Run and verify

- Execute the code in order.
- Check that dependencies and API connections initialize successfully.
- Run the sample inputs and evaluation tests provided for that day.
- Record any remaining integration or testing limitations accurately.

## Skills Gained

- Python-based AI application development
- Prompt engineering and LLM integration
- LangChain tools and agents
- Pydantic structured output
- CSV and external data integration concepts
- Embeddings and vector databases
- Retrieval-Augmented Generation (RAG)
- LangGraph state management and conditional routing
- Testing, debugging, and GitHub project organization

## Security and Data Notes

- API credentials must be stored in Colab Secrets or environment variables.
- Demo team records are sample data and must not be treated as actual event records.
- Reminder tools create drafts; they do not send WhatsApp messages.
- Temporary update tools do not automatically update a live Google Sheet.
- Verify all external integrations and test results before claiming they are operational.

## Overall Outcome

Across six days, the work progresses from a basic conversational assistant to a multi-branch, tool-enabled AI workflow. The tasks provide practical experience with LLM integration, agent tools, structured outputs, RAG, and LangGraph orchestration through student-focused use cases.

