# LangChain + LangGraph AI Research Assistant

A **modern AI assistant system** built using **LangChain, LangGraph, FastAPI, and RAG (Retrieval Augmented Generation)**.

This project demonstrates how to build a **ChatGPT-style AI application** that can:

* search internal documents
* remember context
* use tools
* answer questions using a knowledge base

The system architecture is inspired by modern AI systems such as **Perplexity AI and OpenAI Assistants**.

---

# Features

## AI Chat Interface

A modern chat UI that allows users to interact with the AI assistant through a web browser.

Features:

* Chat-style conversation
* Enter key to send messages
* Loading indicator
* Dark modern interface

---

## Retrieval Augmented Generation (RAG)

The assistant can search documents before answering questions.

Documents are converted into embeddings and stored inside a **FAISS vector database**.

Pipeline:

User Question
↓
Vector Search
↓
Relevant Documents
↓
LLM Reasoning
↓
Final Answer

Supported document types:

* PDF
* TXT
* Markdown

Documents are stored inside:

```
docs/
```

They are automatically indexed when the server starts.

---

## Persistent Vector Database

The system uses **FAISS** to store embeddings.

The vector index is saved locally so documents do not need to be reprocessed on every restart.

Stored in:

```
vectorstore/
```

Files created:

```
index.faiss
index.pkl
```

Startup process:

1. If index exists → load immediately
2. If not → build vector database from docs folder

---

## Memory System

The assistant stores conversation knowledge using vector memory.

This allows it to remember context between questions.

Example:

User: My name is Santosh
User: What is my name?

AI remembers the previous conversation.

---

## Tool System

The assistant can use external tools when needed.

Example tools:

* Calculator
* Web Search (optional)

This allows the system to perform tasks beyond simple text generation.

---

## LangGraph Workflow

The project uses **LangGraph** to control the reasoning workflow.

Graph architecture:

```
User Question
      ↓
Planner Node
      ↓
Document Retrieval
      ↓
Tool Execution
      ↓
LLM Reasoning
      ↓
Final Response
```

LangGraph enables structured AI pipelines and multi-step reasoning.

---

# Technology Stack

Core Technologies:

* LangChain
* LangGraph
* FastAPI
* FAISS Vector Database
* Sentence Transformers
* HuggingFace Embeddings

LLM Provider:

* Llama 3 (via Groq API)

Frontend:

* HTML
* CSS
* JavaScript

---

# Project Structure

```
langchain_langgraph_demo
│
├ agent
│   ├ graph.py        # LangGraph workflow
│   ├ rag.py          # RAG document retrieval
│   ├ memory.py       # conversation memory
│   └ tools.py        # AI tools
│
├ docs                # knowledge base documents
│
├ ui
│   └ index.html      # web chat interface
│
├ vectorstore         # FAISS vector database
│
├ app.py              # FastAPI server
├ requirements.txt
└ README.md
```

---

# Installation

Create a virtual environment:

```
python -m venv .venv
```

Activate environment:

Windows:

```
.venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file or set environment variables.

Example:

```
GROQ_API_KEY=your_api_key
```

for web search:

```
TAVILY_API_KEY=your_api_key
```

---

# Running the Application

Start the FastAPI server:

```
uvicorn app:app --reload
```

Server runs at:

```
http://127.0.0.1:8000
```

Open the browser and start chatting with the AI assistant.

---

# Adding Documents

Place documents inside:

```
docs/
```

Example:

```
docs/
   Resume_AIML_Magento.pdf
```

Restart the server and the system will automatically index them.

---

# Example Questions

Try asking:

* Explain LangChain
* Does Santosh know AI/ML
* Compare LangChain and LangGraph

---

# Future Improvements

Possible upgrades:

* Streaming responses like ChatGPT
* Hybrid search (vector + keyword)
* Multi-agent reasoning
* Source citations
* Document upload interface
* React frontend
* Docker deployment

---

# License

MIT License

---

# Author

Santosh

AI experimentation project using LangChain and LangGraph.
