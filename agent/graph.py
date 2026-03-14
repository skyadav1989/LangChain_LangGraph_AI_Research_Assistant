
import os
from typing import TypedDict
from langgraph.graph import StateGraph
from langchain_groq import ChatGroq
from agent.tools import calculator, web_search
from agent.rag import retrieve
from agent.memory import save_memory, recall_memory, init_memory
from agent.rag import load_vector_db
from dotenv import load_dotenv

load_dotenv() 
load_vector_db()
init_memory()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",  #llama-3.3-70b-versatile
    temperature=0
)

class AgentState(TypedDict):
    question: str
    context: str
    answer: str

def planner(state):

    q = state["question"]

    context = retrieve(q)
    memory = recall_memory(q)

    return {"context": context + "\n" + memory}


def tool_agent(state):

    q = state["question"]
    ctx = state["context"]

    if any(x in q for x in ["+", "-", "*", "/"]):
        calc = calculator.invoke({"expression": q})
        ctx += f"\nCalculation result: {calc}"

    if "search" in q.lower():
        result = web_search.invoke({"query": q})
        ctx += f"\nSearch results: {result}"

    return {"context": ctx}


def reasoning_agent(state):

    q = state["question"]
    ctx = state["context"]

    response = llm.invoke(
        f"""
        Context:
        {ctx}

        Question:
        {q}

        Answer clearly with reasoning.
        """
    )

    save_memory(q + " " + response.content)

    return {"answer": response.content}


def build_graph():

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner)
    graph.add_node("tools", tool_agent)
    graph.add_node("reason", reasoning_agent)

    graph.set_entry_point("planner")

    graph.add_edge("planner", "tools")
    graph.add_edge("tools", "reason")

    graph.set_finish_point("reason")

    return graph.compile()
