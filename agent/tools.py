
from langchain.tools import tool
from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv()  # loads .env into os.environ


tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return str(e)


@tool
def web_search(query: str) -> str:
    """Search the web for information"""
    res = tavily.search(query=query, max_results=3)
    return str(res["results"])
