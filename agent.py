from bs4 import BeautifulSoup
import requests
from langchain_core.tools import tool
from ddgs import DDGS
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages


from dotenv import load_dotenv
load_dotenv()


@tool
def web_search(query: str) -> str:
    """search the web for a query and return the results"""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=5))
    if not results:
        return "No results found."
    return "\n\n".join(f"-{r['title']}: {r['body']} (source: {r['href']})" for r in results)


@tool
def read_url(url: str) -> str:
    """Fetch the actual content of a specific webpage, given its URL. Use this after web_search has given you a URL and the search snippet isn't enough detail."""

    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    except requests.RequestException as e:
        return f"something went wrong."

    soup = BeautifulSoup(response.text, "html.parser")
    text = soup.get_text(separator=" ",strip=True)
    return text[:500]

TOOLS =[web_search, read_url]
TOOL_MAP = {t.name: t for t in TOOLS}

llm = ChatGroq(model ="qwen/qwen3.8-27b").bind_tools(TOOLS)


# state
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    iteration : int


# Nodes

def call_model(state: AgentState):
    """Think step: LLM looks at the conversation and decides what to do"""
    response = llm.invoke(state["messages"])
    return {"messages": [response], "iteration": state.get("iteration",0)+1,}

def call_tools(state: AgentState):
    """ACT step: actually run whichever tool(s) the LLM asked for."""
    last_message = state["messages"][-1]
    outputs = []
    for tool_call in last_message.tool_calls:
        fn = TOOL_MAP[tool_call["name"]]
        result = fn.invoke(tool_call["args"])
        outputs.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    return {"messages": outputs}


def should_continue(state: AgentState):
    """DECIDE step: did the LLM ask for a tool, or is it done answering?"""
    last_message = state["messages"][-1]
    if state.get("iteration", 0)>=5:
        return END
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


# graph

graph = StateGraph(AgentState)
graph.add_node("agent", call_model)
graph.add_node("tools", call_tools)

graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools":"tools", END: END})
graph.add_edge("tools", "agent")

research_agent = graph.compile()


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    result = research_agent.invoke(
        {"messages": [HumanMessage(content="What is the latest version of LangGraph?")]}
    )

    print("\n--- FULL TRACE ---")
    for m in result["messages"]:
        print(f"[{type(m).__name__}] {str(m.content)[:200]}")

    print("\n--- FINAL ANSWER ---")
    print(result["messages"][-1].content)


