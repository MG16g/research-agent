import sys
from langchain_core.messages import HumanMessage
from agent import research_agent

if __name__== "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "What is the latest version of langgraph?"

    result = research_agent.invoke({"messages":[HumanMessage(content=question)]})

    print("\n--- STEP-BY-STEP ---")
    for m in result["messages"]:
        print(f"[{type(m).__name__}] {str(m.content)[:200]}")

    print("\n--- FINAL ANSWER ---")
    print(result["messages"][-1].content)

    