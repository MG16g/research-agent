from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from agent import research_agent

app = FastAPI(title="Research_Agent_Web")

class QueryRequest(BaseModel):
    question: str


@app.get("/")
def health():
    return{"status": "ok", "message":"Research agent is working"}


@app.post("/research")
def research(req: QueryRequest):
    result =research_agent.invoke({"messages": [HumanMessage(content=req.question)]})
    final_message = result["messages"][-1]
    return{"answer": final_message.content}
