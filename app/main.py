from fastapi import FastAPI
from pydantic import BaseModel
from langgraph.graph import END
from app.agent.adv_react_agent_graph import workflow, OverallState
from langchain_core.messages import HumanMessage
import asyncio


app = FastAPI()



//


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    result: str


@app.post("/query", response_model=QueryResponse)
async def query_agent(request: QueryRequest):
    initial_state: OverallState = {"messages": [HumanMessage(content=request.query)]}

    final_state: OverallState = await workflow.ainvoke(initial_state)

    result = final_state["messages"][-1].content

    return QueryResponse(result=result)
