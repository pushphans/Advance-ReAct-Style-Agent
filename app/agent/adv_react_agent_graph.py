from typing import Annotated, TypedDict
from langchain.messages import AnyMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from app.core.config import settings
from pydantic import BaseModel, Field
from operator import add
from langgraph.types import Send
from app.agent.tools import search_wikipedia
import asyncio


# LLM
llm = init_chat_model(
    model="gpt-4o-mini", model_provider="openai", api_key=settings.OPENAI_API_KEY
)


# OVERALL STATE
class OverallState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    topics: list[str]
    research_report: Annotated[list[str], add]


# WORKER STATE
class WorkerState(TypedDict):
    topic: str


# Structured output and model
class TopicStructure(BaseModel):
    topic: list[str] = Field(
        description="List of specific search topics based on user query."
    )


topic_llm = llm.with_structured_output(schema=TopicStructure)


# Nodes
async def manager_node(state: OverallState) -> OverallState:
    user_message = state["messages"][-1]

    system_message = SystemMessage(
        content="You are a helpful assistant that breaks down user queries into specific search topics."
    )

    response: TopicStructure = await topic_llm.ainvoke([system_message, user_message])

    return {"topics": response.topic}


def spawn_worker(state: OverallState):
    topics = state["topics"]

    tasks = []

    for topic in topics:
        tasks.append(Send(node="worker_node", arg={"topic": topic}))

    return tasks


async def worker_node(state: WorkerState) -> OverallState:
    topic = state["topic"]

    raw_report = await search_wikipedia.ainvoke(topic)

    return {"research_report": [raw_report]}


async def reducer_node(state: OverallState) -> OverallState:
    reports = state["research_report"]
    user_message = state["messages"][-1].content

    system_message = SystemMessage(
        content=f"""You are an assistant that summarizes research reports into a concise summary for user's query : '{user_message}'.
        Here is the research report: {reports}
        """
    )
    human_message = HumanMessage(
        content=f"Here are the research reports: {reports}. Please summarize them into a concise summary."
    )
    response = await llm.ainvoke([system_message, human_message])

    return {"messages": response.content}


graph = StateGraph(state_schema=OverallState)

graph.add_node("manager_node", manager_node)
graph.add_node("worker_node", worker_node)
graph.add_node("reducer_node", reducer_node)


graph.add_edge(START, "manager_node")
graph.add_conditional_edges("manager_node", spawn_worker, ["worker_node"])
graph.add_edge("worker_node", "reducer_node")
graph.add_edge("reducer_node", END)

workflow = graph.compile()


async def run_agent():
    initial_state: OverallState = {
        "messages": [HumanMessage(content="how is apple google doing in tech market?")]
    }

    final_state: OverallState = await workflow.ainvoke(initial_state)

    # print(final_state["messages"][-1].content)
    print(final_state)


asyncio.run(run_agent())
