from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv
import os
load_dotenv()

llm = ChatGoogleGenerativeAI( model="gemini-1.5-flash", google_api_key=os.getenv("GEMINI_API_KEY"))


class MessagesState(TypedDict):
    messages: Annotated[list, add_messages]
    


def assistant(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

# Build graph
builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant)

builder.add_edge(START, "assistant")
builder.add_edge("assistant", END)

mymemory = MemorySaver()
graph = builder.compile(checkpointer=mymemory)

while True:
    user_input = input("Enter your query: ")
    thread_id = input("Enter thread ID : ")
    config = {"configurable": {"thread_id": thread_id, "user_id": "1"}}
    messages = graph.invoke({"messages": HumanMessage(content=user_input)}, config)
    for m in messages['messages']:
        print(m.content)

