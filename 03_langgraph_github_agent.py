from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AnyMessage
from langgraph.graph import MessagesState, StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain.schema import HumanMessage
from typing import Annotated
import requests

from dotenv import load_dotenv
import os
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash",google_api_key=os.getenv("GEMINI_API_KEY"))

class State(MessagesState):
    user: str
    followers: list
    repos: list
    messages: Annotated[list[AnyMessage], add_messages]


def get_github_user_followers(state: State) -> State:
    
    """
    Tool to get the followers of a GitHub user. 

    Args:
        user (str): The GitHub username.

    Returns:
        List: The followers of the GitHub user.
    """
    # print(state)
    state["user"] = "alihassan-coder"
    userName: str = state["user"]
    response = requests.get(
        f"https://api.github.com/users/{userName}/followers")
    followers = response.json()
    # print(followers)
    return {"followers": followers}



def get_github_user_repos(state: State) -> State:
    """
    Tool to get the repositories of a GitHub user. 

    Args:
        user (str): The GitHub username.

    Returns:
        List: The repositories of the GitHub user.
    """
    # print(state)
    state["user"] = "alihassan-coder"
    userName: str = state["user"]
    response = requests.get(f"https://api.github.com/users/{userName}/repos")
    repos = response.json()
    # print(repos)
    return {"repos": repos}


def get_github_user_info(state: State) -> State:
    """
    Tool to get the information of a GitHub user. 

    Args:
        user (str): The GitHub username.

    Returns:
        Dict: The information of the GitHub user.
    """
    # print(state)
    state["user"] = "alihassan-coder"
    response = requests.get(f"https://api.github.com/users/{state['user']}")
    user_info = response.json()
    # print(user_info)
    return {"user": user_info}


builder =  StateGraph(State)
builder.add_node("get_github_user_followers", get_github_user_followers)
builder.add_node("get_github_user_repos", get_github_user_repos)
builder.add_node("get_github_user_info", get_github_user_info)

builder.add_edge(START, "get_github_user_info")
builder.add_edge("get_github_user_info", "get_github_user_followers")
builder.add_edge("get_github_user_followers", "get_github_user_repos")
builder.add_edge("get_github_user_repos", END)


memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

result = graph.invoke(HumanMessage(content="I'm struggling with math."),{
        "configurable": {
            "thread_id": "1234",
        }
    })

print("this is final state",State)

print("this is result",result)
