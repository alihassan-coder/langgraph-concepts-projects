from typing import TypedDict, Optional

class ResumeState(TypedDict):
    name: Optional[str]
    email: Optional[str]
    step: str   # current step


import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY")  # put your free API key in .env
)

from langchain_core.prompts import ChatPromptTemplate

def extract_info_with_llm(state: ResumeState, user_input: str) -> ResumeState:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an assistant that extracts structured info."),
        ("human", "Extract the user's name and email if present.\nUser: {user_input}\nReturn JSON like {{'name': ..., 'email': ...}}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"user_input": user_input})
    
    try:
        data = eval(response.content)  # careful: in real code use json.loads
        if data.get("name"):
            state["name"] = data["name"]
        if data.get("email"):
            state["email"] = data["email"]
    except Exception:
        pass

    return state
from langgraph.graph import StateGraph

builder = StateGraph(ResumeState)

# Node: Ask for missing info
def ask_question(state: ResumeState):
    if not state.get("name"):
        question = llm.invoke("Ask the user for their name in a friendly way.")
        print("🤖:", question.content)
    elif not state.get("email"):
        question = llm.invoke(f"Ask {state['name']} for their email in a friendly way.")
        print("🤖:", question.content)
    return state

# Node: Finish
def finish(state: ResumeState):
    if state.get("name") and state.get("email"):
        print(f"✅ Done! Collected info: {state}")
    return state

# Build graph
builder.add_node("ask", ask_question)
builder.add_node("finish", finish)

builder.add_edge("ask", "finish")
builder.set_entry_point("ask")

graph = builder.compile()





state: ResumeState = {"name": None, "email": None, "step": "start"}

# Step 1: Ask name
state = graph.invoke(state)

# User responds
user_input = "Hey, I’m Ali Hassan"
state = extract_info_with_llm(state, user_input)

# Step 2: Ask email
state = graph.invoke(state)

# User responds
user_input = "Sure, reach me at ali@example.com"
state = extract_info_with_llm(state, user_input)

# Step 3: Finish
state = graph.invoke(state)
