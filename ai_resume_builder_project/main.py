from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Optional, List, Dict ,Any
from typing_extensions import NotRequired
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver, Checkpoint, CheckpointTuple
from pydantic import EmailStr
from datetime import datetime, timezone
from pymongo import MongoClient, ReturnDocument
from bson import ObjectId
import os
from dotenv import load_dotenv
load_dotenv()


class MongoCheckpointer(BaseCheckpointSaver):
    def __init__(self, uri: str, db_name: str = "resume_ai", collection: str = "states"):
        self.client = MongoClient(uri)
        self.collection = self.client[db_name][collection]

    def get(self, config: Dict[str, Any]) -> Optional[Checkpoint]:
        user_id = config["configurable"]["user_id"]
        thread_id = config["configurable"]["thread_id"]
        doc = self.collection.find_one({"user_id": user_id, "thread_id": thread_id})
        if doc:
            return {"config": config, "checkpoint": doc["state"], "metadata": {"updated_at": doc["updated_at"]}}
        return None

    def put(self, config: Dict[str, Any], checkpoint: Checkpoint) -> None:
        user_id = config["configurable"]["user_id"]
        thread_id = config["configurable"]["thread_id"]
        print(f"[MongoCheckpointer.put] user_id={user_id} thread_id={thread_id}")  # debug
        self.collection.update_one(
            {"user_id": user_id, "thread_id": thread_id},
            {"$set": {"state": checkpoint, "updated_at": datetime.now(timezone.utc)}},
            upsert=True
        )

    def get_tuple(self, config: Dict[str, Any]) -> Optional[CheckpointTuple]:
        cp = self.get(config)
        if cp is None:
            return None
        return CheckpointTuple(config=config, checkpoint=cp["checkpoint"], metadata=cp["metadata"], parent=None)

    def get_next_version(self, config: Dict[str, Any]) -> str:
        # We can just use a simple timestamp or increment
        return str(datetime.now().timestamp())


class PersonalInfo(TypedDict, total=False):
    name: Optional[str]
    professionalTitle: Optional[str]
    phone: Optional[str]
    email: Optional[EmailStr]
    website: Optional[str]
    photo: Optional[str]
    address: Optional[str]
    city: Optional[str]
    language: Optional[str]

class Education(TypedDict, total=False):
    degreeName: Optional[str]
    issueDate: Optional[str]
    organizationName: Optional[str]
    grade: Optional[str]

class Experience(TypedDict, total=False):
    jobTitle: Optional[str]
    jobDescription: Optional[str]
    company: Optional[str]
    startDate: Optional[str]
    endDate: Optional[str]
    currentJob: Optional[bool]

class Skill(TypedDict, total=False):
    name: Optional[str]
    level: Optional[str]  # Beginner, Intermediate, Advanced

class Project(TypedDict, total=False):
    projectTitle: Optional[str]
    description: Optional[str]
    role: Optional[str]
    technologies: Optional[List[str]]
    projectUrl: Optional[str]
    startDate: Optional[str]
    endDate: Optional[str]

class Certification(TypedDict, total=False):
    name: Optional[str]
    issuingOrganization: Optional[str]
    issueDate: Optional[str]
    expiryDate: Optional[str]
    credentialId: Optional[str]
    credentialUrl: Optional[str]

# 🚀 LangGraph state
class ResumeState(TypedDict, total=False):
    # Core Resume Sections
    personalInfo: Optional[PersonalInfo]
    socialMedia: Optional[Dict[str, Optional[str]]]
    education: Optional[List[Education]]
    skills: Optional[List[Skill]]
    experience: Optional[List[Experience]]
    projects: Optional[List[Project]]
    certifications: Optional[List[Certification]]
    
    # Extra Info
    additionalInfo: Optional[str]
    whySelectYou: Optional[str]
    howProvideBenefit: Optional[str]
    summary: Optional[str]
    objectives: Optional[str]
    
    # Conversation / Process Tracking
    step: str                        # e.g., "collecting_personalInfo"
    pending_field: Optional[str]     # current field being asked
    conversation: NotRequired[List[str]]  # conversation history
    completed: bool                  # whether resume is finished


llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=os.getenv("GEMINI_API_KEY"))


def collect_info(state: ResumeState) -> ResumeState:
    field = state.get("pending_field")
    if not field:
        return state  # Nothing to collect

    prompt_map = {
        "personalInfo": "Collect personal information including name, professional title, phone, email, website, photo URL, address, city, and language.",
        "education": "Collect education details including degree name, issue date, organization name, and grade.",
        "experience": "Collect work experience details including job title, job description, company, start date, end date, and if it's a current job.",
        "skills": "Collect skills including skill name and proficiency level (Beginner, Intermediate, Advanced).",
        "projects": "Collect project details including project title, description, role, technologies used, project URL, start date, and end date.",
        "certifications": "Collect certification details including name, issuing organization, issue date, expiry date, credential ID, and credential URL."
    }

    prompt = prompt_map.get(field)
    if not prompt:
        return state  # Unknown field

    # Generate the prompt for the LLM
    conversation_history = "\n".join(state.get("conversation", []))
    full_prompt = f"{conversation_history}\n\n{prompt}\nPlease provide the information in JSON format."

    response = llm(full_prompt)

    try:
        import json
        collected_data = json.loads(response)
        if field in ["education", "experience", "skills", "projects", "certifications"]:
            if state.get(field) is None:
                state[field] = []
            state[field].append(collected_data)
        else:
            state[field] = collected_data
    except Exception as e:
        print(f"Error parsing LLM response: {e}")

    # Clear pending field after collection
    state["pending_field"] = None
    return state


# Replace/augment previous checkpointer approaches with a Mongo-backed store for threads
class MongoMemory:
    def __init__(self, uri: str, db_name: str = "resume_ai", collection: str = "states"):
        print(f"[MongoMemory.__init__] uri={uri} db={db_name} coll={collection}")
        self.client = MongoClient(uri)
        self.collection = self.client[db_name][collection]

    def get_next_version(self, config: Dict[str, Any]) -> str:
        # required by langgraph internals
        return str(datetime.now(timezone.utc).timestamp())

    def create_new_thread(self, user_id: str, initial_state: Dict[str, Any]) -> str:
        print(f"[MongoMemory.create_new_thread] user_id={user_id}")
        """Create a new thread doc in Mongo and return the ObjectId as string."""
        doc = {
            "user_id": user_id,
            "state": initial_state or {},
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        }
        res = self.collection.insert_one(doc)
        return str(res.inserted_id)

    def load_state(self, user_id: str, thread_id: str) -> Dict[str, Any]:
        print(f"[MongoMemory.load_state] user_id={user_id} thread_id={thread_id}")
        """Load state by ObjectId (thread_id) and user_id."""
        try:
            _id = ObjectId(thread_id)
        except Exception:
            return {}
        doc = self.collection.find_one({"_id": _id, "user_id": user_id})
        if doc:
            return doc.get("state", {})
        return {}

    def save_state(self, user_id: str, thread_id: str, state: Dict[str, Any]):
        print(f"[MongoMemory.save_state] user_id={user_id} thread_id={thread_id} state_keys={list(state.keys())}")
        """Save the state for a thread (by ObjectId)."""
        try:
            _id = ObjectId(thread_id)
        except Exception:
            return
        self.collection.update_one(
            {"_id": _id, "user_id": user_id},
            {"$set": {"state": state, "updated_at": datetime.now(timezone.utc)}},
            upsert=True,
        )

    def reset_state(self, user_id: str, thread_id: str):
        print(f"[MongoMemory.reset_state] user_id={user_id} thread_id={thread_id}")
        try:
            _id = ObjectId(thread_id)
        except Exception:
            return
        self.collection.delete_one({"_id": _id, "user_id": user_id})

# Build your state graph as before
builder = StateGraph(ResumeState)

builder.add_node("personal_info", collect_info)


builder.add_edge(START, "personal_info")

builder.add_edge("personal_info", END)

# Short-term in-thread checkpointer (keeps transient graph execution state)
within_thread_memory = MemorySaver()

# Long-term across-thread store in MongoDB (thread documents)
across_thread_memory = MongoMemory(uri=os.getenv("MONGODB_URI"))

# Compile graph using the in-thread checkpointer and Mongo store
graph = builder.compile(checkpointer=within_thread_memory, store=across_thread_memory)



if __name__ == "__main__":
    # Ask for user id at runtime
    user_id = input("Enter your user id (e.g. email): ").strip() or "anonymous"

    # Create a new thread document in MongoDB; thread_id will be the inserted ObjectId string
    thread_id = across_thread_memory.create_new_thread(user_id, {})

    print(f"👋 Welcome to Resume AI Assistant! Thread id: {thread_id}\nType 'exit' to finish.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Goodbye! Resume saved in MongoDB.")
            break

        # Load current state from Mongo
        state = across_thread_memory.load_state(user_id, thread_id) or {}

        # Merge user input into conversation history
        if "conversation" not in state:
            state["conversation"] = []
        state["conversation"].append(f"USER: {user_input}")

        # Run the graph with proper config (user_id + thread_id as returned by Mongo)
        updated_state = graph.invoke(state, config={"configurable": {"user_id": user_id, "thread_id": thread_id}})

        # Save updated state back to Mongo
        across_thread_memory.save_state(user_id, thread_id, updated_state)

        # display the final state that all tool updates have made
        print("=====================================================")
        print(f"Current Step: {updated_state.get('step')}")
        print("=====================================================")
        print(f"Current State: {updated_state}")


        # # Display assistant response
        # print(f"AI: Step = {updated_state.get('step')}")
        # if updated_state.get("summary"):
        #     print(f"AI Summary: {updated_state['summary']}")