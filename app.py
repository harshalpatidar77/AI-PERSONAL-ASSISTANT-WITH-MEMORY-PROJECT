# AI Personal Assistant with Memory Project 
# Features: Remembers user's name, Remembers hobbies, Remembers favorite programming language 
# Uses LangGraph Memory (InMemorySaver), Uses Streaming (graph.stream), Uses Thread IDs, Can recall past conversation 
from dotenv import load_dotenv 
from typing import Annotated
from typing_extensions import TypedDict 
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver 
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage 
# LOAD ENV 
load_dotenv() 
# LLM 
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
) 
# STATE 
class State(TypedDict):
    messages: Annotated[list, add_messages] 
# CHATBOT NODE 
def chatbot(state: State):    
    response = llm.invoke(
        state["messages"]
    ) 
    return {
        "messages": [response]
    } 
# GRAPH 
builder = StateGraph(State) 
builder.add_node(
    "chatbot",
    chatbot
) 
builder.add_edge(
    START,
    "chatbot"
) 
builder.add_edge(
    "chatbot",
    END
)  
# MEMORY 
memory = InMemorySaver() 
# COMPILE GRAPH 
graph = builder.compile(
    checkpointer=memory
) 
# THREAD CONFIG  
config = {
    "configurable": {
        "thread_id": "user_1"
    }
} 
# CHAT LOOP 
while True: 
    user_input = input("\nYou: ") 
    if user_input.lower() == "exit":
        print("Goodbye!")
        break 
    print("\nAssistant:") 
    for chunk in graph.stream(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
        stream_mode="updates"
    ):
        print(chunk)  

