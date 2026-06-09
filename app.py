import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
import time

# Load environment variables
load_dotenv()
client = Groq()

# ==========================================
# LOAD KNOWLEDGE BASE (TXT FILE)
# ==========================================
def load_knowledge(file_path="knowledge.txt"):
    if not os.path.exists(file_path):
        return "Knowledge base file not found. Please create knowledge.txt."
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

# ==========================================
# RETRIEVE RELEVANT CONTEXT
# ==========================================
def retrieve_context(question, knowledge_text):
    question_words = question.lower().split()
    lines = knowledge_text.split("\n")
    matched_lines = []

    for line in lines:
        line_lower = line.lower()
        if any(word in line_lower for word in question_words):
            matched_lines.append(line)

    return "\n".join(matched_lines)

# ==========================================
# ASK AI
# ==========================================
def ask_ai(question, context):
    prompt = f"""
You are a helpful AI assistant.
You must answer ONLY using the provided knowledge base.
If the answer is not in the knowledge base, say:
"I don't have this information in my knowledge base."

--------------------
KNOWLEDGE BASE:
{context}
--------------------
Question: {question}
Answer:
"""
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# ==========================================
# INITIALIZE MULTI-CHATROOM MEMORY
# ==========================================
# 1. Main storage container for all active chatrooms
if "chat_rooms" not in st.session_state:
    st.session_state.chat_rooms = {
        "Chat Room 1": []  # App starts out with one default room populated
    }

# 2. Tracking string mapping which room the user is currently viewing
if "current_room" not in st.session_state:
    st.session_state.current_room = "Chat Room 1"

knowledge = load_knowledge()

# ==========================================
# SIDEBAR APPLICATION INTERFACE
# ==========================================
with st.sidebar:
    st.title("💬 Chat Management")
    
    # Text input box for custom chatroom names
    new_room_name = st.text_input("New Room Name", placeholder="e.g., Sales Data Chat")
    
    # Button handler to initialize a new dictionary key entry
    if st.button("➕ Create New Chatroom", use_container_width=True):
        if new_room_name.strip() != "":
            name = new_room_name.strip()
            if name not in st.session_state.chat_rooms:
                st.session_state.chat_rooms[name] = []
            st.session_state.current_room = name
            st.rerun() # Forces Streamlit to instantly redraw the updated sidebar
            
    st.write("---")
    st.subheader("Your Chatrooms")
    
    # Radio buttons list out all keys present in the dictionary container
    room_options = list(st.session_state.chat_rooms.keys())
    
    # Find index of currently active room to keep UI choice aligned
    default_index = room_options.index(st.session_state.current_room) if st.session_state.current_room in room_options else 0
    
    selected_room = st.radio(
        "Select Active Session:",
        options=room_options,
        index=default_index
    )
    
    # Update active tracking state if user clicks a different option selection
    if selected_room != st.session_state.current_room:
        st.session_state.current_room = selected_room
        st.rerun()

# ==========================================
# MAIN WINDOW INTERFACE
# ==========================================
st.title(f"🤖 {st.session_state.current_room}")
st.write(f"Active Session Context: `knowledge.txt` tracking module.")

# Extract the message history array mapped specifically to our current_room key string
active_messages = st.session_state.chat_rooms[st.session_state.current_room]

# Replay past chat elements belonging exclusively to this specific selected room
for message in active_messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Process live input responses
if question := st.chat_input("Ask a question..."):
    
    # 1. Append user input payload to the active room array wrapper
    st.session_state.chat_rooms[st.session_state.current_room].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
        
    # 2. Extract contextual lines matching terms found inside input string
    context = retrieve_context(question, knowledge)
    if not context:
        context = "No relevant information found."
        
    with st.spinner("Analyzing Knowledge Base..."):
        answer = ask_ai(question, context)
        
    # 3. Append generated assistant reply payload directly to same active room array
    st.session_state.chat_rooms[st.session_state.current_room].append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)