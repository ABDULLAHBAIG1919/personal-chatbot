import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
import time
# Import docx to read Word files
from docx import Document 

# Load environment variables
load_dotenv()
client = Groq()

# ==========================================
# LOAD KNOWLEDGE BASE FROM FOLDER (DOCX FILES)
# ==========================================
def load_knowledge_from_folder(folder_path="pdffiles"):
    if not os.path.exists(folder_path):
        return f"Folder '{folder_path}' not found. Please create it and add your documents."
    
    combined_text = []
    
    # Loop through all files in the directory
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".docx"):
            file_path = os.path.join(folder_path, file_name)
            try:
                doc = Document(file_path)
                # Extract text from every paragraph in the document
                file_text = [p.text for p in doc.paragraphs if p.text.strip() != ""]
                combined_text.append(f"--- DOCUMENT: {file_name} ---")
                combined_text.extend(file_text)
            except Exception as e:
                combined_text.append(f"Error reading {file_name}: {str(e)}")
                
    if not combined_text:
        return "No .docx files found in the 'pdffiles' folder."
        
    return "\n".join(combined_text)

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
# ASK AI (WITH ROLLING 5-MESSAGE HISTORY)
# ==========================================
def ask_ai(question, context, chat_history):
    system_prompt = f"""
You are a helpful AI assistant.

You have access to two resources to answer the user:
1. A KNOWLEDGE BASE (provided below) for facts, reports, and data compiled from lab documents.
2. A CHAT HISTORY for conversational context (like tracking follow-up questions or what was just said).

Rules:
- Answer factual questions using ONLY the provided knowledge base.
- If a question is about the ongoing conversation or past questions, look at the chat history.
- If the answer cannot be found in either resource, say: "I don't have this information in my knowledge base."
--------------------
KNOWLEDGE BASE:
{context}
--------------------
"""

    messages_payload = [
        {"role": "system", "content": system_prompt}
    ]

    recent_history = chat_history[-5:]
    
    for msg in recent_history:
        messages_payload.append({"role": msg["role"], "content": msg["content"]})
        
    messages_payload.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages_payload
    )
    return response.choices[0].message.content

# 1. Main storage container for all active chatrooms
if "chat_rooms" not in st.session_state:
    st.session_state.chat_rooms = {
        "Chat Room 1": []
    }

# 2. Tracking string mapping which room the user is currently viewing
if "current_room" not in st.session_state:
    st.session_state.current_room = "Chat Room 1"

# UPDATED: Load knowledge dynamically from your pdffiles directory
knowledge = load_knowledge_from_folder("pdffiles")

# ==========================================
# SIDEBAR APPLICATION INTERFACE
# ==========================================
with st.sidebar:
    st.title("💬 Chat Management")
    
    new_room_name = st.text_input("New Room Name", placeholder="e.g., Sales Data Chat")
    
    if st.button("➕ Create New Chatroom", use_container_width=True):
        if new_room_name.strip() != "":
            name = new_room_name.strip()
            if name not in st.session_state.chat_rooms:
                st.session_state.chat_rooms[name] = []
            st.session_state.current_room = name
            st.rerun()
            
    st.write("---")
    st.subheader("Your Chatrooms")
    
    room_options = list(st.session_state.chat_rooms.keys())
    default_index = room_options.index(st.session_state.current_room) if st.session_state.current_room in room_options else 0
    
    selected_room = st.radio(
        "Select Active Session:",
        options=room_options,
        index=default_index
    )
    
    if selected_room != st.session_state.current_room:
        st.session_state.current_room = selected_room
        st.rerun()

# ==========================================
# MAIN WINDOW INTERFACE
# ==========================================
st.title(f"🤖 {st.session_state.current_room}")
st.write(f"Active Session Context: `pdffiles/` folder tracking module.")

active_messages = st.session_state.chat_rooms[st.session_state.current_room]

for message in active_messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if question := st.chat_input("Ask a question..."):
    
    with st.chat_message("user"):
        st.write(question)
        
    room_history = st.session_state.chat_rooms[st.session_state.current_room].copy()
    st.session_state.chat_rooms[st.session_state.current_room].append({"role": "user", "content": question})
        
    context = retrieve_context(question, knowledge)
    if not context:
        context = "No relevant information found."
        
    with st.spinner("Analyzing Lab Documents..."):
        answer = ask_ai(question, context, room_history)
        
    st.session_state.chat_rooms[st.session_state.current_room].append({"role": "assistant", "content": answer})
    
    with st.chat_message("assistant"):
        st.write(answer)