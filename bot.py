import os
import glob
from dotenv import load_dotenv
from groq import Groq
import chromadb
import streamlit as st
from docx import Document
from pypdf import PdfReader  # Make sure to run: pip install pypdf
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()
client = Groq()

# Set up Streamlit Page config immediately
st.set_page_config(page_title="RAG Chatbot", layout="wide")

# ==========================================
# 1. EMBEDDING MODEL + CHROMA INIT
# ==========================================
@st.cache_resource
def init_resources():
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    chroma_client = chromadb.PersistentClient(path="chroma_db")
    collection = chroma_client.get_or_create_collection(
        name="knowledge_base"
    )
    return embedding_model, collection

embedding_model, collection = init_resources()

# ==========================================
# 2. EXTRACTORS FOR PDF & DOCX
# ==========================================
def extract_text_from_pdf(file_path):
    text = ""
    try:
        reader = PdfReader(file_path)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    except Exception as e:
        st.error(f"Error reading PDF {file_path}: {e}")
    return text

def extract_text_from_docx(file_path):
    text = ""
    try:
        doc = Document(file_path)
        for para in doc.paragraphs:
            text += para.text + "\n"
    except Exception as e:
        st.error(f"Error reading DOCX {file_path}: {e}")
    return text

# ==========================================
# 3. OPTIMIZED DIRECTORY INDEXING
# ==========================================
@st.cache_resource
def index_documents_once():

    # Skip indexing if data already exists
    if collection.count() > 0:
        st.info(f"Knowledge Base already contains {collection.count()} chunks.")
        return

    folder_path = "pdffiles"

    if not os.path.exists(folder_path):
        st.error(f"Folder '{folder_path}' does not exist!")
        return

    supported_files = (
        glob.glob(os.path.join(folder_path, "*.pdf"))
        + glob.glob(os.path.join(folder_path, "*.docx"))
    )

    st.write(f"Files Found: {len(supported_files)}")
    st.write(supported_files)

    if len(supported_files) == 0:
        st.warning("No PDF or DOCX files found in pdffiles folder.")
        return

    all_chunks = []
    all_ids = []

    chunk_size = 1000
    chunk_overlap = 200

    for file_path in supported_files:

        if file_path.endswith(".pdf"):
            file_text = extract_text_from_pdf(file_path)

        elif file_path.endswith(".docx"):
            file_text = extract_text_from_docx(file_path)

        else:
            continue

        clean_text = " ".join(file_text.split())

        start = 0
        chunk_num = 0

        while start < len(clean_text):

            end = start + chunk_size
            chunk = clean_text[start:end]

            all_chunks.append(chunk)

            filename = os.path.basename(file_path)
            all_ids.append(f"{filename}_chunk_{chunk_num}")

            chunk_num += 1
            start += (chunk_size - chunk_overlap)

    st.info(f"Creating embeddings for {len(all_chunks)} chunks...")

    for chunk, chunk_id in zip(all_chunks, all_ids):

        embedding = embedding_model.encode(chunk).tolist()

        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[chunk_id]
        )

    st.success(
        f"Indexing Complete! Added {collection.count()} chunks to ChromaDB."
    )


# ==========================================
# RUN INDEXING ON STARTUP
# ==========================================
index_documents_once()

# ==========================================
# 4. OPTIMIZED CONTEXT RETRIEVAL
# ==========================================
def retrieve_context(question):
    query_embedding = embedding_model.encode(question).tolist()
    
    # Optimized 'k' results down to 4 to reduce prompt noise and latency
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=4 
    )
    if results and results["documents"] and len(results["documents"][0]) > 0:
        return "\n\n---\n\n".join(results["documents"][0])
    return ""

# ==========================================
# 5. ASK AI (WITH CONTEXT)
# ==========================================
def ask_ai(question, context):
    prompt = f"""
You are a helpful AI assistant analyzing a specific research document.

Use the provided knowledge base context to answer the user's question accurately. 
If the user is asking general greeting questions or general questions about what documents are loaded, acknowledge the context you have available.

--------------------    
KNOWLEDGE BASE CONTEXT:
{context}
--------------------

Question: {question}
Answer:
"""
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error connecting to Groq API: {e}"


# ==========================================
# 6. STREAMLIT APPLICATION INTERFACE
# ==========================================
if "chat_rooms" not in st.session_state:
    st.session_state.chat_rooms = {"Chat Room 1": []}

if "current_room" not in st.session_state:
    st.session_state.current_room = "Chat Room 1"

with st.sidebar:
    st.title("💬 Chat Management")
    new_room_name = st.text_input("New Room Name", placeholder="e.g., Research Deep-Dive")
    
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
    
    selected_room = st.radio("Select Active Session:", options=room_options, index=default_index)
    if selected_room != st.session_state.current_room:
        st.session_state.current_room = selected_room
        st.rerun()

st.title(f"🤖 {st.session_state.current_room}")
st.write(f"Knowledge Base Status: Loaded and Indexed ({collection.count()} items total)")

# Display Chat History
active_messages = st.session_state.chat_rooms[st.session_state.current_room]
for message in active_messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User Input Handling
if question := st.chat_input("Ask something about your research papers..."):
    with st.chat_message("user"):
        st.write(question)
        
    st.session_state.chat_rooms[st.session_state.current_room].append({"role": "user", "content": question})
    
    with st.spinner("Analyzing Lab Documents..."):
        context = retrieve_context(question)
        if not context:
            context = "No relevant information found."
        answer = ask_ai(question, context)
        
    st.session_state.chat_rooms[st.session_state.current_room].append({"role": "assistant", "content": answer})
    
    with st.chat_message("assistant"):
        st.write(answer)