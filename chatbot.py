import os
from dotenv import load_dotenv
from groq import Groq
import chromadb
from sentence_transformers import SentenceTransformer

load_dotenv()
client = Groq()

# ==========================================
# 1. EMBEDDING MODEL + CHROMA INIT
# ==========================================
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="knowledge_base")


# ==========================================
# 2. LOAD + STORE KNOWLEDGE INTO CHROMA
# ==========================================
def load_and_store_knowledge(file_path="knowledge.txt"):
    if not os.path.exists(file_path):
        print("Knowledge file not found!")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    lines = [line.strip() for line in text.split("\n") if line.strip()]

    print("Indexing knowledge into Chroma...")

    for i, line in enumerate(lines):
        embedding = embedding_model.encode(line).tolist()

        collection.add(
            documents=[line],
            embeddings=[embedding],
            ids=[f"line_{i}"]
        )

    print("Knowledge base ready!")


# ==========================================
# 3. RETRIEVE CONTEXT (CHROMA VERSION)
# ==========================================
def retrieve_context(question):
    query_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    if results and results["documents"]:
        return "\n".join(results["documents"][0])

    return ""


# ==========================================
# 4. ASK AI (WITH CONTEXT)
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
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# ==========================================
# 5. MAIN LOOP
# ==========================================
def main():
    load_and_store_knowledge()

    print("\nAI is ready. Type 'exit' to stop.\n")

    while True:
        question = input("Ask: ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        context = retrieve_context(question)

        if not context:
            context = "No relevant information found."

        answer = ask_ai(question, context)

        print("\nAI:", answer)
        print("-" * 50)


# ==========================================
# RUN PROGRAM
# ==========================================
if __name__ == "__main__":
    main()