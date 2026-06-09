import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq()
# ==========================================
# 2. LOAD KNOWLEDGE BASE (TXT FILE)
# ==========================================
def load_knowledge(file_path="knowledge.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# ==========================================
# 3. RETRIEVE RELEVANT CONTEXT
# ==========================================
def retrieve_context(question, knowledge_text):
    question_words = question.lower().split()
    lines = knowledge_text.split("\n")

    matched_lines = []

    for line in lines:
        line_lower = line.lower()

        # check if any word from question exists in line
        if any(word in line_lower for word in question_words):
            matched_lines.append(line)

    return "\n".join(matched_lines)


# ==========================================
# 4. ASK AI (WITH CONTEXT FROM TXT FILE)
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
    knowledge = load_knowledge()

    print("AI is ready. Type 'exit' to stop.\n")

    while True:
        question = input("Ask: ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        context = retrieve_context(question, knowledge)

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