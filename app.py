import streamlit as st

from chatbot import rag_chain

st.title("PDF Chatbot")

question = st.text_input(
    "Ask anything"
)

if question:

    response = rag_chain.invoke(
        {
            "input":question
        }
    )

    st.write(response["answer"])


print("\nTOP CHUNKS:\n")
for i, doc in enumerate(response["context"]):
    print(f"\n--- Chunk {i+1} ---")
    print(doc.page_content)