import streamlit as st
from chatbot import rag_chain

st.title("PDF Chatbot")

question = st.text_input("Ask anything")

if question:

    response = rag_chain.invoke({"input": question})

    st.write("### Answer")
    st.write(response["answer"])

    st.write("### Top Chunks")

    for i, doc in enumerate(response["context"]):
        st.markdown(f"**Chunk {i+1}**")
        st.write(doc.page_content)