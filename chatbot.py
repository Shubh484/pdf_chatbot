from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_ollama import ChatOllama


from langchain_classic.chains import create_retrieval_chain
from utils.embeddings import get_embeddings

embeddings = get_embeddings()

import os

print("Current directory:", os.getcwd())
print("Vectorstore exists:", os.path.exists("vectorstore"))
print("Index exists:", os.path.exists("vectorstore/index.faiss"))

db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(
    search_kwargs={"k":3}
)


llm = ChatOllama(
    model="llama3.2",
    base_url="http://ollama:11434",
    temperature=0
)


prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Answer ONLY from the context.

If the answer is not present, say
"I don't know."

Context:

{context}

Question:

{input}
""")

document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    document_chain
)

# while True:

#     question = input("\nYou: ")

#     if question=="exit":
#         break

#     response = rag_chain.invoke(
#         {
#             "input":question
#         }
#     )

#     print("\nBot:",response["answer"])

# print(response["answer"])

def chat():
    while True:
        question = input("\nYou: ")

        if question.lower() == "exit":
            break

        response = rag_chain.invoke({"input": question})
        print("\nBot:", response["answer"])


if __name__ == "__main__":
    chat()