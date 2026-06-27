from utils.loader import load_pdf
from utils.splitter import get_splitter
from utils.embeddings import get_embeddings

from langchain_community.vectorstores import FAISS

documents = load_pdf("data/shubh_resume.pdf")

splitter = get_splitter()

chunks = splitter.split_documents(documents)

embeddings = get_embeddings()

db = FAISS.from_documents(
    chunks,
    embeddings
)

print("Loading PDF...")
documents = load_pdf("data/shubh_resume.pdf")

print("Splitting...")
chunks = splitter.split_documents(documents)

print("Embedding...")
embeddings = get_embeddings()

print("Creating FAISS...")
db = FAISS.from_documents(chunks, embeddings)

print("Saving...")
db.save_local("vectorstore")

print("Finished!")

db.save_local("vectorstore")

print("Finished!")