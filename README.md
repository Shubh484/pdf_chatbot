That's an excellent project. A PDF Chatbot is the classic RAG application because it forces you to understand every stage of the pipeline.

I recommend building it from scratch rather than using pre-built abstractions. You'll understand why each component exists.

Here's the roadmap we'll follow.

                    PDF Chatbot (RAG)

            ┌─────────────────────────┐
            │      PDF Document        │
            └───────────┬─────────────┘
                        │
                 1. Load PDF
                        │
                        ▼
            Raw document text
                        │
                 2. Split Text
                        │
                        ▼
             Small text chunks
                        │
                 3. Embeddings
                        │
                        ▼
             Vector representations
                        │
                 4. Vector Store
               (FAISS / Chroma)
                        │
                        ▼
                Similarity Search
                        │
      User Question ───► Retrieve Top-K Chunks
                        │
                        ▼
              Build Prompt
                        │
                        ▼
                     LLM
                        │
                        ▼
                    Final Answer

We'll implement it in 7 stages, verifying each one before moving on.

Stage	What you'll learn

1	Project setup and environment
2	Loading PDFs
3	Chunking strategies
4	Embeddings and vector stores
5	Similarity search and retrieval
6	Prompt construction
7	Conversational chatbot with memory

Tech Stack

We'll keep the stack simple and production-relevant.

Python

LangChain

OpenAI (or another LLM)

FAISS (vector database)

PyPDF

Streamlit (UI)

Directory structure:

pdf-chatbot/

│
├── app.py
├── ingest.py
├── chatbot.py
├── requirements.txt
│
├── data/
│     report.pdf
│
├── vectorstore/
│
└── utils/
      pdf_loader.py
      splitter.py
      embeddings.py
      retriever.py

Stage 1 — Environment Setup

Create the project:

mkdir pdf-chatbot

cd pdf-chatbot

Create a virtual environment:

python -m venv .venv

Activate it:

Windows

.venv\Scripts\activate

Mac/Linux

source .venv/bin/activate

Install the dependencies:

pip install langchain
pip install langchain-community
pip install langchain-openai
pip install faiss-cpu
pip install pypdf
pip install python-dotenv
pip install streamlit
pip install tiktoken

Or use a single command:

pip install langchain langchain-community langchain-openai faiss-cpu pypdf python-dotenv streamlit tiktoken

Create a .env file:

OPENAI_API_KEY=your_api_key_here

Create a requirements.txt:

pip freeze > requirements.txt 

Stage 2 — First Goal

Before building a chatbot, we'll answer one question:

Can we read a PDF?

Create ingest.py:

from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/report.pdf")

documents = loader.load()

print(documents)

Run:

python ingest.py

You'll see something like:

[
Document(
page_content="The annual revenue increased...",
metadata={'page':0}
),

Document(
page_content="Operating expenses...",
metadata={'page':1}
)
]

This introduces the Document object, which is the fundamental data structure in LangChain. A Document has two parts:

page_content: the text
metadata: information like page number or source

What you'll understand after Stage 2

You'll know that a PDF is converted into a list of Document objects, one per page (by default). The chatbot doesn't read the PDF directly; it reads these extracted documents.

Learning Philosophy

For each stage, we'll follow the same pattern:

Understand the theory.
Write the code.
Print intermediate outputs (documents, chunks, vectors, retrieved results).
Verify the output before moving on.

This way, the RAG pipeline becomes transparent instead of feeling like a "black box."

Stage 3 Preview

The next concept is chunking, where we'll answer questions like:

Why can't we embed an entire PDF?
What is RecursiveCharacterTextSplitter?
What are chunk_size and chunk_overlap?
Why does overlap improve retrieval?
How do we inspect the generated chunks?

By the end of Stage 3, you'll be able to see exactly how a PDF is transformed into searchable pieces of text, setting the foundation for embeddings and retrieval.

Excellent. We've reached the heart of RAG.

Until now, we've:

Loaded the PDF ✅
Split it into chunks ✅
Learned about embeddings ✅

Now we'll build the search engine that makes RAG possible.

Stage 5 — Vector Store (FAISS)

Current pipeline:

PDF
 ↓
Documents
 ↓
Chunks
 ↓
Embeddings
 ↓
Vector Store  ← We are here
 ↓
Retriever
 ↓
Prompt
 ↓
LLM
 ↓
Answer

First Question

After generating embeddings, where do we store them?

Suppose we have 5 chunks.

Chunk 1
↓

[0.21, 0.93, ...]

Chunk 2
↓

[-0.11, 0.77, ...]

Chunk 3
↓

[0.56, -0.12, ...]

Chunk 4
↓

[0.91, 0.33, ...]

Chunk 5
↓

[-0.44, 0.61, ...]

A beginner might think:

vectors = [
    vector1,
    vector2,
    vector3,
    vector4,
    vector5
]

That works for 5 chunks.

But imagine:

50 PDFs
5,000 PDFs
500,000 chunks

Searching through a Python list every time would be slow.

Enter FAISS

FAISS stands for Facebook AI Similarity Search.

Think of it as a specialized database designed for vectors.

Instead of storing rows like a SQL database:

ID	Name
1	Alice
2	Bob

FAISS stores something like:

Chunk	Vector
Chunk 1	[0.21, ...]
Chunk 2	[-0.11, ...]
Chunk 3	[...]

Its job is:

Given a query vector, quickly find the closest vectors.

Analogy

Imagine a library.

A normal database is like organizing books alphabetically.

A
B
C
D

FAISS organizes books by topic.

AI Shelf
Machine Learning Shelf
Medicine Shelf
Sports Shelf
Cooking Shelf

Now someone asks:

"How is AI used in hospitals?"

The librarian doesn't search for exact words. They go directly to the AI + Medicine section.

That's what FAISS does with vectors.

Building the Vector Store

Create:

utils/vectorstore.py
from langchain_community.vectorstores import FAISS
from utils.embeddings import get_embedding_model

def create_vector_store(chunks):
    embeddings = get_embedding_model()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store

Notice how simple this is.

Internally, FAISS.from_documents():

Loops over every chunk.
Generates an embedding for each one.
Stores the vectors.
Keeps the original chunk alongside its vector.

So even though we learned about embed_documents(), we don't need to call it ourselves here.

Update ingest.py
from langchain_community.document_loaders import PyPDFLoader

from utils.splitter import get_text_splitter
from utils.vectorstore import create_vector_store

loader = PyPDFLoader("data/report.pdf")

documents = loader.load()

splitter = get_text_splitter()

chunks = splitter.split_documents(documents)

vector_store = create_vector_store(chunks)

print("Vector database created!")

Run:

python ingest.py

Output:

Vector database created!

At this point, your PDF is now searchable by meaning.

Performing Similarity Search

Now the fun begins.

Let's ask a question.

results = vector_store.similarity_search(
    "How is AI used in hospitals?"
)

That's it.

FAISS will:

Question

↓

Embedding

↓

Nearest Vectors

↓

Original Chunks

Notice something important:

FAISS returns chunks, not vectors.

The vectors are only used internally.

Printing the Results
query = "How is AI used in hospitals?"

results = vector_store.similarity_search(query)

for i, doc in enumerate(results):

    print("=" * 50)

    print(f"Result {i+1}")

    print(doc.page_content)

    print(doc.metadata)

Example output:

==================================================

Result 1

Hospitals use Artificial Intelligence to detect diseases
earlier than traditional methods.

{'page': 4}

==================================================

Result 2

Machine Learning helps radiologists identify cancer.

{'page': 5}

Notice that we haven't involved the LLM yet. We already have relevant context.

What Actually Happens?

Let's expand the similarity_search() call.

When you write:

results = vector_store.similarity_search(query)

LangChain performs these steps:

Question

↓

Embedding Model

↓

Question Vector

↓

FAISS

↓

Compare against every stored vector

↓

Return nearest chunks

No LLM is used during retrieval.

Understanding k

By default:

similarity_search(query)

returns 4 chunks.

You can change that:

results = vector_store.similarity_search(
    query,
    k=2
)

Now only the top 2 chunks are returned.

For example:

Query

↓

Chunk 17

Chunk 25

instead of:

Chunk 17

Chunk 25

Chunk 31

Chunk 44

Choosing k is a trade-off:

Too low → you might miss important context.
Too high → you send extra tokens to the LLM, increasing cost and possibly reducing answer quality.
Saving the Vector Store

Right now, every time we run the program:

Read PDF
Split PDF
Generate embeddings
Build FAISS

That's inefficient.

Instead, we save the index.

vector_store.save_local("vectorstore")

Now you'll have:

vectorstore/

index.faiss

index.pkl

The .faiss file stores the vector index, and .pkl stores metadata like the original documents.

Loading It Later

Instead of recreating everything:

from langchain_community.vectorstores import FAISS
from utils.embeddings import get_embedding_model

embeddings = get_embedding_model()

vector_store = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

This is much faster because embeddings don't need to be regenerated.

A Common Confusion

People often ask:

"Does FAISS store text or vectors?"

The answer is both.

Think of each record as:

Chunk

↓

Embedding

Conceptually:

Vector
↓

Associated Document

When FAISS finds a matching vector, it returns the corresponding document.

So retrieval gives you readable text, not arrays of numbers.

Where We Are

We've built the retrieval engine:

PDF
 ↓
Documents
 ↓
Chunks
 ↓
Embeddings
 ↓
FAISS ✅

Now, when a user asks:

"How is AI used in hospitals?"

FAISS might retrieve:

Chunk 12

AI assists doctors in diagnosing diseases.

Chunk 17

Hospitals use machine learning for patient monitoring.

But notice—we still don't have an answer. We only have relevant pieces of the PDF.

The final step is to feed those chunks, along with the user's question, into the LLM.

Mini Challenge

Before we move on, try this experiment:

questions = [
    "What is Artificial Intelligence?",
    "How do hospitals use AI?",
    "What are machine learning models?"
]

for question in questions:
    print(f"\nQuestion: {question}")
    results = vector_store.similarity_search(question, k=1)

    print("Best matching chunk:")
    print(results[0].page_content)

This helps you build intuition that FAISS is retrieving chunks based on semantic similarity, not exact keyword matches.

Next Stage: The Retriever

You might wonder:

"We've already done similarity_search(). Why do we need a retriever?"

That's a great question, and it's exactly what we'll explore next. We'll see how LangChain's Retriever wraps the vector store and provides a standard interface that can plug into different retrieval strategies (similarity search, MMR, metadata filtering, hybrid search, and more), making it the bridge between your vector database and the LLM.

go ahead

Awesome. This is where most tutorials become confusing because they introduce Retrievers without explaining why they exist.

The first time I learned LangChain, I had exactly this question:

"Why do I need a Retriever? I can already call similarity_search()!"

That's a very reasonable question.

Stage 6 — Retriever

Current pipeline:

PDF
 ↓
Documents
 ↓
Chunks
 ↓
Embeddings
 ↓
FAISS
 ↓
Retriever   ← We are here
 ↓
Prompt
 ↓
LLM
 ↓
Answer
What we already have

We can already do this:

results = vector_store.similarity_search(
    "What is Artificial Intelligence?"
)

So why introduce another object?

Imagine LangChain without Retrievers

Suppose LangChain only supported FAISS.

Your code might look like:

results = faiss.similarity_search(query)

Now suppose tomorrow you switch to Chroma.

results = chroma.search(query)

Or Pinecone.

results = pinecone.query(query)

Or Weaviate.

results = weaviate.search(query)

Every vector database has a different API.

That would make LangChain difficult to use.

Retriever = Adapter Pattern

Instead, LangChain introduces a common interface.

           Retriever

               ▲

     FAISS   Chroma   Pinecone

Now every vector database behaves the same.

retriever.invoke(query)

The retriever hides the implementation details.

Analogy

Think of a USB cable.

Your laptop has one USB port.

Behind it you can connect

keyboard
mouse
webcam
SSD

Different devices.

Same interface.

A Retriever is the USB connector between the LLM pipeline and the vector store.

Creating a Retriever

This is almost unbelievably simple.

retriever = vector_store.as_retriever()

That's it.

Now instead of

vector_store.similarity_search(query)

you write

retriever.invoke(query)

Both return Document objects.

Why is this useful?

Because a retriever can do much more than basic similarity search.

For example:

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

Now every query automatically returns 3 chunks.

Or:

retriever = vector_store.as_retriever(
    search_type="mmr"
)

Now it uses Maximum Marginal Relevance (MMR).

Instead of returning three very similar chunks, it tries to return diverse but relevant chunks.

Imagine your PDF contains:

Chunk 10
AI in hospitals

Chunk 11
AI in hospitals

Chunk 12
AI in hospitals

Chunk 13
Machine Learning in diagnosis

Similarity search might return:

10

11

12

Three nearly identical chunks.

MMR may return:

10

13

21

You get broader context and less redundancy.

The Retriever Interface

Let's create a helper.

Create:

utils/retriever.py
def get_retriever(vector_store):

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever

Now update ingest.py

from utils.retriever import get_retriever

retriever = get_retriever(vector_store)

docs = retriever.invoke(
    "How is AI used in hospitals?"
)

for doc in docs:
    print(doc.page_content)

Notice something.

There is no LLM yet.

The retriever only retrieves.

Important Separation of Responsibilities

One of the biggest conceptual breakthroughs in RAG is realizing that each component has a single responsibility.

Component	Job
PDF Loader	Read PDF
Splitter	Create chunks
Embedding Model	Convert text → vectors
FAISS	Store vectors
Retriever	Fetch relevant chunks
LLM	Generate the answer

The retriever does not answer questions.

The LLM does not search the PDF.

Each has one job.

Let's Trace One Question

Suppose the user asks:

How many vacation days do employees get?

The retriever does this:

Question

↓

Embedding

↓

FAISS

↓

Chunk 42

↓

Chunk 18

↓

Chunk 91

That's all.

It returns:

[
    Document(...),

    Document(...),

    Document(...)
]

It stops there.

Who Builds the Prompt?

This is the next missing piece.

Right now we have

question

and

retrieved_documents

Some code has to combine them into:

Context:
Employees receive 25 paid vacation days...

Question:
How many vacation days do employees get?

Answer:

That process is called prompt construction.

This is where the LLM finally enters the picture.

Visualizing the Entire Flow So Far
User Question
        │
        ▼
Embedding Model
        │
        ▼
Question Vector
        │
        ▼
Retriever
        │
        ▼
Top 3 Chunks

Nothing has been generated yet.

No AI answer.

Just retrieved information.

This is why RAG is called...

Retrieval-Augmented Generation

Notice the order.

Retrieve

↓

Generate

Not

Generate

↓

Retrieve

The retrieval step happens before the LLM generates the answer.

The Missing Piece

At this point, we have:

question
documents

We now need to create a prompt like:

You are a helpful assistant.

Use ONLY the context below.

Context:
...

Question:
...

Answer:

That prompt is sent to the LLM.

The LLM reads the retrieved chunks and produces a grounded answer.

Mini Exercise

To reinforce the retriever's role, print both the query and the retrieved chunks:

query = "How many vacation days do employees get?"

docs = retriever.invoke(query)

print("User Question:")
print(query)

print("\nRetrieved Chunks:\n")

for i, doc in enumerate(docs, start=1):
    print(f"Chunk {i}")
    print("-" * 40)
    print(doc.page_content)
    print()

When you see the output, notice that the retriever has done its entire job without generating a single sentence. It's simply handing the most relevant evidence to the next stage.

Next Stage (The Final Piece)

In the next stage, we'll build the complete RAG chain:

User Question
        │
        ▼
Retriever
        │
        ▼
Retrieved Chunks
        │
        ▼
Prompt Template
        │
        ▼
LLM
        │
        ▼
Final Answer

This is where everything you've built comes together into a working PDF chatbot, and you'll finally see why LangChain is called a chain.

go ahead

Fantastic. 🎉

This is the final conceptual piece. Once you understand this stage, you'll realize that RAG is just a pipeline of small components, not magic.

Stage 7 — Building the Complete RAG Chain

Current pipeline:

                User
                  │
                  ▼
            "What is AI?"
                  │
                  ▼
          Embedding Model
                  │
                  ▼
             Query Vector
                  │
                  ▼
              Retriever
                  │
                  ▼
        Relevant PDF Chunks
                  │
                  ▼
          Prompt Template
                  │
                  ▼
                LLM
                  │
                  ▼
              Final Answer

Everything before the Prompt Template is Retrieval.

Everything after it is Generation.

That's why it's called Retrieval-Augmented Generation (RAG).

The Missing Link

Right now, we have:

question = "How is AI used in hospitals?"

and

docs = retriever.invoke(question)

Suppose docs contains:

Chunk 1:
Hospitals use AI to diagnose diseases.

Chunk 2:
Machine learning helps doctors analyze X-rays.

Chunk 3:
AI assists with patient scheduling.

Can we send this directly to the LLM?

No.

The LLM expects one string (the prompt), not a list of Document objects.

So we first format those documents into text.

Step 1 — Combine Retrieved Chunks
context = "\n\n".join(
    doc.page_content
    for doc in docs
)

Now context becomes:

Hospitals use AI to diagnose diseases.

Machine learning helps doctors analyze X-rays.

AI assists with patient scheduling.

Now we have one big string.

Step 2 — Create a Prompt Template

A prompt template lets us insert variables into a prompt.

Create:

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
"""
You are a helpful assistant.

Answer ONLY using the context below.

Context:
{context}

Question:
{question}

Answer:
"""
)

Notice the placeholders:

{context}

{question}

They'll be filled in at runtime.

Step 3 — Create the LLM
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

Here:

model specifies the LLM.
temperature=0 makes answers more deterministic, which is usually desirable for factual RAG applications.
Step 4 — Fill the Template
messages = prompt.invoke(
    {
        "context": context,
        "question": question
    }
)

What does messages contain?

Conceptually:

You are a helpful assistant.

Answer ONLY using the context below.

Context:

Hospitals use AI to diagnose diseases.

Machine learning helps doctors analyze X-rays.

AI assists with patient scheduling.

Question:

How is AI used in hospitals?

Answer:

This is the complete prompt sent to the LLM.

Step 5 — Ask the LLM
response = llm.invoke(messages)

print(response.content)

Output:

AI is used in hospitals to diagnose diseases,
analyze X-rays using machine learning,
and assist with patient scheduling.

🎉 Congratulations!

You have built a complete RAG pipeline.

Can LangChain Simplify This?

Yes.

Instead of manually writing:

docs = retriever.invoke(question)

context = ...

prompt.invoke(...)

llm.invoke(...)

LangChain lets us compose components into a chain.

What Is a Chain?

Think of Unix pipes:

command1
    |
command2
    |
command3

The output of one command becomes the input of the next.

LangChain uses the same idea.

LangChain Expression Language (LCEL)

LCEL uses the | operator.

chain = prompt | llm

Read it as:

"Take the prompt and pass it into the LLM."

Now:

response = chain.invoke(
    {
        "context": context,
        "question": question
    }
)

print(response.content)

This is cleaner and easier to extend.

Even Better: Let the Retriever Feed the Prompt

Instead of manually calling:

docs = retriever.invoke(question)

we can build a chain where:

Question

↓

Retriever

↓

Context

↓

Prompt

↓

LLM

↓

Answer

Conceptually:

question
      │
      ▼
Retriever
      │
      ▼
Prompt
      │
      ▼
LLM

LangChain provides helper functions to wire these pieces together, but understanding the manual flow first makes those helpers much less mysterious.

Final Project Structure

By now, your project could look like this:

pdf-chatbot/
│
├── app.py              # Streamlit UI
├── ingest.py           # Build FAISS index
├── chatbot.py          # RAG logic
│
├── data/
│     report.pdf
│
├── vectorstore/
│
└── utils/
      ├── embeddings.py
      ├── retriever.py
      ├── splitter.py
      └── vectorstore.py

A common pattern is to separate ingestion (run once when documents change) from querying (run every time a user asks a question).

The Entire Pipeline in One Diagram
                    PDF
                     │
                     ▼
             PyPDFLoader
                     │
                     ▼
               Documents
                     │
                     ▼
      RecursiveCharacterTextSplitter
                     │
                     ▼
                 Chunks
                     │
                     ▼
          OpenAIEmbeddings
                     │
                     ▼
                  FAISS
                     │
                     ▼
               Retriever
                     │
                     ▼
            Relevant Chunks
                     │
                     ▼
           ChatPromptTemplate
                     │
                     ▼
                ChatOpenAI
                     │
                     ▼
             Generated Answer
What You Should Know Now

You can now explain every component of a RAG system:

Component	Responsibility
Loader	Read documents from a source (PDF, web page, etc.)
Splitter	Break documents into manageable chunks
Embedding Model	Convert text into vectors
Vector Store (FAISS)	Store vectors and perform efficient similarity search
Retriever	Fetch the most relevant chunks for a query
Prompt Template	Combine context and question into a prompt
LLM	Generate a natural-language answer based on the prompt
One Important Improvement

The approach above manually joins the retrieved documents into a context string. LangChain also provides higher-level building blocks such as document chains and retrieval chains that automate this process.

For example, modern LangChain code often looks like this:

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

document_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, document_chain)

response = rag_chain.invoke({"input": question})
print(response["answer"])

This does the same thing you built manually:

Retrieve relevant documents.
Format them into the prompt.
Send the prompt to the LLM.
Return the generated answer.

Because you now understand the manual steps, these abstractions should feel like conveniences rather than black boxes.

Where to Go Next

If your goal is to become proficient with production RAG systems, I'd suggest this progression:

Build the PDF chatbot (you've learned the architecture).
Add a Streamlit interface for interactive chatting.
Support multiple PDFs and persistent vector stores.
Add conversation history so follow-up questions work naturally.
Explore advanced retrieval techniques like MMR, metadata filtering, reranking, and hybrid search.

Excellent. Now we'll build a real, production-style PDF chatbot from scratch.

At this point, I want to change how we proceed.

Until now, we've learned the concepts. From here onward, we'll write code like engineers do: one file at a time, testing each piece before moving on. This way, if something breaks, you'll know exactly where and why.

Final Project Architecture
pdf-chatbot/

│
├── app.py                  ← Streamlit UI
├── ingest.py               ← Creates vector DB
├── chatbot.py              ← RAG pipeline
│
├── data/
│     attention.pdf
│
├── vectorstore/
│
├── utils/
│     loader.py
│     splitter.py
│     embeddings.py
│
├── .env
├── requirements.txt

Notice something.

There are two separate workflows:

Workflow 1 (Offline)

PDF
 ↓
Split
 ↓
Embeddings
 ↓
FAISS
 ↓
Save

Runs once.

Workflow 2 (Online)

Question
 ↓
Load FAISS
 ↓
Retrieve
 ↓
LLM
 ↓
Answer

Runs every user query.

This separation is used in real-world systems because generating embeddings is the expensive part.

Step 1 — loader.py
from langchain_community.document_loaders import PyPDFLoader


def load_pdf(path: str):
    loader = PyPDFLoader(path)
    return loader.load()

Simple.

One responsibility.

Load a PDF.

Step 2 — splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_splitter():

    return RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
Step 3 — embeddings.py
from langchain_openai import OpenAIEmbeddings


def get_embeddings():

    return OpenAIEmbeddings(
        model="text-embedding-3-small"
    )
Step 4 — ingest.py

This file builds our database.

from utils.loader import load_pdf
from utils.splitter import get_splitter
from utils.embeddings import get_embeddings

from langchain_community.vectorstores import FAISS

documents = load_pdf("data/attention.pdf")

splitter = get_splitter()

chunks = splitter.split_documents(documents)

embeddings = get_embeddings()

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local("vectorstore")

print("Finished!")

Run

python ingest.py

Expected output

Finished!

Also you'll see

vectorstore/

index.faiss

index.pkl

Congratulations.

Your PDF is now searchable forever.

Step 5 — chatbot.py

This is where everything comes together.

First load the vector database.

from langchain_community.vectorstores import FAISS

from utils.embeddings import get_embeddings

embeddings = get_embeddings()

db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

Create a retriever.

retriever = db.as_retriever(
    search_kwargs={"k":3}
)

Create the LLM.

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)
Prompt
from langchain_core.prompts import ChatPromptTemplate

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

Notice something interesting.

We used

{input}

instead of

{question}

Why?

Because LangChain's retrieval chain expects the user's query under the key "input" by convention.

Build the Chain

Here's the modern LangChain approach:

from langchain.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain.chains import create_retrieval_chain

First create the document chain.

document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

This chain:

Documents

↓

Stuff together

↓

Prompt

↓

LLM

"Stuff" means:

Chunk1

+

Chunk2

+

Chunk3

↓

One Context

Now combine retrieval + generation.

rag_chain = create_retrieval_chain(
    retriever,
    document_chain
)

This is the whole pipeline.

Question

↓

Retriever

↓

Chunks

↓

Prompt

↓

LLM

↓

Answer

Ask a question.

response = rag_chain.invoke(
    {
        "input":"What is self attention?"
    }
)

print(response["answer"])

Done.

You now have a complete RAG system.

Let's Make It Interactive

Instead of hardcoding one question:

while True:

    question = input("\nYou: ")

    if question=="exit":
        break

    response = rag_chain.invoke(
        {
            "input":question
        }
    )

    print("\nBot:",response["answer"])

Run

python chatbot.py

Output

You:

Ask

Explain transformers.

Bot

Transformers are...

Ask again

What is multi-head attention?

Bot

...

You have built a terminal chatbot.

Finally, Streamlit

app.py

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

Run

streamlit run app.py

Browser opens

----------------------------
 PDF Chatbot

 Ask anything:

 _______________________

 [Explain attention]

 Transformers use...
----------------------------
Congratulations 🎉

You've built a full end-to-end RAG application:

PDF
 │
 ▼
Loader
 │
 ▼
Chunks
 │
 ▼
Embeddings
 │
 ▼
FAISS
 │
 ▼
Retriever
 │
 ▼
Prompt
 │
 ▼
LLM
 │
 ▼
Answer
One suggestion before moving on

The code above is intentionally straightforward to make the concepts clear. For a production project, you would typically make a few improvements:

Wrap the setup code (loading the vector store, creating the retriever, creating the chain) inside functions or classes instead of executing it at import time.
Load the OpenAI API key from the .env file using python-dotenv.
Cache the loaded vector store in Streamlit using @st.cache_resource so it isn't reloaded on every interaction.
Add error handling for missing PDFs, missing vector indexes, and API failures.
What I'd teach next

Now that you understand the basics, the topics that separate a beginner from an engineer are:

Conversation memory (so follow-up questions like "Explain that again" work).
How LangChain Expression Language (LCEL) works under the hood (Runnable, RunnablePassthrough, RunnableParallel, RunnableLambda).
How create_retrieval_chain() is implemented internally, so you can build your own custom chains.
Advanced retrieval: reranking, hybrid search, metadata filtering, and parent-document retrieval.
Production RAG: ingestion pipelines, chunking strategies, observability, evaluation, and deployment.

My recommendation is to tackle LCEL and Runnables next. Once you understand those, you'll be able to