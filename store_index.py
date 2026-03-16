from dotenv import load_dotenv
import os
import ollama

from src.helper import (
    load_pdf_file,
    filter_to_minimal_docs,
    text_split,
    download_hugging_face_embeddings
)

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore


# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)

# Step 1: Load PDFs
extracted_data = load_pdf_file(data="data/")

# Step 2: Clean metadata
filtered_data = filter_to_minimal_docs(extracted_data)

# Step 3: Split documents
text_chunks = text_split(filtered_data)

# Step 4: Load embeddings
embeddings = download_hugging_face_embeddings()

# Step 5: Create Pinecone index
index_name = "medical-chatbot"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)

# Step 6: Store embeddings in Pinecone
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings
)

# Step 7: Create retriever
retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# Step 8: Function to query Llama3
def ask_llama(question, context):

    prompt = f"""
You are a medical assistant.

Use the context below to answer the question.

Context:
{context}

Question:
{question}

Answer in 3 concise sentences.
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]


# Step 9: Ask question
question = "What is Acromegaly and gigantism?"

docs = retriever.get_relevant_documents(question)

context = "\n".join([doc.page_content for doc in docs])

answer = ask_llama(question, context)

print("\nAnswer:\n")
print(answer)