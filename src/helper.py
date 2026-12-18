from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from typing import List
from langchain_core.documents import Document


# Extract data from PDF files
def load_pdf_file(data):
    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = loader.load()
    return documents


# Keep only minimal metadata
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Return new Document objects containing only:
    - page_content
    - source and page metadata (when present)
    """

    minimal_docs: List[Document] = []

    for doc in docs:
        src = doc.metadata.get("source")
        page = doc.metadata.get("page")
        if page is None:
            page = doc.metadata.get("page_label")

        metadata: dict = {}
        if src is not None:
            metadata["source"] = src
        if page is not None:
            metadata["page"] = page

        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata=metadata,
            )
        )

    return minimal_docs


# Split documents into chunks
def text_split(extracted_data):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    text_chunks = text_splitter.split_documents(extracted_data)

    return text_chunks


# Download HuggingFace embeddings
def download_hugging_face_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )  # returns 384 dimensions

    return embeddings