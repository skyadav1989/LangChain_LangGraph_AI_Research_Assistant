from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

import os
import tempfile

DOCS_PATH = "docs"
VECTOR_PATH = "vectorstore"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

vector_db = None


def ensure_vector_path():
    """Create vectorstore folder if not exists"""
    if not os.path.exists(VECTOR_PATH):
        os.makedirs(VECTOR_PATH)


def add_document(text):
    """Add raw text to vector database"""

    global vector_db

    if vector_db is None:
        load_vector_db()

    doc = Document(page_content=text)

    vector_db.add_documents([doc])

    vector_db.save_local(VECTOR_PATH)


def add_pdf(file_bytes):
    """Add uploaded PDF file"""

    global vector_db

    if vector_db is None:
        load_vector_db()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        path = tmp.name

    loader = PyPDFLoader(path)

    docs = loader.load()

    chunks = text_splitter.split_documents(docs)

    vector_db.add_documents(chunks)

    vector_db.save_local(VECTOR_PATH)


def load_documents():
    """Load documents from docs folder"""

    docs = []

    if not os.path.exists(DOCS_PATH):
        print("Docs folder not found")
        return docs

    for file in os.listdir(DOCS_PATH):

        path = os.path.join(DOCS_PATH, file)

        if file.endswith(".pdf"):
            loader = PyPDFLoader(path)
            docs.extend(loader.load())

        elif file.endswith(".txt") or file.endswith(".md"):
            loader = TextLoader(path)
            docs.extend(loader.load())

    return docs


def build_vector_db():
    """Create FAISS vector database"""

    global vector_db

    ensure_vector_path()

    docs = load_documents()

    if len(docs) == 0:
        print("No documents found in docs folder")
        vector_db = FAISS.from_texts(["Empty knowledge base"], embeddings)
        vector_db.save_local(VECTOR_PATH)
        return

    chunks = text_splitter.split_documents(docs)

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    vector_db.save_local(VECTOR_PATH)

    print("Vector database built successfully")


def load_vector_db():
    """Load existing FAISS index"""

    global vector_db

    ensure_vector_path()

    if os.path.exists(os.path.join(VECTOR_PATH, "index.faiss")):

        print("Loading vector database...")

        vector_db = FAISS.load_local(
            VECTOR_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

    else:

        print("Building vector database...")

        build_vector_db()


def retrieve(query):
    """Retrieve relevant documents"""

    global vector_db

    if vector_db is None:
        load_vector_db()

    docs = vector_db.similarity_search(query, k=2)

    results = []

    for d in docs:
        source = d.metadata.get("source", "unknown")
        results.append(f"[Source: {source}]\n{d.page_content}")

    return "\n\n".join(results)