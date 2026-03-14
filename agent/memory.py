
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

memory_db = None

def init_memory():
    global memory_db
    if memory_db is None:
        memory_db = FAISS.from_texts(["system initialized"], embeddings)

def save_memory(text):
    global memory_db
    memory_db.add_texts([text])

def recall_memory(query):

    docs = memory_db.similarity_search(query, k=3)

    return "\n".join([d.page_content for d in docs])
