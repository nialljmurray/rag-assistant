from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# sentence-transformer model used to convert text into embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

VECTORSTORE_PATH = "vectorstore/faiss_index"

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def build_vectorstore(docs):
    embeddings = get_embeddings()
    # Convert each document chunk into an embedding and load them all into a FAISS index
    vectorstore = FAISS.from_documents(docs, embeddings)
    # Persist the index to disk so it survives app restarts without re-ingesting
    vectorstore.save_local(VECTORSTORE_PATH)
    return vectorstore

def load_vectorstore():
    embeddings = get_embeddings()
    # Load the previously saved FAISS index from disk.
    # allow_dangerous_deserialization=True is required by FAISS when loading from a pickle file.
    return FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
