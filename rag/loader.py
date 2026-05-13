from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def load_pdfs(data_dir: str = "data/"):
    docs = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".pdf"):

            loader = PyMuPDFLoader(os.path.join(data_dir, filename))
            docs.extend(loader.load())

    # chunks of at most 500 characters with overlaps of 50 characters with previous chunk
    # chunk_overlap=50: chunks share 50 characters with the previous chunk so context
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(docs)
