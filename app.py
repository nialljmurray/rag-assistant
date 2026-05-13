import streamlit as st
import os
from rag.loader import load_pdfs
from rag.embedder import build_vectorstore, load_vectorstore
from rag.chain import build_chain

VECTORSTORE_PATH = "vectorstore/faiss_index"

st.set_page_config(page_title="RAG Assistant", page_icon="📄")
st.title("📄 RAG Assistant")
st.caption("Ask questions about your PDF documents")

# Sidebar — document ingestion
with st.sidebar:
    st.header("📁 Documents")
    if st.button("Ingest PDFs from /data"):
        with st.spinner("Loading and indexing PDFs..."):
            # Read PDFs and split into small text chunks
            docs = load_pdfs()
            # Convert each chunk into an embedding
            build_vectorstore(docs)
            # Reset the chain so it reloads the updated vector store on the next question
            st.session_state.chain = None
            st.success(f"Indexed {len(docs)} chunks!")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.chain = None
        st.rerun()

if os.path.exists(VECTORSTORE_PATH):
    if "chain" not in st.session_state or st.session_state.chain is None:
        # Load the saved FAISS index from disk
        vectorstore = load_vectorstore()
        st.session_state.chain = build_chain(vectorstore)

    # Initialise the message list that stores the conversation history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Streamlit re-runs the entire file on every interaction
    # all previous messages are re-rendered each time to keep the chat history visible
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # RAG pipeline: the chain retrieves relevant chunks from the
                # vector store, injects them into the prompt, and sends it to the LLM
                result = st.session_state.chain.invoke({"question": question})
                answer = result["answer"]
                # source_documents are the chunks FAISS retrieved to generate the answer
                sources = result["source_documents"]

            st.markdown(answer)

            # Show which document chunks were used to generate the answer
            with st.expander("📚 Sources"):
                for doc in sources:
                    st.markdown(f"**{doc.metadata.get('file_path', 'Unknown')}** — page {doc.metadata.get('page', '?')}")
                    # Show a preview of the chunk text (first 300 characters)
                    st.caption(doc.page_content[:300] + "...")

        # Save assistant's answer so it gets re-rendered on the next re-run
        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("👈 Add PDFs to the /data folder, then click 'Ingest PDFs' in the sidebar to get started.")
