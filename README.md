# RAG Assistant

RAG assistant that answers questions about your PDF documents. Upload PDFs, ask questions and get answers from the documents.

Built with LangChain, FAISS, Groq (Llama 3.3 70B), and Streamlit.

---

## Stack

| Component | Technology |
|---|---|
| LLM | Llama 3.3 70B via Groq API |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace, runs locally) |
| Vector store | FAISS (persisted to disk) |
| Orchestration | LangChain (`ConversationalRetrievalChain`) |
| UI | Streamlit |

---

## Requirements

- Docker Desktop
- Groq API key — [console.groq.com](https://console.groq.com)

---

## Setup

### 1. Configure environment

```bash
echo "GROQ_API_KEY=your_key_here" > .env
```

### 2. Add PDFs

Drop PDFs into `data/`, or point to an existing directory via `PDF_DIR` (see below).

---

## Running

```bash
docker compose up --build
```

App available at `http://localhost:8501`. Subsequent starts don't need `--build`.

### Custom PDF directory

```bash
PDF_DIR=/path/to/pdfs docker compose up
```

`PDF_DIR` defaults to `./data` if unset.

### Stop

```bash
docker compose down
```

---

## Usage

1. **Ingest** — click "Ingest PDFs from /data" in the sidebar to chunk, embed, and index your documents. Re-run after adding new PDFs.
2. **Query** — ask questions in the chat input. The chain retrieves the top-4 similar chunks via FAISS, injects them into the prompt with conversation history, and returns an answer.
3. **Sources** — expand the "Sources" section under any response to inspect the retrieved chunks and their origin (filename + page).

---

## Project structure

```
├── app.py                  # Streamlit UI and session state management
├── rag/
│   ├── loader.py           # PDF ingestion and text splitting (chunk_size=500, overlap=50)
│   ├── embedder.py         # Embedding model and FAISS index (build/load)
│   └── chain.py            # ConversationalRetrievalChain with ConversationBufferMemory
├── data/                   # PDF source directory
├── vectorstore/            # Persisted FAISS index
├── dockerfile
├── docker-compose.yml
└── requirements.txt
```
