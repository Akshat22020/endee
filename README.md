# 🧠 PDF Q&A — RAG Pipeline using Endee Vector DB

A production-style **Retrieval-Augmented Generation (RAG)** application that lets you upload any PDF and ask questions about it in natural language. Built using **Endee** as the vector database, **Sentence Transformers** for embeddings, and **Gemini** as the LLM.

---

## 🎥 Demo

> Upload a PDF → Ask a question → Get an AI-powered answer grounded in your document.

---

## 🏗️ System Design

```
┌─────────────────────────────────────────────────────────────────┐
│                        INDEXING PHASE                           │
│                                                                 │
│  PDF File ──► PyPDF2 ──► Text Chunks ──► Sentence Transformers │
│                                                  │              │
│                                           384-dim Embeddings    │
│                                                  │              │
│                                           Endee Vector DB ◄─────┘
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        QUERY PHASE                              │
│                                                                 │
│  User Question ──► Sentence Transformers ──► Query Vector       │
│                                                  │              │
│                                    Cosine Search in Endee       │
│                                                  │              │
│                                          Top-5 Relevant Chunks  │
│                                                  │              │
│                                    Gemini 1.5 Flash (LLM)       │
│                                                  │              │
│                                         Final Answer ──► UI     │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

- 📄 **PDF Ingestion** — Upload any PDF; text is extracted and chunked automatically
- 🔢 **Local Embeddings** — Uses `all-MiniLM-L6-v2` via Sentence Transformers (runs on CPU, no GPU needed)
- ⚡ **Endee Vector DB** — Fast cosine similarity search over document chunks
- 🤖 **Gemini 1.5 Flash** — Generates grounded answers from retrieved context
- 💬 **Multi-turn Chat UI** — Streamlit-based chat interface with source chunk viewer
- 🆓 **Fully Free** — Endee free tier + Gemini free tier = zero cost

---

## 🛠️ Tech Stack

| Component | Tool | Why |
|---|---|---|
| Vector Database | [Endee](https://endee.io) | High-performance, free cloud tier |
| Embeddings | `sentence-transformers` (MiniLM-L6-v2) | Free, runs locally, 384-dim |
| LLM | Google Gemini 1.5 Flash | Free API, fast, accurate |
| PDF Parsing | PyPDF2 | Lightweight, reliable |
| UI | Streamlit | Fast to build, clean interface |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+
- Free [Endee Cloud](https://app.endee.io) account (no credit card)
- Free [Gemini API Key](https://aistudio.google.com/app/apikey)

### Step 1 — Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/pdf-rag-endee.git
cd pdf-rag-endee
pip install -r requirements.txt
```

### Step 2 — Get your API keys

**Endee Token:**
1. Go to [app.endee.io](https://app.endee.io)
2. Sign up (free, no credit card)
3. Create a token → copy it

**Gemini API Key:**
1. Go to [aistudio.google.com](https://aistudio.google.com/app/apikey)
2. Sign in with Google
3. Click "Create API Key" → copy it

### Step 3 — Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Step 4 — Use it
1. Enter your API keys in the sidebar
2. Upload any PDF
3. Wait ~20 seconds for indexing
4. Start asking questions!

---

## 📁 Project Structure

```
pdf-rag-endee/
├── app.py              # Streamlit UI — chat interface, file upload, sidebar
├── rag_pipeline.py     # Core RAG logic — PDF parsing, embedding, Endee, Gemini
├── requirements.txt    # Python dependencies
└── README.md           # You're reading this
```

---

## 🔍 How RAG Works (Simple Explanation)

Traditional search matches **keywords**. RAG matches **meaning**.

1. **Chunk** — Split the PDF into small overlapping pieces of text
2. **Embed** — Convert each chunk into a vector (list of 384 numbers) that captures its meaning
3. **Store** — Save all vectors in Endee with the original text as metadata
4. **Query** — When you ask a question, embed the question the same way
5. **Search** — Find the 5 chunks whose vectors are most similar (cosine similarity)
6. **Generate** — Give those chunks + your question to Gemini, which writes a grounded answer

---

## 🧩 Endee Integration Details

This project uses **Endee Serverless Cloud** (free tier):

```python
from endee import Endee, Precision

client = Endee("your-serverless-token")

# Create index with cosine similarity
client.create_index(
    name="pdf_rag_index",
    dimension=384,          # matches MiniLM-L6-v2 output
    space_type="cosine",
    precision=Precision.INT8  # memory-efficient
)

# Store chunks
index.upsert([{
    "id": "chunk_0",
    "vector": [...],        # 384-dim embedding
    "meta": {"text": "...chunk text..."},
}])

# Search
results = index.query(vector=query_embedding, top_k=5)
```

---

## 🚀 Possible Extensions

- **Hybrid Search** — Combine dense vectors + BM25 sparse search using Endee's hybrid mode
- **Multi-PDF** — Add filtering by document name to query across multiple uploaded PDFs
- **Chat Memory** — Pass conversation history to Gemini for follow-up questions
- **Reranking** — Add a cross-encoder reranker for better chunk selection

---

## 📜 License

MIT License — free to use, modify, and distribute.

---

*Built for Endee.io Campus Placement Drive — B.Tech CSE Batch 2027*
