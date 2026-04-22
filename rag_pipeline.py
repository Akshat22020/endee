"""
rag_pipeline.py
Core RAG logic:
  1. Parse PDF → text chunks
  2. Embed chunks with sentence-transformers (runs locally, free)
  3. Store in Endee Vector DB (cloud, free tier)
  4. On query: embed question → search Endee → feed top chunks to Gemini
"""

import re
import google.generativeai as genai
from endee import Endee, Precision
from sentence_transformers import SentenceTransformer
import PyPDF2
import io

# ── Constants ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_DIM      = 384
INDEX_NAME      = "pdf_rag_index"
CHUNK_SIZE      = 400
CHUNK_OVERLAP   = 80
TOP_K           = 5


class RAGPipeline:
    def __init__(self, endee_token: str, gemini_key: str):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.endee = Endee(endee_token)

        gemini_key = gemini_key.strip()
        genai.configure(api_key=gemini_key)

        try:
            self.gemini = genai.GenerativeModel("gemini-2.0-flash")
        except Exception:
            self.gemini = genai.GenerativeModel("gemini-1.5-flash")

        self._ensure_index()



    def _ensure_index(self):
        try:
            existing = self.endee.list_indexes()
            names = []
            if isinstance(existing, list):
                for item in existing:
                    if isinstance(item, dict):
                        names.append(item.get("name", ""))
                    elif isinstance(item, str):
                        names.append(item)

            if INDEX_NAME not in names:
                self.endee.create_index(
                    name=INDEX_NAME,
                    dimension=VECTOR_DIM,
                    space_type="cosine",
                    precision=Precision.INT8
                )
        except Exception:
            try:
                self.endee.create_index(
                    name=INDEX_NAME,
                    dimension=VECTOR_DIM,
                    space_type="cosine",
                    precision=Precision.INT8
                )
            except Exception:
                pass

        self.index = self.endee.get_index(name=INDEX_NAME)

    def _parse_pdf(self, pdf_bytes: bytes) -> str:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        return "\n\n".join(pages)

    def _split_into_chunks(self, text: str) -> list:
        text = re.sub(r'\s+', ' ', text).strip()
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start += CHUNK_SIZE - CHUNK_OVERLAP
        return chunks

    def index_pdf(self, pdf_bytes: bytes, doc_name: str = "document") -> int:
        text = self._parse_pdf(pdf_bytes)
        if not text.strip():
            raise ValueError("Could not extract any text from the PDF.")

        chunks = self._split_into_chunks(text)
        embeddings = self.embedder.encode(chunks, show_progress_bar=False).tolist()

        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_embeds = embeddings[i:i + batch_size]
            vectors = []
            for j, (chunk, emb) in enumerate(zip(batch_chunks, batch_embeds)):
                vectors.append({
                    "id":     f"doc_{i+j}",
                    "vector": emb,
                    "meta":   {"text": chunk, "doc": doc_name},
                    "filter": {"doc": doc_name}
                })
            self.index.upsert(vectors)

        return len(chunks)

    def ask(self, question: str) -> tuple:
        q_vec = self.embedder.encode([question], show_progress_bar=False)[0].tolist()

        results = self.index.query(
            vector=q_vec,
            top_k=TOP_K,
            ef=128,
            include_vectors=False
        )

        if not results:
            return ("I couldn't find relevant information in the document.", [])

        source_chunks = []
        for r in results:
            try:
                if isinstance(r, dict):
                    meta = r.get("meta") or r.get("metadata") or {}
                    text = meta.get("text", "") if isinstance(meta, dict) else ""
                    if text:
                        source_chunks.append(text)
                elif hasattr(r, "meta"):
                    source_chunks.append(r.meta.get("text", ""))
            except Exception:
                continue

        if not source_chunks:
            return ("I couldn't find relevant information in the document.", [])

        context = "\n\n---\n\n".join(source_chunks)
        prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I couldn't find that information in the document."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

        response = self.gemini.generate_content(prompt)
        answer = response.text.strip()

        return answer, source_chunks