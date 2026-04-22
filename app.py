import streamlit as st
from rag_pipeline import RAGPipeline
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Q&A – Powered by Endee",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 PDF Question Answering")
st.caption("Powered by **Endee Vector DB** + **Gemini AI**")

# ── Sidebar – API keys ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔑 API Keys")
    endee_token = st.text_input("Endee Serverless Token", type="password",
                                help="Get it free at app.endee.io")
    gemini_key  = st.text_input("Gemini API Key", type="password",
                                help="Get it free at aistudio.google.com")
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Upload a PDF\n2. Ask any question\n3. AI answers using only your document")

# ── Guard: keys must be present ──────────────────────────────────────────────
if not endee_token or not gemini_key:
    st.info("👈 Enter your API keys in the sidebar to get started.")
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────
if "rag" not in st.session_state:
    st.session_state.rag = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── PDF Upload ────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("📄 Upload a PDF", type=["pdf"])

if uploaded_file and uploaded_file.name != st.session_state.pdf_name:
    with st.spinner("⏳ Reading & indexing your PDF into Endee... (takes ~20 sec)"):
        try:
            rag = RAGPipeline(endee_token=endee_token, gemini_key=gemini_key)
            pdf_bytes = uploaded_file.read()
            chunk_count = rag.index_pdf(pdf_bytes, doc_name=uploaded_file.name)
            st.session_state.rag = rag
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.chat_history = []
            st.success(f"✅ Indexed **{chunk_count}** chunks from `{uploaded_file.name}`")
        except Exception as e:
            st.error(f"❌ Error indexing PDF: {e}")
            st.stop()

# ── Chat interface ────────────────────────────────────────────────────────────
if st.session_state.rag:
    st.markdown("---")
    st.subheader(f"💬 Ask about: `{st.session_state.pdf_name}`")

    # Show history
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            with st.expander("📚 Source chunks used"):
                for i, chunk in enumerate(turn["sources"], 1):
                    st.markdown(f"**Chunk {i}:** {chunk[:300]}...")

    # Input
    question = st.chat_input("Ask a question about the PDF...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching Endee + generating answer..."):
                try:
                    answer, sources = st.session_state.rag.ask(question)
                    st.write(answer)
                    with st.expander("📚 Source chunks used"):
                        for i, chunk in enumerate(sources, 1):
                            st.markdown(f"**Chunk {i}:** {chunk[:300]}...")
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "sources": sources
                    })
                except Exception as e:
                    st.error(f"❌ Error: {e}")
else:
    st.info("⬆️ Upload a PDF above to start chatting with it.")
