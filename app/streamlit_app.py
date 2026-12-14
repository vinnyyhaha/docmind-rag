"""Chat UI for DocMind. Run with: streamlit run app/streamlit_app.py"""
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="DocMind - chat with your documents", page_icon="📄")


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


pipeline = get_pipeline()

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if files and st.button("Add to knowledge base", type="primary"):
        with st.spinner("Reading, chunking and embedding..."):
            for f in files:
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / f.name
                    path.write_bytes(f.getvalue())
                    n = pipeline.ingest(path)
                st.success(f"{f.name}: {n} chunks added")
    st.caption(f"{len(pipeline.store)} chunks indexed")
    if not pipeline.llm.available:
        st.warning("No LLM_API_KEY set: answers show the best matching passage only.")
    if st.button("Clear knowledge base"):
        pipeline.reset()
        st.session_state.messages = []
        st.rerun()

st.title("📄 DocMind")
st.caption("Ask questions about your documents. Every answer cites the page it came from.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask something about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if len(pipeline.store) == 0:
            reply = "Upload a document in the sidebar first."
            st.markdown(reply)
        else:
            with st.spinner("Searching..."):
                result = pipeline.ask(question)
            reply = result.answer
            st.markdown(reply)
            with st.expander("Sources"):
                for s in result.sources:
                    st.markdown(f"**[{s.number}] {s.source}, page {s.page}** (similarity {s.score})")
                    st.caption(s.text[:400] + ("..." if len(s.text) > 400 else ""))
    st.session_state.messages.append({"role": "assistant", "content": reply})
