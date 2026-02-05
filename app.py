import streamlit as st
from pathlib import Path
from main import RAGPdf

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="PDF Research Assistant",
    page_icon="📄",
    layout="wide"
)

# ---------------- CSS ----------------
st.markdown("""
<style>
.code-block {
    background-color: #0e1117;
    color: #d4d4d4;
    padding: 16px;
    border-radius: 8px;
    font-family: Consolas, monospace;
}
.source-box {
    background-color: #0e1117;
    padding: 12px;
    border-radius: 8px;
    font-size: 0.9em;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Cache ----------------
@st.cache_resource
def load_rag(pdf_dir: str):
    return RAGPdf(pdf_dir)

# ---------------- Session State ----------------
st.session_state.setdefault("rag", None)
st.session_state.setdefault("chat_history", [])

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("PDF Loader")
    pdf_dir = st.text_input("PDF directory path")
    load_btn = st.button("Load PDFs")

# ---------------- Header ----------------
st.title("PDF Research Assistant")
st.caption("Works with any PDF collection")

# ---------------- Load PDFs ----------------
if load_btn:
    if not pdf_dir or not Path(pdf_dir).exists():
        st.error("Invalid directory path")
    else:
        with st.status("Loading PDFs and building index...", expanded=True):
            st.session_state.rag = load_rag(pdf_dir)
            st.session_state.chat_history = []
            st.success("PDFs loaded successfully")

# ---------------- Block chat until ready ----------------
if st.session_state.rag is None:
    st.info("👈 Load a folder containing PDFs to begin")
    st.chat_input("Load PDFs first...", disabled=True)
    st.stop()

rag = st.session_state.rag

# ---------------- Chat History ----------------
for chat in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(chat["question"])
    with st.chat_message("assistant"):
        st.markdown(chat["answer"])
        if chat["citations"]:
            with st.expander("Sources"):
                st.markdown(
                    f"<div class='source-box'>{chat['citations'].replace(chr(10), '<br>')}</div>",
                    unsafe_allow_html=True
                )

# ---------------- Input ----------------
query = st.chat_input("Ask a question about the PDFs...")

if query:
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = rag.ask(query)

        st.markdown(response["answer"])
        if response["citations"]:
            with st.expander("Sources"):
                st.markdown(
                    f"<div class='source-box'>{response['citations'].replace(chr(10), '<br>')}</div>",
                    unsafe_allow_html=True
                )

    st.session_state.chat_history.append({
        "question": query,
        "answer": response["answer"],
        "citations": response["citations"]
    })
