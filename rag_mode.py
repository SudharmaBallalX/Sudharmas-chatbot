# MODULE 2: PDF question answering with RAG
import time
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import get_llm, get_embeddings

MAX_PAGES = None   # test with first 60 pages. Set to None to use the whole PDF.
BATCH_SIZE = 40  # chunks per batch (free tier allows 30,000 embedding tokens per minute)

prompt = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context below. "
    "If the answer is not in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)


def build_db(pdf_file):
    # 1. Load: read text from PDF (one Document per page, metadata has page number)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(pdf_file.getvalue())
    pages = PyPDFLoader(f.name).load()[:MAX_PAGES]

    # 2. Chunk: split into overlapping pieces
    chunks = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150).split_documents(pages)

    # 3. Embed + store in Chroma (in memory), a few chunks at a time
    db = Chroma(embedding_function=get_embeddings())
    bar = st.progress(0, text="Embedding chunks...")
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        try:
            db.add_documents(batch)
        except Exception:
            time.sleep(65)         # limit hit: wait a minute, then try this batch once more
            db.add_documents(batch)
        bar.progress(min((i + BATCH_SIZE) / len(chunks), 1.0))
        if i + BATCH_SIZE < len(chunks):
            time.sleep(62)         # wait for the per-minute limit to reset
    return db, len(pages), len(chunks)


def run():
    pdf = st.file_uploader("Upload a PDF", type="pdf")
    if not pdf:
        st.info("Upload a PDF to start asking questions.")
        return

    # Build the index only once per PDF
    if st.session_state.get("pdf_name") != pdf.name:
        with st.spinner("Reading and indexing PDF... (this can take a few minutes on the free tier)"):
            try:
                st.session_state.db, pages, chunks = build_db(pdf)
            except Exception as e:
                st.error(f"Error: {e}")
                return
        st.session_state.pdf_name, st.session_state.pdf_pages = pdf.name, pages
        st.success(f"Indexed {pages} pages into {chunks} chunks.")

    # Metadata filtering: optionally search only one page
    page = st.number_input("Search only this page (0 = whole PDF)", 0, st.session_state.pdf_pages, 0)
    question = st.chat_input("Ask a question about the PDF")
    if question:
        st.chat_message("user").write(question)
        options = {"k": 4}  # retrieve top 4 similar chunks
        if page:
            options["filter"] = {"page": page - 1}  # page numbers start at 0
        docs = st.session_state.db.similarity_search(question, **options)  # 4. Retrieve
        context = "\n\n".join(d.page_content for d in docs)
        try:
            answer = (prompt | get_llm() | StrOutputParser()).invoke(  # 5. Generate
                {"context": context, "question": question}
            )
        except Exception as e:
            st.error(f"Error: {e}")
            return
        with st.chat_message("assistant"):
            st.write(answer)
            with st.expander("Sources"):
                for d in docs:
                    st.caption(f"Page {d.metadata['page'] + 1}: {d.page_content[:200]}...")