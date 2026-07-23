"""
PDF RAG Assistant - Streamlit Application
==========================================
A ChatGPT-like Streamlit front-end wrapped around the RAG pipeline that was
originally prototyped in a Jupyter Notebook.

Pipeline (unchanged from the notebook):
    PDF Upload -> Partition (unstructured, hi_res) -> Chunk by title
    -> AI-enhanced summarisation of chunks containing tables/images (Groq)
    -> Embeddings (HuggingFace BAAI/bge-base-en-v1.5) -> Chroma vector store
    -> Retriever (k=3) -> Answer generation (OpenRouter / Gemma, multimodal)
"""

import os
import json
import shutil
import tempfile
from typing import List

import streamlit as st
from dotenv import load_dotenv

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# --------------------------------------------------------------------------
# Environment / API keys
# --------------------------------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# --------------------------------------------------------------------------
# Backend functions (refactored 1:1 from the notebook)
# --------------------------------------------------------------------------


def load_document(file_path: str):
    """Partition a PDF into structured elements using `unstructured`.

    This is the notebook's `partition_document`, renamed to match the
    requested public API (`load_document`).
    """
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
    )
    return elements


def _create_chunk_by_title(elements):
    """Group partitioned elements into chunks, same params as the notebook."""
    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500,
    )
    return chunks


def _separate_content_types(chunk):
    """Split a chunk into its text / tables / images sub-content."""
    content_data = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__
            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)
            elif element_type == "Image":
                if hasattr(element, "metadata") and hasattr(element.metadata, "image_base64"):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = list(str(content_data["types"]))
    return content_data


def _create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """Create an AI-enhanced, searchable description for mixed content chunks."""
    try:
        llm = ChatGroq(model="qwen/qwen3.6-27b", temperature=0, api_key=GROQ_API_KEY)

        prompt_text = f"""You are creating a searchable description for document content retrieval.

        CONTENT TO ANALYZE:
        TEXT CONTENT:
        {text}

        """

        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i+1}:\n{table}\n\n"

        prompt_text += """
        YOUR TASK:
        Generate a comprehensive, searchable description that covers:

        1. Key facts, numbers, and data points from text and tables
        2. Main topics and concepts discussed
        3. Questions this content could answer
        4. Visual content analysis (charts, diagrams, patterns in images)
        5. Alternative search terms users might use

        Make it detailed and searchable - prioritize findability over brevity.

        SEARCHABLE DESCRIPTION:"""

        message_content = [{"type": "text", "text": prompt_text}]

        for image_base64 in images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])

        return response.content

    except Exception as e:
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        st.session_state.setdefault("processing_log", []).append(
            f"AI summary failed for a chunk, used fallback summary ({e})"
        )
        return summary


def _summarise_chunks(chunks, progress_callback=None):
    """Process all chunks, generating AI summaries for chunks with tables/images."""
    langchain_documents = []
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks):
        if progress_callback:
            progress_callback(i + 1, total_chunks)

        content_data = _separate_content_types(chunk)

        if content_data["tables"] or content_data["images"]:
            try:
                enhanced_content = _create_ai_enhanced_summary(
                    content_data["text"],
                    content_data["tables"],
                    content_data["images"],
                )
            except Exception:
                enhanced_content = content_data["text"]
        else:
            enhanced_content = content_data["text"]

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps(
                    {
                        "raw_text": content_data["text"],
                        "tables_html": content_data["tables"],
                        "images_base64": content_data["images"],
                    }
                )
            },
        )
        langchain_documents.append(doc)

    return langchain_documents


def process_document(file_path: str, progress_callback=None):
    """Full document processing: partition -> chunk -> AI-summarise.

    Returns a list of LangChain `Document` objects ready for embedding.
    """
    elements = load_document(file_path)
    chunks = _create_chunk_by_title(elements)
    processed_chunks = _summarise_chunks(chunks, progress_callback=progress_callback)
    return processed_chunks


def create_vector_database(documents, persist_directory: str):
    """Create and persist a ChromaDB vector store, same config as the notebook."""
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    return vectorstore


def create_keyword_retriever(documents):
    """Build a BM25 (keyword-based) retriever over the same chunks.

    Dense embeddings are good at matching *topics*, but weak on exact
    tokens like phone numbers, emails, or names — a query like
    "what is the phone number" has almost no semantic overlap with a chunk
    about ML projects, even if the number is written right there in it.
    BM25 catches these lexical matches that cosine similarity misses.
    """
    bm25 = BM25Retriever.from_documents(documents)
    return bm25


def retrieve_context(vectorstore, query: str, k: int = 5, bm25_retriever=None, header_chunk=None):
    """Retrieve the top-k relevant chunks for a query.

    Uses a hybrid retriever (dense vector search + BM25 keyword search) when
    a BM25 retriever is available, which improves recall for short factual
    queries. However, unlabeled identifiers (a phone number sitting next to
    an email with no word "phone" anywhere nearby) have no query-text overlap
    for EITHER retrieval method to latch onto — no scoring approach can find
    them reliably. Since the first chunk of a document is almost always the
    header/contact block, it is always included regardless of its retrieval
    score, guaranteeing "what's the phone number / email / name" questions
    are answerable.
    """
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    if bm25_retriever is not None:
        bm25_retriever.k = k
        ensemble_retriever = EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[0.5, 0.5],
        )
        results = ensemble_retriever.invoke(query)
    else:
        results = vector_retriever.invoke(query)

    if header_chunk is not None and header_chunk not in results:
        results = [header_chunk] + results

    return results


def generate_answer(chunks, query: str) -> str:
    """Generate the final answer from retrieved chunks, same prompt as the notebook."""
    try:
        llm = ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
            model="google/gemma-4-26b-a4b-it:free",
            temperature=0,
        )

        prompt_text = f"""Based on the following documents, please answer this question: {query} , with short answers only markdown of the important thnigs

CONTENT TO ANALYZE:
"""

        for i, chunk in enumerate(chunks):
            prompt_text += f"--- Document {i+1} ---\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"TEXT:\n{raw_text}\n\n"

                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    prompt_text += "TABLES:\n"
                    for j, table in enumerate(tables_html):
                        prompt_text += f"Table {j+1}:\n{table}\n\n"

            prompt_text += "\n"

        prompt_text += """
    Please provide a clear, comprehensive answer using the text, tables, and images above.
    If the documents don't contain sufficient information to answer the question,
    say "I don't have enough information to answer that question based on the provided documents."

ANSWER:"""

        message_content = [{"type": "text", "text": prompt_text}]

        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                images_base64 = original_data.get("images_base64", [])

                for image_base64 in images_base64:
                    message_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                        }
                    )

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])

        return response.content

    except Exception as e:
        return f"Sorry, I encountered an error while generating the answer. ({e})"


# --------------------------------------------------------------------------
# Streamlit app
# --------------------------------------------------------------------------

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="wide")


def init_session_state():
    defaults = {
        "messages": [],  # list of {"role": ..., "content": ...}
        "vectorstore": None,
        "bm25_retriever": None,
        "all_chunks": None,
        "processing_status": "waiting",  # waiting | processing | ready | failed
        "uploaded_file_info": None,
        "persist_directory": None,
        "processing_log": [],
        "retrieval_k": 5,
        "show_debug": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


def render_header():
    st.title("PDF RAG Assistant")
    st.caption("Upload your PDF document and ask questions about its content.")


def render_status_badge():
    status_map = {
        "waiting": ("⏳", "Waiting for document"),
        "processing": ("⚙️", "Processing document..."),
        "ready": ("✅", "Document ready"),
        "failed": ("❌", "Document processing failed"),
    }
    icon, label = status_map.get(st.session_state.processing_status, ("⏳", "Waiting for document"))
    st.markdown(f"**Status:** {icon} {label}")


def handle_process_document(uploaded_file):
    """Runs the full ingestion pipeline for a newly uploaded PDF."""
    # Clean up any previous vector store directory for this session
    if st.session_state.persist_directory and os.path.isdir(st.session_state.persist_directory):
        shutil.rmtree(st.session_state.persist_directory, ignore_errors=True)

    session_dir = tempfile.mkdtemp(prefix="pdf_rag_")
    pdf_path = os.path.join(session_dir, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    persist_directory = os.path.join(session_dir, "chroma_db")
    st.session_state.persist_directory = persist_directory
    st.session_state.processing_status = "processing"

    try:
        with st.spinner("Reading and partitioning the PDF (text, tables, images)..."):
            elements = load_document(pdf_path)
            chunks = _create_chunk_by_title(elements)

        progress_bar = st.progress(0, text="Generating chunk summaries...")

        def on_progress(current, total):
            progress_bar.progress(
                current / total, text=f"Summarising chunk {current}/{total}..."
            )

        processed_chunks = _summarise_chunks(chunks, progress_callback=on_progress)
        progress_bar.empty()

        with st.spinner("Generating embeddings and building the vector database..."):
            vectorstore = create_vector_database(processed_chunks, persist_directory)
            bm25_retriever = create_keyword_retriever(processed_chunks)

        st.session_state.vectorstore = vectorstore
        st.session_state.bm25_retriever = bm25_retriever
        st.session_state.all_chunks = processed_chunks
        st.session_state.processing_status = "ready"
        st.session_state.uploaded_file_info = {
            "filename": uploaded_file.name,
            "size_kb": round(len(uploaded_file.getbuffer()) / 1024, 1),
        }
        # Reset conversation for the new document
        st.session_state.messages = []

    except Exception as e:
        st.session_state.processing_status = "failed"
        st.session_state.processing_log.append(str(e))
        st.session_state.vectorstore = None
        st.session_state.bm25_retriever = None
        st.session_state.all_chunks = None


def render_sidebar():
    with st.sidebar:
        st.header("Document")

        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

        process_clicked = st.button("Process document", use_container_width=True, disabled=uploaded_file is None)

        if process_clicked and uploaded_file is not None:
            handle_process_document(uploaded_file)

        st.divider()
        render_status_badge()

        if st.session_state.uploaded_file_info:
            info = st.session_state.uploaded_file_info
            st.markdown("**File info**")
            st.write(f"📄 {info['filename']}")
            st.write(f"📦 {info['size_kb']} KB")

        if st.session_state.processing_status == "failed" and st.session_state.processing_log:
            with st.expander("Error details"):
                for line in st.session_state.processing_log[-5:]:
                    st.code(line)

        st.divider()
        st.header("Retrieval settings")
        st.session_state.retrieval_k = st.slider(
            "Chunks to retrieve (k)",
            min_value=3,
            max_value=10,
            value=st.session_state.get("retrieval_k", 5),
            help="Higher k pulls more context — useful for short factual "
            "details (phone numbers, dates, names) that may sit in a chunk "
            "that isn't the single closest match.",
        )
        st.session_state.show_debug = st.checkbox(
            "Show retrieved chunks (debug)",
            value=st.session_state.get("show_debug", False),
            help="Reveals exactly what context was sent to the LLM for each answer.",
        )


def render_debug_chunks(context_chunks):
    """Show exactly what context was retrieved and sent to the LLM."""
    with st.expander(f"🔍 Retrieved {len(context_chunks)} chunk(s)"):
        for i, chunk in enumerate(context_chunks):
            st.markdown(f"**Chunk {i + 1}**")
            raw_text = chunk.page_content
            if "original_content" in chunk.metadata:
                try:
                    original_data = json.loads(chunk.metadata["original_content"])
                    raw_text = original_data.get("raw_text", chunk.page_content)
                    n_tables = len(original_data.get("tables_html", []))
                    n_images = len(original_data.get("images_base64", []))
                    st.caption(f"Tables: {n_tables} | Images: {n_images}")
                except (json.JSONDecodeError, TypeError):
                    pass
            st.text(raw_text[:1500] + ("..." if len(raw_text) > 1500 else ""))
            st.divider()


def render_chat():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if st.session_state.show_debug and message.get("sources"):
                render_debug_chunks(message["sources"])

    user_query = st.chat_input("Ask a question about your document...")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if st.session_state.vectorstore is None:
                if st.session_state.processing_status == "processing":
                    answer = "Please wait until the document has finished processing."
                else:
                    answer = "Please upload a PDF document first."
                st.markdown(answer)
                context_chunks = []
            else:
                with st.spinner("Retrieving relevant context and generating an answer..."):
                    header_chunk = (
                        st.session_state.all_chunks[0]
                        if st.session_state.all_chunks
                        else None
                    )
                    context_chunks = retrieve_context(
                        st.session_state.vectorstore,
                        user_query,
                        k=st.session_state.retrieval_k,
                        bm25_retriever=st.session_state.bm25_retriever,
                        header_chunk=header_chunk,
                    )
                    answer = generate_answer(context_chunks, user_query)
                st.markdown(answer)
                if st.session_state.show_debug and context_chunks:
                    render_debug_chunks(context_chunks)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": context_chunks}
        )


def main():
    render_header()
    render_sidebar()

    if st.session_state.processing_status == "ready" and st.session_state.vectorstore is not None:
        render_chat()
    elif st.session_state.processing_status == "processing":
        st.info("Document is being processed — please wait, then ask your questions below.")
        render_chat()
    elif st.session_state.processing_status == "failed":
        st.error("Document processing failed. Please check your file.")
        render_chat()
    else:
        st.info("👋 Upload a PDF in the sidebar and click **Process document** to get started.")
        render_chat()


if __name__ == "__main__":
    main()
