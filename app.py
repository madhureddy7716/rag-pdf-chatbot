import os
import tempfile

import streamlit as st

from rag_engine import RAGEngine


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #777;
        margin-bottom: 25px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '📚 PDF RAG Chatbot'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload your PDFs, search them with AI embeddings, '
    'and get answers with page citations.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# INITIALIZE RAG
# ============================================================

@st.cache_resource
def load_rag_engine():

    return RAGEngine()


try:

    rag = load_rag_engine()

except Exception as error:

    st.error(
        "❌ Could not initialize the RAG system."
    )

    st.exception(error)

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Settings")

    top_k = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=10,
        value=5
    )

    chunk_size = st.slider(
        "Chunk size",
        min_value=300,
        max_value=2000,
        value=1000,
        step=100
    )

    chunk_overlap = st.slider(
        "Chunk overlap",
        min_value=50,
        max_value=500,
        value=200,
        step=50
    )

    st.divider()

    st.metric(
        "Stored chunks",
        rag.document_count()
    )

    st.divider()

    if st.button(
        "🗑️ Clear Database",
        use_container_width=True
    ):

        rag.clear_database()

        st.success(
            "Vector database cleared."
        )

        st.rerun()


# ============================================================
# PDF UPLOAD
# ============================================================

st.header("1️⃣ Upload PDF")

uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# ============================================================
# PROCESS PDFS
# ============================================================

if uploaded_files:

    st.info(
        f"{len(uploaded_files)} PDF file(s) selected."
    )

    if st.button(
        "📥 Process PDFs",
        type="primary",
        use_container_width=True
    ):

        total_chunks = 0

        progress = st.progress(0)

        for index, uploaded_file in enumerate(
            uploaded_files
        ):

            temp_path = None

            try:

                # --------------------------------------------
                # Save uploaded PDF temporarily
                # --------------------------------------------

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getbuffer()
                    )

                    temp_path = temp_file.name

                # --------------------------------------------
                # Process PDF
                # --------------------------------------------

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    chunk_count = rag.add_pdf(
                        temp_path,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap
                    )

                total_chunks += chunk_count

                st.success(
                    f"✅ {uploaded_file.name} "
                    f"processed successfully — "
                    f"{chunk_count} chunks"
                )

            except Exception as error:

                st.error(
                    f"❌ Error processing "
                    f"{uploaded_file.name}"
                )

                st.exception(error)

            finally:

                if (
                    temp_path
                    and os.path.exists(temp_path)
                ):

                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass

            progress.progress(
                (index + 1)
                / len(uploaded_files)
            )

        st.success(
            f"🎉 Processing completed. "
            f"Total chunks added: {total_chunks}"
        )


# ============================================================
# QUESTION AREA
# ============================================================

st.divider()

st.header("2️⃣ Ask Questions")

question = st.text_input(
    "Ask something about your PDF",
    placeholder=(
        "Example: What are the main findings?"
    )
)


if st.button(
    "🔍 Ask Question",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    elif rag.document_count() == 0:

        st.warning(
            "Please upload and process a PDF first."
        )

    else:

        with st.spinner(
            "Searching your documents..."
        ):

            try:

                answer, sources = rag.ask(
                    question,
                    top_k=top_k
                )

                # --------------------------------------------
                # Answer
                # --------------------------------------------

                st.subheader(
                    "🤖 Answer"
                )

                st.markdown(
                    answer
                )

                # --------------------------------------------
                # Sources
                # --------------------------------------------

                st.divider()

                st.subheader(
                    "📖 Retrieved Sources"
                )

                if not sources:

                    st.info(
                        "No relevant sources found."
                    )

                else:

                    for index, source in enumerate(
                        sources,
                        start=1
                    ):

                        title = (
                            f"Source {index} — "
                            f"{source['source']} "
                            f"(Page {source['page']})"
                        )

                        with st.expander(title):

                            st.write(
                                f"**File:** "
                                f"{source['source']}"
                            )

                            st.write(
                                f"**Page:** "
                                f"{source['page']}"
                            )

                            st.write(
                                f"**Vector distance:** "
                                f"{source['distance']:.4f}"
                            )

                            st.markdown(
                                "**Retrieved passage:**"
                            )

                            st.info(
                                source["text"]
                            )

            except Exception as error:

                st.error(
                    "❌ Error while answering question."
                )

                st.exception(error)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PDF RAG Chatbot | "
    "Streamlit + ChromaDB + "
    "Sentence Transformers + PyPDF"
)