📚 PDF RAG Chatbot

An AI-powered PDF Question Answering chatbot built with Retrieval-Augmented Generation (RAG).

Upload your own PDF documents, ask questions about them, and get answers grounded in retrieved passages with source file and page citations.

✨ Features

📄 Upload one or multiple PDF files

🔎 Extract text page by page with PyPDF

✂️ Clean and split text into overlapping chunks

🧠 Generate semantic embeddings with Sentence Transformers

🗃️ Store and search vectors using ChromaDB

🤖 Generate answers using Google Gemini

📌 Display retrieved source passages, files, and page numbers

💬 Conversational chat history for follow-up questions

⚙️ Adjustable chunk size, overlap, and top-k retrieval

🚨 Friendly API/model/quota error handling

🔐 API keys stored in .env

🖥️ Streamlit web interface

🧠 Architecture

PDF Upload
    ↓
PDF Text Extraction
    ↓
Cleaning + Chunking
    ↓
Sentence Transformer Embeddings
    ↓
ChromaDB Vector Store
    ↓
User Question
    ↓
Question Embedding
    ↓
Top-K Semantic Retrieval
    ↓
Relevant Document Context
    ↓
Google Gemini
    ↓
Answer + Source/Page References

🛠️ Tech Stack

Technology

Purpose

Python

Application development

Streamlit

Web interface

PyPDF

PDF text extraction

Sentence Transformers

Text embeddings

ChromaDB

Vector database

Google Gemini

LLM answer generation

python-dotenv

Environment configuration

📁 Project Structure

rag-pdf-chatbot/
├── app.py                 # Streamlit UI
├── rag_engine.py          # RAG pipeline, retrieval and Gemini generation
├── pdf_processor.py       # PDF extraction, cleaning and chunking
├── requirements.txt       # Dependencies
├── README.md              # Documentation
├── .gitignore             # Git exclusions
├── .env                   # Local API configuration (not committed)
├── chroma_db/             # Local vector database (not committed)
├── data/                  # Optional local PDF/data directory
└── venv/                  # Virtual environment (not committed)

🚀 Installation

1. Clone the repository

git clone https://github.com/madhureddy7716/rag-pdf-chatbot.git
cd rag-pdf-chatbot

2. Create a virtual environment

Windows CMD:

python -m venv venv
venv\Scripts\activate

3. Install dependencies

python -m pip install -r requirements.txt

🔑 Gemini API Configuration

Create a .env file in the project root:

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.6-flash

Never commit your real API key to GitHub. The .gitignore excludes .env.

▶️ Run the Application

python -m streamlit run app.py

Then open the local Streamlit URL, normally:

http://localhost:8501

📖 How to Use

Upload one or more PDFs.

Click Process PDFs.

Wait for extraction, chunking, embedding, and indexing to finish.

Ask a question about the uploaded documents.

Review the generated answer and retrieved source passages.

Ask follow-up questions to test conversational memory.

Example:

What is this document about?
Explain the first topic in simple words.
Give me an example.
What are its advantages?

🔍 RAG Pipeline

Extract: PyPDF reads text page by page.

Chunk: Text is cleaned and split into overlapping chunks while preserving source/page metadata.

Embed: Sentence Transformers converts chunks into vectors.

Store: ChromaDB stores vectors, text, and metadata.

Retrieve: The user's question is embedded and compared with stored vectors.

Generate: Relevant passages are provided to Gemini as context.

Cite: The UI shows the source PDF and page for retrieved passages.

⚙️ Configuration

The sidebar lets you tune:

Retrieved chunks (top-k): number of passages returned for a question.

Chunk size: approximate text size of each chunk.

Chunk overlap: shared text between neighboring chunks.

Retrieval quality can depend heavily on these settings.

🔐 Security

Keep these local and never commit them:

.env
venv/
chroma_db/
__pycache__/
*.pyc

Never hard-code an API key in Python source files.

⚠️ Limitations

Scanned/image-only PDFs may need OCR before text can be retrieved.

PDF extraction quality depends on document structure.

Very large documents may need optimized chunking and retrieval settings.

Gemini API usage is subject to the limits and quotas of the configured account.

Local ChromaDB data is intentionally excluded from GitHub.

🔮 Future Improvements

OCR for scanned PDFs

Reranking for better retrieval

Hybrid keyword + semantic search

DOCX/TXT support

Streaming responses

Persistent conversation storage

Better citation highlighting

PDF page previews

Cloud deployment

📌 Resume Description

PDF RAG Chatbot — AI Document Question Answering System

Built an AI-powered document question-answering application using Python, Streamlit, Sentence Transformers, ChromaDB, and Google Gemini. Implemented PDF text extraction, overlapping chunking, semantic embeddings, vector similarity search, conversational memory, and source-aware answer generation with document/page references.

Skills Demonstrated

Retrieval-Augmented Generation (RAG)

Embeddings and vector search

ChromaDB

LLM integration

Prompt engineering

PDF processing

Conversational AI

Streamlit

API integration

👨‍💻 Author

Madhu Reddy

GitHub: https://github.com/madhureddy7716
