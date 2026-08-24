import os
from typing import List, Dict

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai

from pdf_processor import process_pdf


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "pdf_documents"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

DEFAULT_TOP_K = 5
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash"
)


# ============================================================
# RAG ENGINE
# ============================================================

class RAGEngine:

    def __init__(self):

        # ----------------------------------------------------
        # Embedding model
        # ----------------------------------------------------

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

        # ----------------------------------------------------
        # ChromaDB
        # ----------------------------------------------------

        self.chroma_client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        self.collection = (
            self.chroma_client.get_or_create_collection(
                name=COLLECTION_NAME
            )
        )

        # ----------------------------------------------------
        # Gemini API
        # ----------------------------------------------------

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. "
                "Add it to your .env file."
            )

        self.gemini_client = genai.Client(
            api_key=api_key
        )


    # ========================================================
    # CREATE EMBEDDINGS
    # ========================================================

    def create_embeddings(
        self,
        texts: List[str]
    ):

        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.tolist()


    # ========================================================
    # ADD PDF
    # ========================================================

    def add_pdf(
        self,
        pdf_path: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    ):

        chunks = process_pdf(
            pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        if not chunks:
            raise ValueError(
                "No readable text was found in this PDF."
            )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.create_embeddings(
            texts
        )

        ids = [
            chunk["id"]
            for chunk in chunks
        ]

        metadatas = [
            {
                "source": chunk["source"],
                "page": int(chunk["page"])
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(chunks)


    # ========================================================
    # SEARCH
    # ========================================================

    def search(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K
    ):

        question_embedding = self.create_embeddings(
            [question]
        )[0]

        total_documents = self.collection.count()

        if total_documents == 0:
            return []

        top_k = min(
            top_k,
            total_documents
        )

        results = self.collection.query(
            query_embeddings=[
                question_embedding
            ],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        documents = results.get(
            "documents",
            [[]]
        )[0]

        metadatas = results.get(
            "metadatas",
            [[]]
        )[0]

        distances = results.get(
            "distances",
            [[]]
        )[0]

        retrieved = []

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            retrieved.append(
                {
                    "text": document,
                    "source": metadata.get(
                        "source",
                        "Unknown"
                    ),
                    "page": metadata.get(
                        "page",
                        "Unknown"
                    ),
                    "distance": distance
                }
            )

        return retrieved


    # ========================================================
    # GENERATE ANSWER WITH GEMINI
    # ========================================================

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict]
    ):

        if not retrieved_chunks:

            return (
                "I could not find relevant information "
                "in the uploaded documents."
            )

        # ----------------------------------------------------
        # Build context
        # ----------------------------------------------------

        context_parts = []

        for index, chunk in enumerate(
            retrieved_chunks,
            start=1
        ):

            context_parts.append(
                f"""
SOURCE {index}
File: {chunk['source']}
Page: {chunk['page']}

Content:
{chunk['text']}
"""
            )

        context = "\n\n".join(
            context_parts
        )

        # ----------------------------------------------------
        # Prompt
        # ----------------------------------------------------

        prompt = f"""
You are a helpful PDF document question-answering assistant.

Answer the user's question using ONLY the document
context provided below.

IMPORTANT RULES:

1. Do not invent information.
2. Do not use outside knowledge.
3. If the answer is not present in the documents,
   say that the information was not found.
4. Give a clear and concise answer.
5. Include page citations.
6. Use this citation format:

[Source 1, Page 3]

7. Only cite sources that actually support the answer.
8. If multiple sources support the answer,
   cite all relevant sources.

DOCUMENT CONTEXT:

{context}


USER QUESTION:

{question}


Now answer the question using only the document context.
"""

        # ----------------------------------------------------
        # Gemini request
        # ----------------------------------------------------

        response = self.gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if not response or not response.text:

            return (
                "Gemini returned an empty response."
            )

        return response.text


    # ========================================================
    # ASK
    # ========================================================

    def ask(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K
    ):

        retrieved_chunks = self.search(
            question,
            top_k=top_k
        )

        answer = self.generate_answer(
            question,
            retrieved_chunks
        )

        return answer, retrieved_chunks


    # ========================================================
    # DOCUMENT COUNT
    # ========================================================

    def document_count(self):

        return self.collection.count()


    # ========================================================
    # CLEAR DATABASE
    # ========================================================

    def clear_database(self):

        try:

            self.chroma_client.delete_collection(
                COLLECTION_NAME
            )

        except Exception:

            pass

        self.collection = (
            self.chroma_client.get_or_create_collection(
                name=COLLECTION_NAME
            )
        )