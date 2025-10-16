"""
embeddings.py
----------------------------------------------------
Creates embeddings for documents using Sentence Transformers.

Features:
  ✅ Load .txt or .pdf documents
  ✅ Chunk text into overlapping segments
  ✅ Generate embeddings locally using Sentence Transformers (no API required)
  ✅ Store vectors in ChromaDB

Functions:
  - load_document(path)
  - chunk_text(text, chunk_size=1000, overlap=200)
  - create_embeddings_for_document(path, ...)
"""

import os
import uuid
import logging
from typing import List, Dict, Any

# PDF support
try:
    from PyPDF2 import PdfReader
    PDF_SUPPORT = True
except Exception:
    PDF_SUPPORT = False

# Sentence Transformer
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

# Chroma
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except Exception:
    CHROMA_AVAILABLE = False
    chromadb = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -------------------------------------------------------------
# Document Loading
# -------------------------------------------------------------
def load_document(path: str) -> str:
    """Load and return text from .txt or .pdf."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    elif ext == ".pdf":
        if not PDF_SUPPORT:
            raise RuntimeError("PyPDF2 not installed. Install it to load PDFs.")
        reader = PdfReader(path)
        text = "\n".join([page.extract_text() or "" for page in reader.pages])
        return text
    else:
        raise ValueError("Unsupported file type. Use .txt or .pdf")


# -------------------------------------------------------------
# Chunking
# -------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> List[str]:
    """Split text into overlapping chunks."""
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
    logger.info("Created %d chunks (chunk_size=%d, overlap=%d)", len(chunks), chunk_size, overlap)
    return chunks


# -------------------------------------------------------------
# Embedding creation
# -------------------------------------------------------------
def _embed_sentence_transformer(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2"
) -> List[List[float]]:
    """Generate embeddings using SentenceTransformer (local)."""
    if not ST_AVAILABLE:
        raise RuntimeError("sentence-transformers not installed. Install it with `pip install sentence-transformers`.")
    model = SentenceTransformer(model_name)
    logger.info(f"Using local SentenceTransformer model: {model_name}")
    return model.encode(texts, show_progress_bar=True, convert_to_numpy=True).tolist()


# -------------------------------------------------------------
# Vector store management (Chroma)
# -------------------------------------------------------------
def create_chroma_client(persist_directory: str = "./chroma_store"):
    """
    Create or connect to a persistent Chroma client (new API).
    Compatible with Chroma 0.5+ versions.
    """
    if not CHROMA_AVAILABLE:
        raise RuntimeError("chromadb not installed. Install it with `pip install chromadb`.")
    try:
        # ✅ Recommended new way for persistent local storage
        client = chromadb.PersistentClient(path=persist_directory)
        logger.info("Using PersistentClient (new Chroma API).")
    except Exception as e:
        logger.warning(f"PersistentClient failed ({e}), falling back to legacy Client().")
        client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_directory
        ))
    return client


def store_embeddings_chroma(
    texts: List[str],
    embeddings: List[List[float]],
    metadata: List[Dict[str, Any]],
    collection_name: str = "innovate_inc",
    persist_directory: str = "./chroma_store",
):
    """Upsert embeddings into Chroma collection."""
    client = create_chroma_client(persist_directory)
    try:
        collection = client.get_collection(collection_name)
    except Exception:
        collection = client.create_collection(name=collection_name)

    ids = [str(uuid.uuid4()) for _ in texts]
    collection.upsert(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadata,
        ids=ids,
    )
    try:
        client.persist()
    except Exception:
        pass
    logger.info("Stored %d vectors into Chroma collection '%s'", len(ids), collection_name)
    return ids


# -------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------
def create_embeddings_for_document(
    path: str,
    chunk_size: int = 450,
    overlap: int = 80,
    embedding_model: str = "all-MiniLM-L6-v2",
    collection_name: str = "innovate_inc",
    persist_directory: str = "./chroma_store",
) -> Dict[str, Any]:
    """Complete pipeline to create embeddings for a document."""
    text = load_document(path)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise RuntimeError("No chunks produced from document.")

    logger.info(f"Creating embeddings using SentenceTransformer: {embedding_model}")
    embeddings = _embed_sentence_transformer(chunks, model_name=embedding_model)

    metadata = [
        {"source": os.path.basename(path), "chunk_index": i, "text_length": len(chunks[i])}
        for i in range(len(chunks))
    ]
    ids = store_embeddings_chroma(chunks, embeddings, metadata, collection_name, persist_directory)

    logger.info("✅ Embeddings stored successfully.")
    return {
        "n_chunks": len(chunks),
        "collection": collection_name,
        "ids": ids[:5],
        "sample_chunk": chunks[0][:200],
    }


# -------------------------------------------------------------
# CLI Test
# -------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create embeddings for a document using SentenceTransformers.")
    parser.add_argument("--path", default="data/InnovateInc.txt", help="Path to .txt or .pdf file")
    args = parser.parse_args()

    info = create_embeddings_for_document(path=args.path)
    print("Done. Summary:", info)
