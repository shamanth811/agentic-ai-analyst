"""
vector_store.py
----------------------------------------------------
Wrapper around ChromaDB for:
  - Persistent client (new Chroma API)
  - Similarity search
  - Fallback retrieval of all chunks
"""

import os
import logging
from typing import List, Dict, Any
import chromadb
from core.embeddings import _embed_sentence_transformer as get_embeddings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_PERSIST_DIR = "./chroma_store"


# -------------------------------------------------------------
# Persistent Chroma Client (new API)
# -------------------------------------------------------------
def create_chroma_client(persist_directory: str = DEFAULT_PERSIST_DIR):
    """Creates or connects to a local persistent Chroma client."""
    try:
        client = chromadb.PersistentClient(path=persist_directory)
        logger.info("Using PersistentClient (new Chroma API).")
        return client
    except Exception as e:
        logger.warning(f"PersistentClient failed: {e}. Falling back to legacy mode.")
        from chromadb.config import Settings
        return chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=persist_directory))


# -------------------------------------------------------------
# Get or Create Collection
# -------------------------------------------------------------
def get_or_create_collection(collection_name: str = "innovate_inc", persist_directory: str = DEFAULT_PERSIST_DIR):
    """Get or create a Chroma collection."""
    client = create_chroma_client(persist_directory)
    try:
        collection = client.get_collection(collection_name)
    except Exception:
        collection = client.create_collection(name=collection_name)
    return collection


# -------------------------------------------------------------
# Fallback — Retrieve All Chunks
# -------------------------------------------------------------
def get_all_chunks(collection_name: str = "innovate_inc", persist_directory: str = DEFAULT_PERSIST_DIR):
    """Retrieve all chunks from the collection (used for summarization fallback)."""
    try:
        collection = get_or_create_collection(collection_name, persist_directory)
        results = collection.get(include=["documents"])
        docs = results.get("documents", [])
        logger.info(f"Retrieved all {len(docs)} chunks from '{collection_name}'.")
        return [{"text": d, "score": 0.0} for d in docs]
    except Exception as e:
        logger.error(f"Failed to retrieve all chunks: {e}")
        return []


# -------------------------------------------------------------
# Similarity Search
# -------------------------------------------------------------
def search_similar(
    query_text: str,
    collection_name: str = "innovate_inc",
    top_k: int = 3,
    persist_directory: str = DEFAULT_PERSIST_DIR
) -> List[Dict[str, Any]]:
    """
    Search Chroma for the most relevant chunks based on query embeddings.
    Returns a list of dicts containing 'text' and 'score'.
    """
    collection = get_or_create_collection(collection_name, persist_directory)

    # Generate query embeddings
    try:
        query_embedding = get_embeddings([query_text])[0]
        logger.info(f"Generated query embeddings (dim={len(query_embedding)})")
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        raise

    try:
        results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    except Exception as e:
        # Handle dimension mismatches automatically
        if "dimension" in str(e).lower():
            logger.warning("⚠️ Detected embedding dimension mismatch. Recreating Chroma store...")
            import shutil
            shutil.rmtree(persist_directory, ignore_errors=True)
            from core.embeddings import create_embeddings_for_document
            create_embeddings_for_document("data/InnovateInc.txt")
            collection = get_or_create_collection(collection_name, persist_directory)
            results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
        else:
            logger.error(f"Chroma query failed: {e}")
            raise RuntimeError(f"Chroma query failed: {e}")

    retrieved = []
    for i, doc in enumerate(results.get("documents", [[]])[0]):
        score = results.get("distances", [[None]])[0][i]
        retrieved.append({"text": doc, "score": score})

    logger.info(f"Retrieved {len(retrieved)} chunks from '{collection_name}'")
    return retrieved


if __name__ == "__main__":
    print("Testing vector store retrieval...")
    res = search_similar("Summarize the document.")
    print(res)
