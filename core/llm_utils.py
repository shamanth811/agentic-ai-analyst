"""
llm_utils.py
----------------------------------------------------
Unified Gemini (v2.5) utility for:
  - LLM calls (text generation)
  - Embedding generation (optional)

Uses the official `google-genai` SDK (new API style).
Requires:
  GEMINI_API_KEY in your environment (.env)
"""

import os
import logging
from google import genai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Client Initialization ---
if not os.getenv("GEMINI_API_KEY"):
    raise EnvironmentError("Missing GEMINI_API_KEY. Please set it in your .env file.")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# -------------------------------------------------------------
# LLM Call
# -------------------------------------------------------------
def call_llm(prompt: str, model: str = "gemini-2.5-flash", temperature: float = 0.2) -> str:
    """
    Generate text using Gemini 2.5 Flash.
    Args:
        prompt (str): The text prompt to send to the model.
        model (str): Gemini model name (default: gemini-2.5-flash).
        temperature (float): Controls randomness. Lower = more deterministic.

    Returns:
        str: Model-generated text.
    """
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={"temperature": temperature},
        )
        return response.text.strip()
    except Exception as e:
        logger.error(f"Gemini LLM call failed: {e}")
        raise RuntimeError(f"Gemini LLM call failed: {e}")


# -------------------------------------------------------------
# Embedding Generation (optional)
# -------------------------------------------------------------
def get_embeddings(texts, model: str = "text-embedding-004"):
    """
    Generate embeddings using Gemini's embedding model.
    Args:
        texts (list[str]): Texts to embed.
        model (str): Embedding model name.
    Returns:
        list[list[float]]: List of embeddings.
    """
    try:
        embeddings = []
        for text in texts:
            resp = client.models.embed_content(model=model, contents=text)
            embeddings.append(resp.embeddings[0].values)
        return embeddings
    except Exception as e:
        logger.error(f"Gemini embedding generation failed: {e}")
        raise RuntimeError(f"Gemini embedding generation failed: {e}")
