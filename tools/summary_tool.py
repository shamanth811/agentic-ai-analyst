"""
summary_tool.py
----------------------------------------------------
Summarizes document sections using Gemini 2.5 Flash.
Retrieves relevant chunks from ChromaDB and produces
a structured, human-like summary.

Optimized for:
  ✅ Smart fallback retrieval (ensures context always available)
  ✅ Clean formatting & section structure
  ✅ Balanced creativity for natural summaries
"""

import logging
import textwrap
from typing import List, Dict
from google import genai
from core.vector_store import search_similar, get_all_chunks
import os
from dotenv import load_dotenv
load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise EnvironmentError("❌ Missing GEMINI_API_KEY in environment or .env file.")

from google import genai
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Gemini client
client = genai.Client()


# -------------------------------------------------------------
# Prompt Construction
# -------------------------------------------------------------
def _build_summary_prompt(retrieved: List[Dict], user_query: str) -> str:
    """Builds a structured prompt for summarization."""
    if not retrieved:
        return textwrap.dedent(f"""
        Context retrieval returned empty results for '{user_query}'.
        Generate a concise summary based on general knowledge of
        enterprise AI workflow automation and Innovate Inc.
        """).strip()

    context = ""
    for i, r in enumerate(retrieved, start=1):
        context += f"--- CHUNK {i} (score={r.get('score', 0):.3f}) ---\n{r.get('text')}\n\n"

    prompt = textwrap.dedent(f"""
    You are an expert market research analyst.
    Summarize the provided CONTEXT into a clear, concise, and professional business summary.

    TASK: {user_query}

    FORMAT STRICTLY AS:
    Executive Summary:
    - 2–3 sentences highlighting Innovate Inc.’s market position, growth, and challenges.

    Key Findings:
    - 3–5 bullet points summarizing quantitative and qualitative insights.

    Recommended Next Steps:
    - 2–3 actionable recommendations for Innovate Inc.

    CONTEXT:
    {context}

    RULES:
    - Always include all sections, even if partially incomplete.
    - Use a professional tone and logical flow.
    - Avoid generic placeholders like “no context”.
    - Output plain text only (no markdown).
    """).strip()

    return prompt


# -------------------------------------------------------------
# Main Summarization Function
# -------------------------------------------------------------
def summarize_findings(
    user_query: str = "Summarize the report, focusing on key findings, SWOT, and recommendations.",
    top_k: int = 12,
    collection_name: str = "innovate_inc"
) -> str:
    """Summarize retrieved content using Gemini 2.5 Flash."""
    logger.info(f"Summarization triggered for query: {user_query}")

    # Step 1: Try normal retrieval
    retrieved = search_similar(
        query_text="summary overview report full context",
        collection_name=collection_name,
        top_k=top_k
    )

    # Step 2: Fallback to full context if needed
    # --- Improved Fallback Logic ---
    unique_chunks = list({r["text"] for r in retrieved})
    if len(unique_chunks) < 3:
        logger.warning("⚠️ Low diversity in retrieved chunks — falling back to all document chunks.")
        retrieved = get_all_chunks(collection_name)
    else:
        logger.info("Retrieved %d unique chunks for summary", len(unique_chunks))


    prompt = _build_summary_prompt(retrieved, user_query)

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={
                "temperature": 0.85,
                "max_output_tokens": 2048,
            },
        )

        # Handle multiple response formats from Gemini SDK
        if hasattr(response, "text") and response.text:
            return response.text.strip()
        if hasattr(response, "candidates") and response.candidates:
            parts = response.candidates[0].content.parts
            if parts and hasattr(parts[0], "text"):
                return parts[0].text.strip()

        logger.warning("⚠️ Gemini returned empty content.")
        return "⚠️ Gemini returned no summary content. Try rephrasing your query or verifying context relevance."

    except Exception as e:
        logger.error(f"Gemini summarization failed: {e}")
        return f"Error: Gemini summarization failed ({e})"


if __name__ == "__main__":
    print(summarize_findings("Summarize the full market research report in 3 lines."))
