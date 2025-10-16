"""
extraction_tool.py
----------------------------------------------------
Extracts structured data (SWOT, metrics, competitors)
from document context using Gemini 2.5 Flash.

Optimized for:
  ✅ Deterministic JSON output (schema-guided)
  ✅ Broader recall (top_k=12)
  ✅ Resilient parsing even under token truncation
"""

import json
import logging
import textwrap
from typing import List, Dict
from google import genai
from core.vector_store import search_similar
import os
from dotenv import load_dotenv
load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise EnvironmentError("❌ Missing GEMINI_API_KEY in environment or .env file.")

from google import genai
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

client = genai.Client()


# -------------------------------------------------------------
# Prompt Construction
# -------------------------------------------------------------
def _build_extraction_prompt(retrieved: List[Dict], user_query: str) -> str:
    """Builds a schema-driven extraction prompt."""
    if not retrieved:
        return f"No context found for '{user_query}'. Return an empty JSON object."

    context = ""
    for i, r in enumerate(retrieved, start=1):
        context += f"--- CHUNK {i} ---\n{r.get('text')}\n\n"

    prompt = textwrap.dedent(f"""
    You are an expert data extraction agent.
    Analyze the provided context and produce a single valid JSON object capturing
    Innovate Inc.'s market research information.

    The user request is: "{user_query}"

    CONTEXT:
    {context}

    FORMAT STRICTLY AS:
    {{
      "Market_Size": "...",
      "CAGR": "...",
      "Market_Share": {{"Innovate Inc.": "..."}},
      "Competitors": [
        {{"name": "...", "market_share": "..."}}
      ],
      "SWOT": {{
        "Strengths": ["..."],
        "Weaknesses": ["..."],
        "Opportunities": ["..."],
        "Threats": ["..."]
      }},
      "Conclusion": "..."
    }}

    RULES:
    - Include all fields, even if uncertain (use 'null' or empty array only if absolutely necessary).
    - Infer missing values where logical.
    - Respond ONLY with valid JSON — no markdown, commentary, or extra text.
    """).strip()

    return prompt


# -------------------------------------------------------------
# Main Extraction Function
# -------------------------------------------------------------
def extract_structured_data(
    user_query: str = "Extract Innovate Inc. SWOT and market share in one JSON.",
    top_k: int = 12,
    collection_name: str = "innovate_inc"
) -> Dict:
    """Extracts structured data as JSON from document context."""
    logger.info(f"Extraction triggered for query: {user_query}")
    retrieved = search_similar(query_text=user_query, collection_name=collection_name, top_k=top_k)
    logger.info("Retrieved %d chunks for extraction", len(retrieved))

    prompt = _build_extraction_prompt(retrieved, user_query)

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={
                "temperature": 0.0,
                "max_output_tokens": 2048,
                "response_mime_type": "application/json",
            },
        )

        # --- Robust JSON parsing ---
        if hasattr(response, "text") and response.text:
            return json.loads(response.text.strip())

        if hasattr(response, "candidates") and response.candidates:
            parts = response.candidates[0].content.parts
            if parts and hasattr(parts[0], "text"):
                return json.loads(parts[0].text.strip())

        logger.warning("⚠️ Gemini returned empty JSON content.")
        return {"error": "Gemini returned no structured data."}

    except Exception as e:
        logger.error(f"Gemini extraction failed: {e}")
        return {"error": f"Extraction failed: {str(e)}"}


if __name__ == "__main__":
    print(json.dumps(extract_structured_data("Extract SWOT and market share."), indent=2))
