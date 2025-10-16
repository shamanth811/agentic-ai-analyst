"""
decider.py
----------------------------------------------------
Gemini 2.5-based router that decides which tool to invoke:
  - "qa"       → Q&A tool
  - "summary"  → Summarization tool
  - "extract"  → Structured data extraction tool

Uses `google-genai` new SDK interface.
"""

import os
import re
import logging
from google import genai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Initialize Gemini Client ---
if not os.getenv("GEMINI_API_KEY"):
    raise EnvironmentError("Missing GEMINI_API_KEY. Please set it in your .env file.")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def craft_prompt(user_query: str) -> str:
    """Prompt asking Gemini to pick a tool label."""
    return f"""
You are a routing assistant that must respond with EXACTLY one word:
Either "qa", "summary", or "extract".

Rules:
- Use "qa" for factual or direct informational questions.
- Use "summary" for requests to summarize or find key points.
- Use "extract" for requests about structured data, JSON, or fields.

Examples:
Q: What are Innovate Inc.'s weaknesses? → qa
Q: Summarize the report in 3 lines. → summary
Q: Extract SWOT analysis as JSON. → extract

Now classify this query:
{user_query}

Answer only with one word (qa/summary/extract).
    """.strip()


def decide_tool(user_query: str) -> str:
    """Decide which tool should handle the query using Gemini 2.5 Flash."""
    try:
        prompt = craft_prompt(user_query)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"temperature": 0.0},
        )
        raw = response.text.strip().lower()
        logger.info(f"Raw decider output: {raw}")
    except Exception as e:
        logger.error(f"Gemini decider failed: {e}")
        raw = ""

    # Sanitize
    raw = re.sub(r'[^a-z]', '', raw)
    if raw not in {"qa", "summary", "extract"}:
        text = user_query.lower()
        if any(w in text for w in ("json", "extract", "swot", "table", "fields")):
            return "extract"
        elif any(w in text for w in ("summary", "summarize", "overview", "findings", "key points")):
            return "summary"
        else:
            return "qa"
    return raw


if __name__ == "__main__":
    print("Decider test:")
    print("Query → Tool")
    print("----------------")
    print("Extract SWOT as JSON →", decide_tool("Extract SWOT as JSON"))
    print("Summarize the report →", decide_tool("Summarize the report"))
    print("Who are competitors →", decide_tool("Who are the main competitors?"))
