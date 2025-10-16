"""
qa_tool.py
----------------------------------------------------
Tool for answering factual questions about the document
using Gemini 2.5 Flash and context retrieved from ChromaDB.
"""

import logging
import textwrap
from typing import List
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

# Initialize Gemini client
client = genai.Client()


def _build_context_prompt(question: str, retrieved: List[dict]) -> str:
    """Builds a prompt for contextual Q&A using retrieved chunks."""
    context_sections = []
    for i, r in enumerate(retrieved, start=1):
        ctx = f"--- CHUNK {i} (score: {r.get('score')}) ---\n{r.get('text')}\n"
        context_sections.append(ctx)
    context = "\n\n".join(context_sections) if context_sections else "NO_RELEVANT_CONTEXT_FOUND"

    prompt = textwrap.dedent(f"""
    You are an expert market analyst assistant.
    Use ONLY the information in the context below to answer the question.
    If the answer is not found in the context, respond:
    "I don't know — no relevant information found in the document."

    CONTEXT:
    {context}

    QUESTION:
    {question}

    INSTRUCTIONS:
    - Keep the answer short (1–3 sentences)
    - Mention which chunk(s) you used (e.g., "Source: CHUNK 1")
    - Do not invent facts or use external knowledge

    ANSWER:
    """).strip()
    return prompt


def answer_question(user_question: str, top_k: int = 3, collection_name: str = "innovate_inc") -> str:
    """Perform Q&A using Gemini 2.5 Flash."""
    if not user_question.strip():
        return "Error: empty question."

    retrieved = search_similar(query_text=user_question, collection_name=collection_name, top_k=top_k)
    logger.info("Retrieved %d chunks for QA", len(retrieved))

    prompt = _build_context_prompt(user_question, retrieved)

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"temperature": 0.0}
        )
        return response.text.strip()
    except Exception as e:
        logger.error(f"Gemini QA failed: {e}")
        return f"Error: Gemini QA failed ({e})"


if __name__ == "__main__":
    print(answer_question("What are Innovate Inc.'s weaknesses?"))
