# AI Market Analyst (Gemini 2.5 Flash + ChromaDB)

A Streamlit app that answers questions over a market-research document with **Gemini 2.5 Flash**, **ChromaDB** and **sentence-transformers**. A Gemini "decider" reads each query and routes it to one of three tools: retrieval-augmented question answering, summarisation, or schema-constrained JSON extraction.

It is a single-document tool that runs on your machine. There is no hosted demo.

## Features

- **Query routing** — the decider picks QA, summary or extraction for each question.
- **Retrieval-augmented generation** — context chunks are pulled from ChromaDB before each model call.
- **Structured JSON extraction** — SWOT and metrics extracted with Gemini's schema-guided output (`response_mime_type="application/json"` plus a response schema).
- **Streamlit UI** — load a document, build embeddings, ask questions.
- **Local persistence** — ChromaDB keeps the embeddings on disk between runs.

## Setup & Run Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/shamanth811/agentic-ai-analyst.git
cd agentic-ai-analyst
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate # (on Windows)
source venv/bin/activate # (on Mac/Linux)
```

### 3. Install Dependencies
```bash
pip install --no-cache-dir -r requirements.txt
```

### 4. Add Your `.env` File
Create a `.env` file in the project root:
```bash
GEMINI_API_KEY=your_google_gemini_api_key_here
```

### 5. Run the Streamlit App
```bash
streamlit run app.py
```
Then open [http://localhost:8501](http://localhost:8501) in your browser.

### 6. Run Individual Tools (for debugging)
```bash
python -m tools.qa_tool
python -m tools.summary_tool
python -m tools.extraction_tool
```

### 7. (Optional) Run via Docker
```bash
docker build -t agentic-ai-analyst .
docker run -p 8501:8501 --env-file .env -v $(pwd)/chroma_store:/app/chroma_store agentic-ai-analyst
```

---

## Design Decisions

### Chunking strategy
- **Chunk size:** 250 characters
- **Overlap:** 80 characters
- **Why:** chosen by hand for documents of this size so each chunk holds roughly a sentence or two plus enough overlap to avoid cutting a claim in half. It is not tuned against a retrieval benchmark.

### Embedding model
- **Model used:** `all-MiniLM-L6-v2` (384-dimensional embeddings)
- **Why:** it runs locally, so building the index costs nothing in API calls and is fast on CPU.

### Vector database
- **Chosen DB:** **ChromaDB**
- **Why:** embeddings and metadata live in one place, it persists to a local SQLite file, and the query API is small.

### Extraction prompt
- **Goal:** structured JSON output from Gemini.
- **Approach:** a schema-guided instruction format with explicit keys, a rule to return `null` or `[]` for values the document does not state instead of inventing them, and `response_mime_type="application/json"` with a response schema.
- **What this does and does not do:** it keeps the JSON shape stable across runs. The values themselves are model output and can still be wrong, so they should be checked against the source document before use.

### API usage

Below are direct API call examples for the three tools — **QA**, **Summary**, and **Extraction**.

#### 1. Question Answering (QA)
```python
from tools.qa_tool import answer_question
print(answer_question("What are Innovate Inc.'s weaknesses?"))
```

**Output:**
```
Innovate Inc.'s weaknesses include slower feature rollout and higher pricing compared to competitors.
Source: CHUNK 1, CHUNK 2
```

#### 2. Document Summarization
```python
from tools.summary_tool import summarize_findings
print(summarize_findings("Summarize Innovate Inc.'s market strategy in 3 lines."))
```

**Output:**
```
Executive Summary:
Innovate Inc. holds a 12% share in the global AI automation market...
```

#### 3. Structured Data Extraction (JSON)
```python
from tools.extraction_tool import extract_structured_data
import json
print(json.dumps(extract_structured_data("Extract SWOT and market share"), indent=2))
```

**Output:**
```json
{
  "Market_Size": "$15 billion",
  "CAGR": "22%",
  "Market_Share": { "Innovate Inc.": "12%" },
  "Competitors": [
    {"name": "Synergy Systems", "market_share": "18%"},
    {"name": "FutureFlow", "market_share": "15%"}
  ],
  "SWOT": {
    "Strengths": ["Strong architecture", "Customer loyalty"],
    "Weaknesses": ["Slow feature rollout", "High price"],
    "Opportunities": ["Expand into healthcare"],
    "Threats": ["Aggressive pricing"]
  },
  "Conclusion": "Innovate Inc. is well-positioned for growth."
}
```

The outputs above are from the sample document in `data/`, not measured results.

---

## Limitations

- One document at a time, held in `data/` and `chroma_store/` on the local disk.
- Answer quality is not evaluated: there is no test set or scoring harness, so treat answers as a first pass.
- Gemini is called once per query, so cost scales with usage and there is no caching.

## Future Enhancements

- Add multi-turn conversational memory (using session history).
- Enable PDF visualizations with chart extraction.
- Deploy on Google Cloud Run or Render for public access.
- Integrate cost logging and token usage analytics.
