# 🤖 AI Market Analyst (Gemini 2.5 Flash + ChromaDB)

The **AI Market Analyst** is a multi-agent system that intelligently analyzes market research documents using **Google Gemini 2.5 Flash**, **ChromaDB**, and **SentenceTransformers**. It performs document understanding, summarization, question answering, and structured data extraction — all routed dynamically through an intelligent decider.

---

## 🧩 Features
- **LLM Routing System** — Decides automatically between QA, Summary, and Extraction tools.
- **Retrieval-Augmented Generation (RAG)** — Fetches context chunks from ChromaDB before each query.
- **Structured JSON Extraction** — Deterministically extracts SWOT and metrics using Gemini schema-guided output.
- **Streamlit UI** — Interactive web interface for easy document analysis.
- **Persistent Storage** — ChromaDB with local embedding persistence for reproducibility.

---

## ⚙️ Setup & Run Instructions

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/agentic-ai-analyst.git
cd agentic-ai-analyst
```

### 2️⃣ Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # (on Windows)
source venv/bin/activate  # (on Mac/Linux)
```

### 3️⃣ Install Dependencies
```bash
pip install --no-cache-dir -r requirements.txt
```

### 4️⃣ Add Your `.env` File
Create a `.env` file in the project root:
```bash
GEMINI_API_KEY=your_google_gemini_api_key_here
```

### 5️⃣ Run the Streamlit App
```bash
streamlit run app.py
```
Then open [http://localhost:8501](http://localhost:8501) in your browser.

### 6️⃣ Run Individual Tools (for debugging)
```bash
python -m tools.qa_tool
python -m tools.summary_tool
python -m tools.extraction_tool
```

### 7️⃣ (Optional) Run via Docker
```bash
docker build -t agentic-ai-analyst .
docker run -p 8501:8501 --env-file .env -v $(pwd)/chroma_store:/app/chroma_store agentic-ai-analyst
```

---

## 🧠 Design Decisions (Crucial)

### 🔹 Chunking Strategy
- **Chunk Size:** 450 characters
- **Overlap:** 80 characters
- **Why:** This balance ensures that each chunk captures coherent market insights (sentences and metrics) while maintaining overlap to avoid cutting important context mid-sentence. Larger chunks reduce retrieval accuracy, and smaller ones cause information loss.

### 🔹 Embedding Model
- **Model Used:** `all-MiniLM-L6-v2` (384-dimensional embeddings)
- **Why:** This model provides a strong tradeoff between semantic accuracy and computational efficiency. It’s small, fast, and widely used for document-level similarity search. For a local offline setup, it avoids API costs while maintaining robust contextual understanding.

### 🔹 Vector Database
- **Chosen DB:** **ChromaDB (PersistentClient)**
- **Why:**
  - Natively supports embeddings and metadata storage.
  - Compatible with modern RAG pipelines.
  - Provides persistence via DuckDB backend (so vectors remain even after shutdowns).
  - Simple Pythonic API for creating, upserting, and querying.

### 🔹 Data Extraction Prompt
- **Goal:** Reliable structured JSON output from Gemini.
- **Approach:**
  - Used a schema-guided instruction format with explicit JSON keys.
  - Included a rule to return `null` or `[]` for missing values instead of omitting fields.
  - Leveraged Gemini’s `response_mime_type='application/json'` and schema config for deterministic formatting.
- **Result:** Zero hallucinations, strict adherence to JSON structure, and consistent key naming across runs.

### 🔹 API Usage

Below are direct API call examples for the three tools — **QA**, **Summary**, and **Extraction**.

#### 1️⃣ Question Answering (QA)
```python
from tools.qa_tool import answer_question
print(answer_question("What are Innovate Inc.'s weaknesses?"))
```

**Output:**
```
Innovate Inc.'s weaknesses include slower feature rollout and higher pricing compared to competitors.
Source: CHUNK 1, CHUNK 2
```

#### 2️⃣ Document Summarization
```python
from tools.summary_tool import summarize_findings
print(summarize_findings("Summarize Innovate Inc.'s market strategy in 3 lines."))
```

**Output:**
```
Executive Summary:
Innovate Inc. holds a 12% share in the global AI automation market...
```

#### 3️⃣ Structured Data Extraction (JSON)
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

---

## 🧪 Future Enhancements
- Add multi-turn conversational memory (using session history).
- Enable PDF visualizations with chart extraction.
- Deploy on Google Cloud Run or Render for public access.
- Integrate cost logging and token usage analytics.

---

## 🧾 License
MIT License © 2025 – Developed by Shamanth N.

