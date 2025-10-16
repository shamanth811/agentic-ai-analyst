"""
app.py
---------------------------------------------------------------
AI Market Analyst (Gemini Edition)
---------------------------------------------------------------
Workflow:
1. If data/InnovateInc.txt exists, use it automatically (no upload needed).
2. Otherwise, allow user upload (.txt or .pdf).
3. Create embeddings and store in ChromaDB.
4. User enters query.
5. Gemini Decider chooses one of three tools:
   - QA
   - Summary
   - Extraction
6. Selected tool runs and returns formatted response.

Run:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

# --- Load environment variables early ---
load_dotenv()

# Core imports
from core.embeddings import create_embeddings_for_document
from core.decider import decide_tool
from tools.qa_tool import answer_question
from tools.summary_tool import summarize_findings
from tools.extraction_tool import extract_structured_data

# === Streamlit App Config ===
st.set_page_config(page_title="AI Market Analyst", page_icon="🤖", layout="centered")
st.title("🤖 AI Market Analyst")
st.write("Analyze or query a market research document using Gemini 2.5 Flash + ChromaDB + SentenceTransformer embeddings.")

# --- Initialize session state ---
if "embeddings_done" not in st.session_state:
    st.session_state.embeddings_done = False
if "file_path" not in st.session_state:
    st.session_state.file_path = None

# === Step 1: Load default or uploaded file ===
st.header("Step 1: Document Setup")

default_path = os.path.join("data", "InnovateInc.txt")
os.makedirs("data", exist_ok=True)

# Case 1: Default document exists
if os.path.exists(default_path):
    st.session_state.file_path = default_path
    st.info(f"📄 Using default document: `{default_path}`")

    # Create embeddings only once per session
    if not st.session_state.embeddings_done:
        try:
            info = create_embeddings_for_document(path=default_path)
            st.session_state.embeddings_done = True
            st.success(f"✅ Embeddings created for default file ({info['n_chunks']} chunks stored)")
        except Exception as e:
            st.error(f"Embedding creation failed for default file: {e}")
            st.session_state.embeddings_done = False

# Case 2: User uploads a new file
else:
    uploaded_file = st.file_uploader("Upload a .txt or .pdf file", type=["txt", "pdf"])
    if uploaded_file:
        file_path = os.path.join("data", uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.session_state.file_path = file_path

        st.info("📄 File uploaded successfully. Creating embeddings...")
        try:
            info = create_embeddings_for_document(path=file_path)
            st.session_state.embeddings_done = True
            st.success(f"✅ Embeddings created successfully! ({info['n_chunks']} chunks stored)")
        except Exception as e:
            st.error(f"Embedding creation failed: {e}")
            st.session_state.embeddings_done = False

# === Step 2: Query Section ===
st.header("Step 2: Ask a Question or Task")

if not st.session_state.embeddings_done:
    st.warning("Please ensure a document is embedded first.")
else:
    query = st.text_area(
        "Enter your question or task (e.g., 'Summarize the market report', 'Extract SWOT as JSON', 'Who are the competitors?')"
    )

    if st.button("Run Analysis 🚀"):
        if not query.strip():
            st.warning("Please enter a query before running analysis.")
        else:
            st.info("🤔 Deciding which tool to use...")
            try:
                tool_choice = decide_tool(query)
                st.success(f"🧭 Tool Selected: `{tool_choice}`")
            except Exception as e:
                st.error(f"Decider failed: {e}")
                tool_choice = "qa"  # fallback

            try:
                if tool_choice == "qa":
                    result = answer_question(query)
                    st.subheader("📘 Answer")
                    st.write(result)

                elif tool_choice == "summary":
                    result = summarize_findings(user_query=query)
                    st.subheader("📊 Summary")
                    st.write(result)

                elif tool_choice == "extract":
                    result = extract_structured_data(user_query=query)
                    st.subheader("📦 Structured Data (JSON)")
                    st.json(result)

                else:
                    st.error("Unknown tool selected.")
            except Exception as e:
                st.error(f"Error running tool: {e}")

# === Footer ===
st.markdown("---")
st.caption("Built with Gemini 2.5 Flash, ChromaDB, and Streamlit.")
