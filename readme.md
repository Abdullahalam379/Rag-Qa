# RAG-Powered Document Q&A System

An end-to-end, modular Retrieval-Augmented Generation (RAG) application that allows users to upload documents and query them using natural language. The system optimizes document search by utilizing semantic chunking, high-dimensional vector embeddings, and localized vector storage to prevent AI hallucinations and provide fact-based answers.

---

## Key Features

* **Intelligent Document Ingestion:** Uses a recursive text-splitting strategy to parse PDFs into logical, overlapping contexts without breaking critical sentences.
* **Semantic Vector Search:** Powered by OpenAI's text-embedding-3-small model and stored locally inside a high-performance FAISS index database.
* **Contextual Response Generation:** Integrates LangChain orchestration with gpt-4o-mini to strictly answer user queries using only retrieved text data.
* **Conversational UI & State Management:** Features a clean, interactive chat interface built with Streamlit that retains query history across session states.

---

## Project Architecture

```text
rag-document-qa/
├── data/                   # Directory for raw user document uploads (e.g., PDFs)
├── vectorstore/            # Stores the localized FAISS index binaries and metadata
├── modules/                # Reusable backend core logic modules
│   ├── __init__.py
│   ├── ingestion.py        # PDF text extraction and advanced chunking logic
│   ├── vector_engine.py    # OpenAI embedding configuration & FAISS management
│   └── rag_chain.py        # LangChain orchestration and prompt structuring
├── app.py                  # Main entrance script for the Streamlit UI interface
├── .env                    # Local environment secrets configuration
├── .gitignore              # Specifies tracking exclusions for Git
└── requirements.txt        # Managed Python library dependencies

Tech Stack & Tooling
Framework: LangChain, LangChain-Community, LangChain-OpenAI

Vector Store: FAISS (Facebook AI Similarity Search)

LLM Engine: OpenAI gpt-4o-mini & text-embedding-3-small

Interface: Streamlit Web Framework

Parsing Utilities: PyPDF, Python-Dotenv

Installation & Setup
1. Clone the Repository
Bash
git clone [https://github.com/yourusername/rag-document-qa.git](https://github.com/yourusername/rag-document-qa.git)
cd rag-document-qa
2. Configure Your Virtual Environment
Bash
python -m venv .venv
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate
3. Install Dependencies
Bash
pip install -r requirements.txt
4. Set Up Environment Variables
Create a .env file in the root directory and append your secure API credentials:

Plaintext
OPENAI_API_KEY=your_actual_openai_api_key_here
How to Run the Application
Step 1: Ingest Documents & Initialize Vector Engine
Place your target PDF document (e.g., amazon-business-faq.pdf) inside the data/ directory. Run the vectorization process to build your application's brain database:

Bash
python -m modules.vector_engine
Step 2: Spin Up the Streamlit Web Application
Once the vector store is created successfully under vectorstore/db_faiss/, boot your live UI frontend client:

Bash
streamlit run app.py
Your default browser will launch automatically to http://localhost:8501, rendering your custom conversational assistant.