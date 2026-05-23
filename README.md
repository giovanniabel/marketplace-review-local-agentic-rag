# Aether Reviews: Agentic RAG Product Intelligence Pipeline

An end-to-end, production-grade local **Agentic RAG (Retrieval-Augmented Generation) Pipeline** designed to ingest, embed, index, and reason over web-scraped product reviews. The system uses a LangChain-driven tool-calling agent to dynamically query a local vector database and deliver high-fidelity sentiment analysis and product intelligence.

---

## 🏛️ System Architecture

The pipeline is decoupled into four isolated phases: **Data Acquisition**, **Knowledge Indexing**, **Agentic Reasoning**, and **High-Fidelity Presentation**.

```mermaid
flowchart TD
    subgraph Data_Acquisition ["1. Data Acquisition"]
        A[Amazon Product Pages] -->|Bright Data Proxy API| B[Resilient Web Scraper]
        B -->|JSON Lines Serialization| C[(Raw Data Store: data.jsonl)]
    end

    subgraph Knowledge_Indexing ["2. Knowledge Indexing"]
        C --> D[Document Loader]
        D -->|Character Spanned Splitter| E[Semantic Text Chunking]
        E -->|Ollama: mxbai-embed-large| F[Vector Embeddings Model]
        F --> G[(Local Vector Index: Qdrant DB)]
    end

    subgraph Agentic_Reasoning ["3. Agentic Reasoning"]
        H[User Query] --> I[LangChain Agent Executor]
        I -->|Agent Logic Loop| J{Requires Context?}
        J -->|Yes| K[Tool: retrieve]
        K -->|Similarity Search k=2| G
        G -->|Document Serializer| K
        K -->|Context Injected| I
        J -->|No / Pure Synthesis| L[LLM: Llama 3.2 3B]
        I -->|Prompt Template| L
        L -->|Response Synthesis| M[AI Message with Sources]
    end

    subgraph High_Fidelity_Presentation ["4. Presentation Layer"]
        M --> N[Aether Reviews UI: Streamlit]
        N -->|Regex Parser| O[Verified Reference badge Parser]
        O -->|Rendered Glassmorphism View| P[User UI]
    end
    
    style Data_Acquisition fill:#1e1e2f,stroke:#7f00ff,stroke-width:2px;
    style Knowledge_Indexing fill:#1e1e2f,stroke:#06b6d4,stroke-width:2px;
    style Agentic_Reasoning fill:#1e1e2f,stroke:#ec4899,stroke-width:2px;
    style High_Fidelity_Presentation fill:#1e1e2f,stroke:#10b981,stroke-width:2px;
```

---

## 🛠️ Tech Stack & Engineering Choices

| Component | Technical Implementation | Rationale |
| :--- | :--- | :--- |
| **Data Scraping** | Bright Data Proxy API Integration | Ensures resilient, anti-bot-resistant data extraction from high-security domains (e.g., Amazon product and review structures). |
| **Orchestration** | LangChain Core (Agents & Tools) | Implements an **Agentic RAG pattern** (via `create_tool_calling_agent`) instead of a basic sequence chain. The agent dynamically decides when local knowledge retrieval is required. |
| **LLM Engine** | Ollama (`llama3.2:3b`) / Configurable Hosted Provider | Local execution ensures data privacy, zero-cost development iterations, and latency optimization. |
| **Embeddings** | Ollama (`mxbai-embed-large`) | State-of-the-art local 1024-dimension embedding model trained specifically for search and retrieval similarity accuracy. |
| **Vector Index** | Qdrant DB / Pinecone-ready | Lightweight local persistence supporting rapid vector index CRUD operations and semantic similarity queries. |
| **Front-End Layer** | Streamlit (Custom styled + Custom CSS injection) | High-fidelity design utilizing responsive glassmorphic cards, radial background mesh gradients, animated messages, and custom DOM overrides. |

---

## ⚡ Key Technical Features & Implementations

### 1. Dynamic Tool-Calling Agent Loop
Unlike static RAG systems that force a retriever lookup on every prompt, Aether uses an **Agent Executor** that reasons about the user's intent. The agent has access to a specialized, type-safe `@tool` called `retrieve`. 
* **Self-directed querying**: The LLM analyzes the question and constructs the exact semantic search parameter mapping needed for the Qdrant similarity search query.

### 2. Verified Reference Badge Parsing
Instead of spewing raw, unformatted URL text (like long Amazon referral links), the frontend engine incorporates a custom regex compilation step that intercepts assistant responses:
* Extracts and sanitizes the source URLs.
* Strips trailing text clutter.
* Dynamically compiles and injects responsive, clean HTML capsules into the Streamlit DOM, mapping links to readable tags (e.g., `Amazon Store Page 🛒` or `Lenovo Product Details 🎮`).

### 3. Session Diagnostics Sidebar
Designed for transparency, the system tracks real-time database, model, and activity states, reporting:
* Active reasoning model and embedding provider.
* Active Vector Store storage directory location.
* Live message counter to monitor state footprint.

---

## 🚀 Execution & Pipeline Setup

### 1. Environment Variables Config (`.env`)
Provide the following configuration to coordinate the local/remote providers:
```ini
# Vector Database Specs
DATABASE_LOCATION="qdrant_db"
COLLECTION_NAME="rag_data"

# LLM & Embeddings Provider Configuration
EMBEDDING_MODEL="mxbai-embed-large"
CHAT_MODEL="llama3.2:3b"
MODEL_PROVIDER="ollama"

# External Integrations (Optional)
PINECONE_API_KEY="your_pinecone_key"
BRIGHTDATA_API_KEY="your_brightdata_key"
```

### 2. Pipeline Execution Steps
Execute the pipeline segments sequentially:

```bash
# 1. Scrape raw product data and reviews
python 1_scraping_amazon.py

# 2. Extract, chunk, embed, and ingest into the local vector index
python 2_chunking_embedding_ingestion.py

# 3. Launch the high-fidelity agentic intelligence UI
streamlit run 3_chatbot.py
```
