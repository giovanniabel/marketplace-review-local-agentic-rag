# Marketplace Review: Agentic RAG Product Intelligence Pipeline

An end-to-end, production-grade local **Agentic RAG (Retrieval-Augmented Generation) Pipeline** designed to ingest, embed, index, and reason over web-scraped product reviews. The system uses a LangChain-driven tool-calling agent to dynamically query a local vector database and deliver high-fidelity sentiment analysis and product intelligence.

---

## 🏛️ System Architecture

The pipeline is decoupled into four isolated phases: **Data Acquisition**, **Knowledge Indexing**, **Agentic Reasoning**, and **Chatbot UI**.

```mermaid
flowchart TD
    subgraph Data_Acquisition ["1. Data Acquisition"]
        A["Amazon Product Pages"] -->|"Bright Data Proxy API"| B["Resilient Web Scraper"]
        B -->|"JSON Lines Serialization"| C[("Raw Data Store: data.jsonl")]
    end

    subgraph Knowledge_Indexing ["2. Knowledge Indexing"]
        C --> D["Document Loader"]
        D -->|"Character Spanned Splitter"| E["Semantic Text Chunking"]
        E -->|"Ollama: mxbai-embed-large"| F["Vector Embeddings Model"]
        F --> G[("Local Vector Index: Qdrant DB")]
    end

    subgraph Agentic_Reasoning ["3. Agentic Reasoning"]
        H["User Query"] --> I["LangChain Agent Executor"]
        I -->|"Agent Logic Loop"| J{"Requires Context?"}
        J -->|Yes| K["Tool: retrieve"]
        K -->|"Similarity Search k=2"| G
        G -->|"Document Serializer"| K
        K -->|"Context Injected"| I
        J -->|"No / Pure Synthesis"| L["LLM: Llama 3.2 3B"]
        I -->|"Prompt Template"| L
        L -->|"Response Synthesis"| M["AI Message with Sources"]
    end

    subgraph High_Fidelity_Presentation ["4. Presentation Layer"]
        M --> N["Marketplace Review UI: Streamlit"]
        N -->|"Regex Parser"| O["Verified Reference badge Parser"]
        O -->|"Rendered Glassmorphism View"| P["User UI"]
    end
  
    style Data_Acquisition fill:#1e1e2f,stroke:#7f00ff,stroke-width:2px;
    style Knowledge_Indexing fill:#1e1e2f,stroke:#06b6d4,stroke-width:2px;
    style Agentic_Reasoning fill:#1e1e2f,stroke:#ec4899,stroke-width:2px;
    style High_Fidelity_Presentation fill:#1e1e2f,stroke:#10b981,stroke-width:2px;
```

### Simplified Overview

```mermaid
flowchart TD
    subgraph Data ["1. Data Acquisition"]
        A["Amazon Pages"] -->|"Scrape"| B[("Raw Data")]
    end

    subgraph Indexing ["2. Knowledge Indexing"]
        B --> C["Embed Text"]
        C --> D[("Vector DB (Qdrant)")]
    end

    subgraph Reasoning ["3. Agentic Reasoning"]
        E["User Query"] --> F["LangChain Agent"]
        F <-->|"Retrieve Context"| D
        F --> G["LLM (Llama 3)"]
        G --> H["AI Response"]
    end

    subgraph UI ["4. Presentation"]
        H --> I["Streamlit App"]
    end
  
    style Data fill:#1e1e2f,stroke:#7f00ff,stroke-width:2px;
    style Indexing fill:#1e1e2f,stroke:#06b6d4,stroke-width:2px;
    style Reasoning fill:#1e1e2f,stroke:#ec4899,stroke-width:2px;
    style UI fill:#1e1e2f,stroke:#10b981,stroke-width:2px;
```

---

## 🛠️ Tech Stack & Engineering Choices

| Component                 | Technical Implementation                                | Rationale                                                                                                                                                                                   |
| :------------------------ | :------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Data Scraping**   | Bright Data Proxy API Integration                       | Ensures resilient, anti-bot-resistant data extraction from high-security domains (e.g., Amazon product and review structures).                                                              |
| **Orchestration**   | LangChain Core (Agents & Tools)                         | Implements an**Agentic RAG pattern** (via `create_tool_calling_agent`) instead of a basic sequence chain. The agent dynamically decides when local knowledge retrieval is required. |
| **LLM Engine**      | Ollama (`llama3.2:3b`) / Configurable Hosted Provider | Local execution ensures data privacy, zero-cost development iterations, and latency optimization.                                                                                           |
| **Embeddings**      | Ollama (`mxbai-embed-large`)                          | State-of-the-art local 1024-dimension embedding model trained specifically for search and retrieval similarity accuracy.                                                                    |
| **Vector Index**    | Qdrant DB                                               | Lightweight local persistence supporting rapid vector index CRUD operations and semantic similarity queries.                                                                                |
| **Front-End Layer** | Streamlit (Custom styled + Custom CSS injection)        | High-fidelity design utilizing responsive glassmorphic cards, radial background mesh gradients, animated messages, and custom DOM overrides.                                                |

---

## ⚡ Key Technical Features & Implementations

### 1. Dynamic Tool-Calling Agent Loop

Unlike static RAG systems that force a retriever lookup on every prompt, Marketplace Review uses an **Agent Executor** that reasons about the user's intent. The agent has access to a specialized, type-safe `@tool` called `retrieve`.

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
# Uncomment and set QDRANT_URL if you are running Qdrant via Docker
# QDRANT_URL="http://localhost:6333"

# LLM & Embeddings Provider Configuration
EMBEDDING_MODEL="mxbai-embed-large"
CHAT_MODEL="llama3.2:3b"
MODEL_PROVIDER="ollama"

# External Integrations (Optional)
BRIGHTDATA_API_KEY="your_brightdata_key"
```

### 2. Bright Data API Setup

The scraper ([scraper.py](src/scraper.py)) uses **Bright Data's Web Scraper API** to extract Amazon product reviews.

1. Create a free account at [brightdata.com](https://brightdata.com).
2. In the dashboard, go to **Web Scraper IDE** → **Datasets & Web Scraper API**.
3. Find the **Amazon Reviews** scraper (dataset ID: `gd_le8e811kzy4ggddlq`). This is a pre-built scraper that extracts review text, ratings, author names, and product metadata from Amazon product pages.
4. Copy your **API token** from the Bright Data dashboard (Settings → API tokens).
5. Paste it in your `.env` file:
   ```ini
   BRIGHTDATA_API_KEY="your_api_token_here"
   ```

The scraper triggers the Bright Data Amazon Reviews dataset and saves the scraped results to `datasets/data.json`.

### 3. Define Target Products (`products.xlsx`)

Before running the scraper, you must define which products to track.
Open the `products.xlsx` file in the root directory and specify the **Product Name** and the **Amazon URL** you want to fetch reviews from. The scraper will read directly from this file.

### 4. Download Ollama Models

The pipeline requires two local Ollama models — one for the **Agent LLM** (reasoning & response generation) and one for **Embedding** (vector similarity search). Install [Ollama](https://ollama.com) first, then pull both models:

```bash
# Agent LLM — Llama 3.2 3B (used for agentic reasoning & answer synthesis)
ollama pull llama3.2:3b

# Embedding Model — mxbai-embed-large (1024-dim vectors for semantic search)
ollama pull mxbai-embed-large
```

> **Note:** Make sure the Ollama service is running (`ollama serve`) before launching the pipeline. The models will be downloaded on first pull (~2 GB for Llama 3.2 3B, ~670 MB for mxbai-embed-large).

### 5. Run Qdrant Vector Database (Docker)

By default, the pipeline uses a lightweight local file database (`qdrant_db`). If you want to run Qdrant as a dedicated Docker service:

```bash
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant
```

*(Make sure to set `QDRANT_URL` in your `.env` if you choose the Docker route).*

### 6. Pipeline Execution Steps

Execute the pipeline segments sequentially:

```bash
# 1. Scrape raw product data and reviews
python src/scraper.py

# 2. Extract, chunk, embed, and ingest into the local vector index
python src/ingestion.py

# 3. Launch the high-fidelity agentic intelligence UI
streamlit run src/app.py
```

### 7. Production Deployment (Docker)

This repository is production-ready and containerized. You can build and run the Streamlit frontend via Docker:

```bash
# Build the Docker image
docker build -t marketplace-reviews .

# Run the container
docker run -p 8501:8501 --env-file .env marketplace-reviews
```

### 8. Testing

Unit tests are written using `pytest`. Run them to verify chunking and text splitting behavior:

```bash
pytest tests/
```

---

## 🙏 Acknowledgments

This project is heavily inspired by and builds upon the excellent work done in the [Local-RAG-with-Ollama](https://github.com/ThomasJanssen-tech/Local-RAG-with-Ollama) repository by [ThomasJanssen-tech](https://github.com/ThomasJanssen-tech).

A huge thank you to him for providing the foundational concepts and architecture that made this project possible!
