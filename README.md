# 🔍 RAG Enterprise Document Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline that lets your team ask questions against internal documents — PDFs, DOCX, Confluence pages, S3 buckets — and get grounded, cited answers powered by Claude.

---

## ✨ What it does

Upload your company's documents once. Ask questions in plain English. Get answers with citations back to the exact source chunk.

```
User:      "What's our parental leave policy for contractors?"
Assistant: "Contractors are eligible for 6 weeks unpaid leave [HR-Policy-2024.pdf, p.4].
            Full-time employees receive 16 weeks paid [HR-Policy-2024.pdf, p.2]."
```

---

## 🏗️ Pipeline Overview

```
Documents  →  Ingestion  →  Chunking  →  Embedding  →  Vector Store
                                                              ↓
User Query →  Query Transform  →  Retrieval  →  Reranking  →  LLM  →  Answer + Citations
```

| Stage | What happens |
|-------|-------------|
| **1. Ingestion & Parsing** | Extracts text, tables, metadata from PDF/DOCX/HTML/S3 |
| **2. Chunking** | Splits into 512-token overlapping chunks with parent context |
| **3. Embedding & Indexing** | Converts chunks to vectors, stores in Qdrant with BM25 hybrid index |
| **4. Retrieval & Reranking** | ANN top-20 → Cohere cross-encoder rerank → top-5 |
| **5. Generation + Guardrails** | Claude answers strictly from context, output is faithfulness-checked |

---

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/rag-enterprise-assistant.git
cd rag-enterprise-assistant
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
cp .env.example .env
# Fill in your API keys in .env
```

### 3. Start the vector store (Docker)

```bash
docker-compose up -d qdrant
```

### 4. Ingest your documents

```bash
python scripts/ingest.py --source ./data/raw --dept "hr"
```

### 5. Ask a question

```bash
python scripts/query.py "What is our remote work policy?"
```

Or launch the API:

```bash
uvicorn src.api:app --reload
# → http://localhost:8000/docs
```

---

## 📂 Project Structure

```
rag-enterprise-assistant/
├── src/
│   ├── ingestion/          # Document loaders, OCR, metadata extraction
│   ├── chunking/           # Recursive, semantic, parent-child chunkers
│   ├── embedding/          # Embedding models, batch processing
│   ├── retrieval/          # ANN search, hybrid BM25+dense, query expansion
│   ├── generation/         # Prompt templates, Claude integration
│   ├── guardrails/         # Faithfulness check, PII filter, citation parser
│   ├── utils/              # Logging, config loader, token counters
│   └── api.py              # FastAPI app
├── tests/                  # Unit + integration tests (pytest)
├── configs/                # YAML configs per environment
├── scripts/                # CLI: ingest.py, query.py, eval.py
├── data/
│   ├── raw/                # Drop your source documents here
│   ├── processed/          # Cleaned text + metadata (auto-generated)
│   └── indexes/            # Local FAISS indexes for dev
├── docs/                   # Architecture diagrams, ADRs
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## ⚙️ Configuration

Edit `configs/default.yaml` or override with env vars:

```yaml
embedding:
  model: "text-embedding-3-large"
  batch_size: 32

chunking:
  strategy: "recursive"       # recursive | semantic | parent_child
  chunk_size: 512
  chunk_overlap: 64

retrieval:
  top_k_fetch: 20
  top_k_rerank: 5
  use_hybrid: true            # BM25 + dense

generation:
  model: "claude-sonnet-4-20250514"
  max_tokens: 1024
  temperature: 0

guardrails:
  faithfulness_threshold: 0.75
  pii_filter: true
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=src --cov-report=html   # with coverage
```

---

## 📊 Evaluation (RAGAS)

```bash
python scripts/eval.py --dataset data/eval_questions.json
```

Outputs faithfulness, answer relevancy, and context precision scores.

---

## 🔑 Required API Keys

| Key | Where to get it |
|-----|----------------|
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) — for embeddings |
| `COHERE_API_KEY` | [cohere.com](https://cohere.com) — for reranking (optional) |

---

## 🛠️ Tech Stack

- **LLM**: Claude (Anthropic)
- **Embeddings**: OpenAI `text-embedding-3-large` or `e5-large-v2` (open-source)
- **Vector Store**: Qdrant (cloud or self-hosted)
- **Orchestration**: LangChain
- **Reranking**: Cohere Rerank v3
- **API**: FastAPI
- **Eval**: RAGAS

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/semantic-chunking`
3. Commit your changes: `git commit -m "feat: add semantic chunking strategy"`
4. Push and open a Pull Request

Please run `pytest` and `ruff check src/` before submitting.

---

## 📄 License

MIT — see [LICENSE](LICENSE)
