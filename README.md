# DocFlix AI

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit)](https://docflix-ai.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/RanjInFlux/DocFlix-AI)

An intelligent multi-document Retrieval-Augmented Generation (RAG) system that enables conversational question answering over PDF and DOCX documents using hybrid retrieval, cross-encoder reranking, intelligent query planning, and source-grounded response generation.

## Live Demo

**Access the application:** [DocFlix AI](https://docflix-ai.streamlit.app/)

Upload PDF or DOCX documents, ask questions, compare information across multiple documents, and receive source-grounded answers with citations directly in your browser.

No local installation or personal API key is required for the hosted demo.

> The application is hosted on Streamlit Community Cloud. Initial startup may take some time if the application is inactive. Please use non-sensitive documents when testing the public demo.

## Overview

DocFlix AI addresses the challenge of extracting relevant information from large, unstructured documents. Unlike conventional document chatbots that rely solely on semantic similarity, DocFlix AI combines dense and sparse retrieval with reranking and adaptive context selection to improve evidence retrieval.

The system supports document-specific questions, cross-document comparisons, conversational follow-ups, and evidence-based responses with source citations.

The application implements a custom RAG architecture without relying on external RAG orchestration frameworks.

## Key Features

- Multi-document PDF and DOCX processing
- Dense semantic retrieval using BGE embeddings and FAISS
- Sparse keyword retrieval using BM25
- Reciprocal Rank Fusion (RRF)
- MiniLM cross-encoder reranking
- Weighted rank fusion and adaptive context selection
- Intelligent query decomposition and document-aware retrieval
- Conversational follow-up question handling
- Source-grounded answers with page and block-level citations
- Citation validation and insufficient-evidence abstention
- SHA-256-based persistent document caching
- Interactive Streamlit interface
- Retrieval diagnostics and response latency tracking
- Conversation editing, regeneration, and export
- Docker-based containerization
- Public cloud deployment

## System Architecture

```mermaid
flowchart TD
    A[PDF / DOCX Upload] --> B[SHA-256 Hash]
    B --> C{Cached Index Available?}
    C -->|Yes| H[Load Existing Indexes]
    C -->|No| D[Document Extraction]
    D --> E[Text Chunking and Metadata]
    E --> F[BGE Text Embeddings]
    E --> G[BM25 Index]
    F --> I[FAISS Vector Index]
    I --> H
    G --> H

    J[User Question] --> K[Intelligent Query Planner]
    L[Conversation History] --> K
    K --> M[Document-Aware Retrieval Tasks]

    H --> N[Dense Retrieval]
    H --> O[Sparse Retrieval]
    M --> N
    M --> O

    N --> P[Reciprocal Rank Fusion]
    O --> P
    P --> Q[MiniLM Cross-Encoder Reranking]
    Q --> R[Weighted Rank Fusion]
    P --> R
    R --> S[Adaptive Context Selection]
    S --> T[Groq LLM]
    K --> T
    T --> U[Citation Validation]
    U --> V[Source-Grounded Response]
```

## Retrieval Pipeline

### 1. Document Processing

PDF documents are processed using PyMuPDF, while DOCX documents are processed using python-docx.

Extracted text is divided into chunks with document and location metadata to enable traceable retrieval.

### 2. Hybrid Retrieval

The system combines two complementary retrieval methods:

- Dense retrieval: BGE embeddings with FAISS similarity search.
- Sparse retrieval: BM25-based keyword matching.

Reciprocal Rank Fusion combines the rankings from both retrieval methods:

$$
RRF(d) = \sum_{r \in R}\frac{1}{k + rank_r(d)}
$$

### 3. Cross-Encoder Reranking

Retrieved candidates are evaluated using the MiniLM cross-encoder, which jointly processes the query and candidate passage to estimate relevance.

Weighted rank fusion combines hybrid retrieval rankings with cross-encoder rankings to retain complementary evidence.

### 4. Intelligent Query Planning

The query planner analyzes user questions and conversation history to:

- Resolve conversational references.
- Identify relevant documents.
- Decompose compound questions into retrieval subqueries.
- Handle cross-document comparisons.
- Determine document coverage requirements.

### 5. Adaptive Context Selection

The system dynamically selects supporting passages based on question complexity, retrieval relevance, and document coverage.

This approach avoids relying on a fixed context size for every question.

### 6. Response Generation

The selected evidence is passed to the Groq-hosted GPT-OSS model for response generation.

Responses are checked against retrieved source identifiers. When sufficient evidence is unavailable, the system is instructed to abstain rather than generate unsupported answers.

### 7. Persistent Caching

Each document is assigned a SHA-256 content hash.

Generated indexes and metadata are stored on the application filesystem and reused when the same document is uploaded again, avoiding redundant document processing and embedding generation.

Local Docker deployments use persistent volumes to retain document indexes and downloaded models across container restarts.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| User Interface | Streamlit |
| PDF Processing | PyMuPDF |
| DOCX Processing | python-docx |
| Text Embeddings | BAAI/bge-small-en-v1.5 |
| Vector Search | FAISS |
| Sparse Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Deep Learning Framework | PyTorch |
| Model Integration | Transformers, Sentence Transformers |
| LLM Inference | Groq API |
| Generation Model | openai/gpt-oss-120b |
| Document Caching | SHA-256 |
| Containerization | Docker |
| Cloud Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## Performance Evaluation

### Retrieval Benchmark

An earlier retrieval-stage experiment evaluated the impact of cross-encoder reranking on 23 answerable queries.

| Metric | Hybrid Retrieval | With Reranking |
|---|---:|---:|
| Hit Rate@5 | 82.61% | 91.30% |
| Annotated-Page Recall@5 | 78.26% | 84.78% |
| MRR@5 | 0.6123 | 0.7391 |
| Gold Document Coverage | 80.43% | 86.96% |
| Mean Retrieval Latency | 0.106 s | 2.433 s |

Key observations:

- Hit Rate@5 improved by 8.70 percentage points.
- MRR@5 improved by 20.71% relative to the baseline.
- Annotated-Page Recall@5 improved by 6.52 percentage points.
- Reranking improved evidence retrieval at the cost of additional latency.

These results represent an earlier retrieval configuration, not a complete benchmark of the final query-planning and weighted-fusion pipeline.

Retrieval metrics measure evidence retrieval effectiveness rather than end-to-end factual answer accuracy.

### Functional Validation

The extended pipeline was tested locally across scenarios involving:

- PDF and DOCX document processing.
- Document-specific question answering.
- Multi-document information retrieval.
- Cross-document comparisons.
- Conversational follow-up questions.
- Compound questions.
- Partial-evidence responses.
- Out-of-scope question abstention.
- Cached document reuse.

Additional deployment checks included:

- Docker image build and container startup.
- Non-root container execution.
- Container health checks.
- Public cloud application accessibility.
- Cloud-based PDF processing and question answering.
- Cloud-based conversational follow-ups and insufficient-evidence abstention.

These are development-stage functional checks rather than an independent answer-accuracy benchmark.

## Project Structure

```text
DocFlix-AI/
│
├── app_v2.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── README.md
├── .env.example
├── .gitignore
│
└── src/
    ├── __init__.py
    ├── config.py
    ├── pdf_parser.py
    ├── docx_extractor.py
    ├── text_chunker.py
    ├── schema.py
    ├── text_embeddings.py
    ├── image_embeddings.py
    ├── image_extractor.py
    ├── index_builder.py
    ├── vector_store.py
    ├── bm25_retriever.py
    ├── hybrid_retriever.py
    ├── reranker.py
    ├── query_retriever.py
    └── llm_pipeline.py
```

Runtime-generated uploads, document indexes, model caches, and environment secrets are excluded from version control.

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Groq API key
- Docker, if using the containerized setup

### 1. Clone the Repository

```bash
git clone https://github.com/RanjInFlux/DocFlix-AI.git
cd DocFlix-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

A Groq API key can be obtained from:

https://console.groq.com/keys

Do not commit the `.env` file or expose API credentials publicly.

### 5. Run the Application

```bash
python -m streamlit run app_v2.py
```

Open the application at:

http://localhost:8501

Embedding and reranking models may be downloaded during the initial execution.

## Docker Setup

DocFlix AI can also be executed in a containerized environment without installing Python dependencies directly on the host machine.

### 1. Configure the API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 2. Build the Docker Image

```bash
docker build -t docflix-ai:1.1 .
```

### 3. Run the Container

```bash
docker run -d --name docflix-ai -p 127.0.0.1:8501:8501 --env-file .env -v docflix-data:/app/data -v docflix-models:/app/.cache/huggingface docflix-ai:1.1
```

Access the application at:

http://localhost:8501

### 4. Manage the Container

Check container status:

```bash
docker ps
```

View application logs:

```bash
docker logs -f docflix-ai
```

Stop the container:

```bash
docker stop docflix-ai
```

Restart the stopped container:

```bash
docker start docflix-ai
```

### Docker Configuration Highlights

- Python 3.12 slim base image.
- CPU-only PyTorch installation.
- Non-root application execution.
- Dependency consistency verification.
- Application health checks.
- Environment-based secret configuration.
- Persistent document and model cache volumes.
- Disabled development file watching and usage telemetry.

### Persistent Volumes

| Volume | Purpose |
|---|---|
| docflix-data | Uploaded documents and generated indexes |
| docflix-models | Downloaded embedding and reranking models |

Persistent volumes allow cached documents and models to be reused across container restarts and replacements.

If migrating volumes created by an earlier root-based container, update their ownership before starting the non-root container:

```bash
docker run --rm --user root --entrypoint chown -v docflix-data:/app/data -v docflix-models:/app/.cache/huggingface docflix-ai:1.1 -R 1000:1000 /app/data /app/.cache/huggingface
```

## Usage

1. Open the hosted application or start the application locally.
2. Upload one or more PDF or DOCX documents.
3. Click the document processing button.
4. Wait for document extraction and index generation.
5. Enter a question in the chat interface.
6. Review the generated answer and its source citations.
7. Ask follow-up questions or compare information across documents.
8. Enable retrieval diagnostics to inspect query planning, retrieved evidence, and response latency.

Previously processed documents can reuse cached indexes when available.

## Example Queries

### Document Understanding

- Summarize the main objective of this document.
- What methodology was used in the research paper?
- Explain the key findings and limitations.

### Information Extraction

- What optimizer was used in the neural network study?
- What experimental parameters were used?
- What conclusions were reported by the authors?

### Cross-Document Analysis

- Compare the approaches used in the uploaded documents.
- How does the second document differ from the first?
- Identify the common findings across the uploaded documents.

### Conversational Follow-ups

- Can you explain that in simpler terms?
- What are the limitations of that approach?
- Give me a shorter version of the previous answer.

## Cloud Deployment

The public application is deployed on Streamlit Community Cloud directly from the GitHub repository.

| Configuration | Details |
|---|---|
| Hosting Platform | Streamlit Community Cloud |
| Source Repository | RanjInFlux/DocFlix-AI |
| Branch | main |
| Application Entry Point | app_v2.py |
| Python Version | 3.12 |
| LLM Provider | Groq |
| Secret Management | Streamlit Secrets |
| Application URL | https://docflix-ai.streamlit.app/ |

The cloud deployment uses the Python application and its dependency configuration directly.

Docker is provided as a separate deployment option for local and container-based environments.

## Privacy and Data Handling

- Uploaded documents and generated indexes are stored on the application filesystem.
- Content-addressed document caching enables index reuse.
- Retrieved document passages and relevant conversation context may be transmitted to the Groq API for inference.
- API credentials are managed through environment variables or Streamlit Secrets.
- The public demo does not implement application-level authentication or private per-user document storage.
- Users should avoid uploading confidential, personal, or proprietary documents to the public demo.

For greater control over document storage, use the local or Docker-based deployment. LLM inference still requires the external Groq API.

## Limitations

- Scanned and image-only PDFs require OCR, which is not currently supported.
- Complex mathematical equations and native Word equations may not be extracted accurately.
- Response quality depends on the extracted text and retrieved evidence.
- Citation validation verifies source references, not complete factual correctness.
- Initial document indexing can be computationally expensive on CPU-only systems.
- LLM inference is subject to external API availability and rate limits.
- The current question-answering pipeline is text-based. Legacy image extraction and embedding modules are retained, but image retrieval is not used for answer generation.
- The retrieval benchmark uses a limited development-stage evaluation dataset.
- Free-tier cloud hosting may introduce cold-start delays and resource constraints.
- Public demo users share the configured API quota.
- Cloud document caches may be lost during application restarts or redeployments.

## Engineering Highlights

- Custom RAG architecture without reliance on orchestration frameworks.
- Modular document processing and retrieval components.
- Multi-stage relevance ranking.
- Document-aware query decomposition.
- Adaptive evidence selection.
- Source-grounded response generation.
- Content-addressed document caching.
- Reproducible containerized execution environment.
- Persistent Docker storage for document indexes and models.
- Environment-based API credential management.
- Public cloud deployment with browser-based accessibility.

---

Built as an end-to-end applied AI project exploring information retrieval, natural language processing, large language models, and document intelligence.