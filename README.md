
# DocFlix AI

An intelligent multi-document Retrieval-Augmented Generation (RAG) system that enables conversational question answering over PDF and DOCX documents using hybrid retrieval, cross-encoder reranking, intelligent query planning, and source-grounded response generation.

## Overview

DocFlix AI addresses the challenge of extracting relevant information from large, unstructured documents. Unlike conventional document chatbots that rely solely on semantic similarity, DocFlix AI combines dense and sparse retrieval with reranking and adaptive context selection to improve evidence retrieval.

The system supports document-specific questions, cross-document comparisons, conversational follow-ups, and evidence-based responses with source citations.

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

Generated indexes and metadata are stored locally and reused when the same document is uploaded again, avoiding redundant document processing and embedding generation.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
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
- Reranking improved evidence retrieval at the cost of additional latency.

These results represent an earlier retrieval configuration, not a complete benchmark of the final query-planning and weighted-fusion pipeline.

### Functional Validation

The extended pipeline was tested across scenarios involving:

- PDF and DOCX document processing.
- Document-specific question answering.
- Multi-document information retrieval.
- Cross-document comparisons.
- Conversational follow-up questions.
- Compound questions.
- Partial-evidence responses.
- Out-of-scope question abstention.
- Cached document reuse.

These are development-stage functional checks rather than an independent answer-accuracy benchmark.

## Project Structure

```text
DocFlix-AI/
│
├── app_v2.py
├── requirements.txt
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

## Installation and Setup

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

### 5. Run the Application

```bash
python -m streamlit run app_v2.py
```

Open the local Streamlit URL displayed in the terminal.

Embedding and reranking models may be downloaded during the initial execution.

## Example Queries

- Summarize the main objective of this document.
- What methodology was used in the research paper?
- Explain the key findings and limitations.
- Compare the approaches used in the uploaded documents.
- What optimizer was used in the neural network study?
- How does the second document differ from the first?

## Limitations

- Scanned and image-only PDFs require OCR, which is not currently supported.
- Complex mathematical equations and native Word equations may not be extracted accurately.
- Response quality depends on the extracted text and retrieved evidence.
- Citation validation verifies source references, not complete factual correctness.
- Initial document indexing can be computationally expensive on CPU-only systems.
- LLM inference is subject to external API availability and rate limits.
- The current question-answering pipeline is text-based. Legacy image extraction and embedding modules are retained, but image retrieval is not used for answer generation.
- The retrieval benchmark uses a limited development-stage evaluation dataset.

## Engineering Highlights

- Custom RAG architecture without reliance on orchestration frameworks.
- Modular document processing and retrieval components.
- Multi-stage relevance ranking.
- Document-aware query decomposition.
- Adaptive evidence selection.
- Source-grounded response generation.
- Content-addressed document caching.

---

Built as an end-to-end applied AI project exploring information retrieval, natural language processing, large language models, and document intelligence.
