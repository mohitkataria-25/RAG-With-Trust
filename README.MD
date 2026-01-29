# RAG with Trust Evaluation (v1)

A modular **Retrieval-Augmented Generation (RAG)** system with built-in **trust and quality evaluation** using a secondary *judge LLM*.

This project emphasizes **correct system design, transparency, and evaluability**, rather than UI frameworks or demo-only notebooks.

---

## Overview

This repository implements an end-to-end RAG pipeline that:

1. Ingests and chunks documents  
2. Embeds and indexes them in a vector store  
3. Retrieves relevant context for a user query  
4. Generates an answer using an LLM  
5. Evaluates the answer for **groundedness** and **relevance**

The system is designed to be:
- modular
- configuration-driven
- easy to reason about
- extensible toward production use

---

## Architecture

```
config.py        → Centralized, namespaced configuration
ingest.py        → Document loading, chunking, embeddings
retrieve.py      → Vector store and retriever creation
models.py        → LLM factory functions
generate.py      → Answer generation logic
evaluate.py      → Trust and quality evaluation
pipeline.py      → Orchestration (initialize + run)
```

---

## How Evaluation Works

This system includes a **trust-aware evaluation layer** that scores each generated answer using a **judge LLM**.

### Metrics Evaluated

1. **Groundedness**  
   Measures whether the answer is derived *only* from the retrieved context.

2. **Relevance**  
   Measures how well the answer addresses the user’s question.

---

### Output Format

```python
{
  "score": 4,
  "raw_text": "Step-by-step reasoning from the judge LLM..."
}
```

---

## Configuration

All behavior is controlled via `config.py`, using namespaced configuration classes per concern.

---

## Status

- ✅ End-to-end RAG pipeline  
- ✅ Trust evaluation (groundedness + relevance)  
- 🏷️ Tagged as **RAG v1**

---
## Data Handling
Sample documents are intentionally excluded from version control.
Documents are expected to be loaded at runtime.

---
