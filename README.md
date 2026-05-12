# RAG Observability Stack

Production-grade observability for RAG systems — LangSmith tracing, 
cost tracking, prompt versioning and automated evaluation pipeline.

## Why observability matters

Most RAG tutorials show how to build. None show how to monitor, debug 
and improve in production. This project covers the full observability 
stack that separates hobby projects from production systems.

```
Without observability:        With observability:
"Something is wrong"    →     "Query X failed at reranking step,
                               retrieved wrong chunks from page 3,
                               cost $0.0003, took 4.2s"
```

## What's included

| File | Purpose |
|------|---------|
| `rag_traced.py` | Full RAG pipeline with LangSmith tracing |
| `cost_tracker.py` | Real token/cost tracking per query |
| `prompt_versions.py` | A/B testing across prompt versions |
| `eval_pipeline.py` | Automated RAGAS evaluation pipeline |

## Key results

Prompt version evaluation on 5 questions:

| Version | Faithfulness | Relevancy | Precision | Recall | Weighted |
|---------|-------------|-----------|-----------|--------|----------|
| v1_basic | 0.9667 | 0.8837 | 0.9775 | 1.0 | 0.9490 |
| v2_strict | 0.9333 | 0.8853 | 0.9775 | 1.0 | 0.9377 |
| v3_concise | **1.0000** | 0.8706 | 0.9775 | 1.0 | **0.9567** ✅ |

**Key finding:** v3_concise achieved perfect faithfulness (1.0) — 
tight constraints eliminate hallucination more effectively than 
verbose grounding rules.

## Architecture

```
Query
  ↓
@traceable — Query Transformation
  ↓
@traceable — Hybrid Search (Vector + BM25)
  ↓
@traceable — Reranking (Cohere)
  ↓
@traceable — Answer Generation
  ↓
LangSmith Dashboard ← full trace with latency, tokens, cost
```

## Tech Stack

- Python 3.12
- LangSmith (tracing and observability)
- OpenAI API (gpt-4o-mini)
- Cohere Rerank API
- RAGAS 0.1.21 (evaluation)
- ChromaDB (vector store)

## Setup

```bash
git clone https://github.com/ShashankChauhan01/rag-observability.git
cd rag-observability
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
```

## API Keys Required

- OpenAI → platform.openai.com
- Cohere → dashboard.cohere.com (free tier)
- LangSmith → smith.langchain.com (free tier)

## How to run

```bash
# Run traced RAG pipeline
python rag_traced.py

# Run cost tracking
python cost_tracker.py

# Run A/B prompt test
python prompt_versions.py

# Run full evaluation pipeline
python eval_pipeline.py
```

## The diagnostic framework

When an answer is wrong:

```
Check reranked chunks in LangSmith trace
        ↓
Chunks contain the answer?
    YES → Generation problem → fix system prompt
    NO  → Retrieval problem  → fix chunking/search
```

## Cost tracking

Real token counts from API response — never estimate:

```python
input_tokens  = response.usage.prompt_tokens
output_tokens = response.usage.completion_tokens
```

GPT-4o-mini at 1,000 queries/day ≈ $0.09/day ≈ $2.70/month

## Key learnings

1. `wrap_openai()` gives real token counts — estimation is unreliable
2. Tighter prompt constraints reduce hallucination more than verbose rules
3. Cache LLM results before evaluation — errors after generation waste money
4. Weighted RAGAS scoring reflects business priorities, not just averages
5. Separate LangSmith projects per product for cost attribution