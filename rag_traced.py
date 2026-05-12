import os
import json
import time
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
import cohere
from langsmith import traceable
from langsmith.wrappers import wrap_openai

load_dotenv()

# Wrap OpenAI client — this automatically traces all OpenAI calls
raw_client = OpenAI()
client = wrap_openai(raw_client)

cohere_client = cohere.Client(os.getenv("COHERE_API_KEY"))


# Global token accumulator for current request
_current_request_tokens = {"input": 0, "output": 0}

def reset_token_counter():
    _current_request_tokens["input"] = 0
    _current_request_tokens["output"] = 0

def get_token_usage():
    return dict(_current_request_tokens)

# ── Helpers ────────────────────────────────────────────────────
def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def tokenize(text):
    import re
    return re.findall(r'\w+', text.lower())


# ── Step 1: Query Transformation ───────────────────────────────
@traceable(name="Query Transformation")
def transform_query(question: str) -> list[str]:
    """
    Generate multiple query variants.
    @traceable sends inputs/outputs/timing to LangSmith automatically.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": """Generate 3 different search queries to find
information answering the given question.
Return as JSON: {"queries": ["query1", "query2", "query3"]}"""
            },
            {
                "role": "user",
                "content": f"Original question: {question}"
            }
        ],
        response_format={"type": "json_object"}
    )
    _current_request_tokens["input"] += response.usage.prompt_tokens
    _current_request_tokens["output"] += response.usage.completion_tokens
    data = json.loads(response.choices[0].message.content)
    queries = [question] + data.get("queries", [])
    return queries


# ── Step 2: Hybrid Search ──────────────────────────────────────
@traceable(name="Hybrid Search")
def hybrid_search(queries: list[str],
                  collection: chromadb.Collection,
                  all_chunks: list[dict],
                  n_results: int = 10) -> list[dict]:
    """
    Search with all query variants and combine via RRF.
    """
    from rank_bm25 import BM25Okapi

    all_candidates = {}

    for query in queries:
        # Vector search
        response = raw_client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        )
        query_vector = response.data[0].embedding

        vector_results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(n_results, collection.count())
        )

        vector_ranks = {}
        for rank, doc in enumerate(vector_results["documents"][0]):
            vector_ranks[doc] = rank + 1

        # BM25 search
        corpus = [tokenize(c["text"]) for c in all_chunks]
        bm25 = BM25Okapi(corpus)
        bm25_scores = bm25.get_scores(tokenize(query))
        top_bm25 = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:n_results]

        bm25_ranks = {all_chunks[idx]["text"]: rank + 1
                      for rank, idx in enumerate(top_bm25)}

        # RRF fusion
        k = 60
        all_texts = set(list(vector_ranks.keys()) +
                        list(bm25_ranks.keys()))

        for text in all_texts:
            if text not in all_candidates:
                # Find metadata
                for i, doc in enumerate(vector_results["documents"][0]):
                    if doc == text:
                        all_candidates[text] = {
                            "text": text,
                            "page_number": vector_results["metadatas"][0][i]["page_number"],
                            "rrf_score": 0
                        }
                        break
                if text not in all_candidates:
                    for chunk in all_chunks:
                        if chunk["text"] == text:
                            all_candidates[text] = {
                                "text": text,
                                "page_number": chunk["page_number"],
                                "rrf_score": 0
                            }
                            break

            if text in all_candidates:
                v_score = 1 / (k + vector_ranks.get(text, 1000))
                b_score = 1 / (k + bm25_ranks.get(text, 1000))
                all_candidates[text]["rrf_score"] += (
                    0.7 * v_score + 0.3 * b_score
                )

    # Sort by RRF score
    sorted_candidates = sorted(
        all_candidates.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )[:20]

    return sorted_candidates


# ── Step 3: Reranking ──────────────────────────────────────────
@traceable(name="Reranking")
def rerank_chunks(question: str,
                  candidates: list[dict],
                  top_n: int = 5) -> list[dict]:
    import time
    
    if not candidates:
        return []

    documents = [c["text"] for c in candidates]

    # Rate limit buffer for Cohere free tier
    time.sleep(7)

    response = cohere_client.rerank(
        model="rerank-english-v3.0",
        query=question,
        documents=documents,
        top_n=min(top_n, len(documents))
    )

    reranked = []
    for result in response.results:
        chunk = candidates[result.index]
        reranked.append({
            "text": chunk["text"],
            "page_number": chunk["page_number"],
            "relevance_score": result.relevance_score
        })

    return reranked


# ── Step 4: Answer Generation ──────────────────────────────────
@traceable(name="Answer Generation")
def generate_answer(question: str,
                    chunks: list[dict]) -> dict:
    """
    Generate answer from reranked chunks.
    """
    context = ""
    for chunk in chunks:
        context += f"[Page {chunk['page_number']}]\n{chunk['text']}\n\n"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """You are an expert research assistant.
Answer questions based ONLY on the provided context.
Always cite page numbers. Be precise and technical."""
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    )
    _current_request_tokens["input"] += response.usage.prompt_tokens
    _current_request_tokens["output"] += response.usage.completion_tokens
    return {
        "answer": response.choices[0].message.content,
        "contexts": [c["text"] for c in chunks],
        "pages": [c["page_number"] for c in chunks]
    }


@traceable(name="RAG Pipeline")
def rag_pipeline(question: str,
                 collection: chromadb.Collection,
                 all_chunks: list[dict]) -> dict:
    reset_token_counter()

    queries = transform_query(question)
    candidates = hybrid_search(queries, collection, all_chunks)
    reranked = rerank_chunks(question, candidates)
    result = generate_answer(question, reranked)

    token_usage = get_token_usage()

    return {
        "question": question,
        "answer": result["answer"],
        "contexts": result["contexts"],
        "sources": result["pages"],
        "chunks_retrieved": len(candidates),
        "chunks_after_reranking": len(reranked),
        "input_tokens": token_usage["input"],
        "output_tokens": token_usage["output"]
    }


# ── Main ───────────────────────────────────────────────────────
if __name__ == "__main__":
    from pypdf import PdfReader

    PDF_PATH = "../10-Advaned-RAG/attention_paper.pdf"

    # Load existing ChromaDB collection from project 10
    print("Loading ChromaDB collection...")
    chroma_client = chromadb.PersistentClient(
        path="../10-Advaned-RAG/chroma_db"
    )
    collection = chroma_client.get_collection("semantic")

    # Load chunks for BM25
    print("Extracting text for BM25...")
    reader = PdfReader(PDF_PATH)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({
                "text": text.strip(),
                "page_number": i + 1
            })

    # Simple chunking for BM25 corpus
    all_chunks = []
    chunk_id = 0
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + 500
            chunk_text = text[start:end]
            if chunk_text.strip():
                all_chunks.append({
                    "id": str(chunk_id),
                    "text": chunk_text,
                    "page_number": page["page_number"]
                })
                chunk_id += 1
            start = end - 50

    print(f"Loaded {len(all_chunks)} chunks for BM25")
    print("\nRAG Pipeline with LangSmith Tracing")
    print("=" * 50)

    test_questions = [
        "What is the attention mechanism?",
        "How does multi-head attention work?",
        "What results did the transformer achieve?"
    ]

    for question in test_questions:
        print(f"\nQ: {question}")
        result = rag_pipeline(question, collection, all_chunks)
        print(f"A: {result['answer'][:200]}...")
        print(f"Sources: Pages {result['sources']}")
        print(f"Retrieved: {result['chunks_retrieved']} → "
              f"Reranked: {result['chunks_after_reranking']}")

    print("\n✅ Check LangSmith dashboard for traces:")
    print("   https://smith.langchain.com")