import os
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ── Prompt Registry ────────────────────────────────────────────
PROMPT_VERSIONS = {
    "v1_basic": {
        "version": "v1_basic",
        "created": "2026-05-12",
        "description": "Basic prompt — minimal instructions",
        "system_prompt": """You are a research assistant.
Answer questions based on the provided context.
Cite page numbers.""",
        "max_tokens": 500,
        "temperature": 0
    },

    "v2_strict": {
        "version": "v2_strict",
        "created": "2026-05-12",
        "description": "Strict grounding — reduce hallucination",
        "system_prompt": """You are an expert research assistant.
Answer questions based ONLY on the provided context.

Rules:
- Use ONLY information from the context
- Always cite page numbers like [Page X]
- If context lacks the answer say: 
  'The provided context does not contain this information'
- Never add information from outside the context
- Be precise and technical""",
        "max_tokens": 500,
        "temperature": 0
    },

    "v3_concise": {
        "version": "v3_concise",
        "created": "2026-05-12",
        "description": "Concise answers — reduce latency",
        "system_prompt": """You are an expert research assistant.
Answer questions based ONLY on the provided context.

Rules:
- Maximum 3 sentences per answer
- Always cite page numbers like [Page X]
- If context lacks the answer say: 'Not found in context'
- Be direct and technical
- No preamble or filler phrases""",
        "max_tokens": 150,
        "temperature": 0
    }
}

# Active version — change this to switch versions
ACTIVE_VERSION = "v2_strict"


def get_active_prompt() -> dict:
    return PROMPT_VERSIONS[ACTIVE_VERSION]


def get_prompt(version: str) -> dict:
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown version: {version}. "
                         f"Available: {list(PROMPT_VERSIONS.keys())}")
    return PROMPT_VERSIONS[version]


# ── A/B Testing ────────────────────────────────────────────────
def ab_test_prompts(questions: list[str],
                    versions: list[str],
                    collection,
                    all_chunks: list) -> dict:
    """
    Test multiple prompt versions on the same questions.
    Compare scores to find the best version.
    """
    from openai import OpenAI
    from langsmith.wrappers import wrap_openai
    from langsmith import traceable

    raw_client = OpenAI()
    client = wrap_openai(raw_client)

    results = {}

    for version in versions:
        prompt_config = get_prompt(version)
        print(f"\nTesting {version}: {prompt_config['description']}")
        version_results = []

        for question in questions:
            # Import retrieval from rag_traced
            from rag_traced import (
                transform_query,
                hybrid_search,
                rerank_chunks
            )

            # Get chunks
            queries = transform_query(question)
            candidates = hybrid_search(
                queries, collection, all_chunks
            )
            reranked = rerank_chunks(question, candidates)

            # Build context
            context = ""
            for chunk in reranked:
                context += (f"[Page {chunk['page_number']}]\n"
                            f"{chunk['text']}\n\n")

            # Generate with this prompt version
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=prompt_config["temperature"],
                max_tokens=prompt_config["max_tokens"],
                messages=[
                    {
                        "role": "system",
                        "content": prompt_config["system_prompt"]
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\n"
                                   f"Question: {question}"
                    }
                ]
            )

            answer = response.choices[0].message.content
            tokens = response.usage.total_tokens

            version_results.append({
                "question": question,
                "answer": answer,
                "tokens": tokens,
                "answer_length": len(answer.split())
            })

            print(f"  Q: {question[:50]}...")
            print(f"  A: {answer[:100]}...")
            print(f"  Tokens: {tokens} | "
                  f"Words: {len(answer.split())}")

        results[version] = {
            "config": prompt_config,
            "results": version_results,
            "avg_tokens": sum(r["tokens"]
                              for r in version_results) / len(version_results),
            "avg_answer_length": sum(r["answer_length"]
                                     for r in version_results) / len(version_results)
        }

    return results


def compare_versions(ab_results: dict):
    """Display comparison table of prompt versions."""
    print("\n" + "=" * 70)
    print("PROMPT VERSION COMPARISON")
    print("=" * 70)
    print(f"{'Version':<15} {'Description':<35} {'Avg Tokens':<12} {'Avg Words'}")
    print("-" * 70)

    for version, data in ab_results.items():
        print(f"{version:<15} "
              f"{data['config']['description']:<35} "
              f"{data['avg_tokens']:<12.1f} "
              f"{data['avg_answer_length']:.1f}")

    print("=" * 70)
    print("\nTo run RAGAS on each version, use eval_pipeline.py")


def save_ab_results(results: dict,
                    filepath: str = "ab_test_results.json"):
    # Convert to serializable format
    serializable = {}
    for version, data in results.items():
        serializable[version] = {
            "config": data["config"],
            "avg_tokens": data["avg_tokens"],
            "avg_answer_length": data["avg_answer_length"],
            "results": data["results"]
        }

    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n✅ A/B test results saved to {filepath}")


# ── Main ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import chromadb
    from pypdf import PdfReader

    PDF_PATH = "../10-Advaned-RAG/attention_paper.pdf"

    print("Loading resources...")
    chroma_client = chromadb.PersistentClient(
        path="../10-Advaned-RAG/chroma_db"
    )
    collection = chroma_client.get_collection("semantic")

    reader = PdfReader(PDF_PATH)
    all_chunks = []
    chunk_id = 0
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            start = 0
            while start < len(text):
                end = start + 500
                chunk_text = text[start:end].strip()
                if chunk_text:
                    all_chunks.append({
                        "id": str(chunk_id),
                        "text": chunk_text,
                        "page_number": i + 1
                    })
                    chunk_id += 1
                start = end - 50

    test_questions = [
        "What is the attention mechanism?",
        "How does multi-head attention work?"
    ]

    print("\nRunning A/B test across 3 prompt versions...")

    ab_results = ab_test_prompts(
        questions=test_questions,
        versions=["v1_basic", "v2_strict", "v3_concise"],
        collection=collection,
        all_chunks=all_chunks
    )

    compare_versions(ab_results)
    save_ab_results(ab_results)