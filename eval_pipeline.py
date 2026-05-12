import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from langsmith.wrappers import wrap_openai
import chromadb
from pypdf import PdfReader

load_dotenv()

raw_client = OpenAI()
client = wrap_openai(raw_client)


def run_eval_pipeline(prompt_versions: list[str],
                      test_questions: list[dict],
                      collection,
                      all_chunks: list) -> dict:
    """
    Full evaluation pipeline:
    1. Run each prompt version on all test questions
    2. Calculate RAGAS scores for each version
    3. Compare and recommend best version
    """
    from prompt_versions import get_prompt
    from rag_traced import (
        transform_query,
        hybrid_search,
        rerank_chunks
    )

    all_results = {}

    for version in prompt_versions:
        print(f"\n{'='*50}")
        print(f"Evaluating: {version}")
        print(f"{'='*50}")

        prompt_config = get_prompt(version)
        version_results = []

        for item in test_questions:
            question = item["question"]

            # Retrieve
            queries = transform_query(question)
            candidates = hybrid_search(queries, collection, all_chunks)
            reranked = rerank_chunks(question, candidates)

            # Build context
            context = ""
            for chunk in reranked:
                context += (f"[Page {chunk['page_number']}]\n"
                           f"{chunk['text']}\n\n")

            # Generate with this version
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

            version_results.append({
                "question": question,
                "answer": response.choices[0].message.content,
                "contexts": [c["text"] for c in reranked],
                "ground_truth": item["ground_truth"],
                "tokens": response.usage.total_tokens
            })

            print(f"  ✓ {question[:60]}...")

        all_results[version] = version_results

    return all_results

def calculate_ragas_for_versions(all_results: dict) -> dict:
    """Calculate RAGAS scores for each prompt version."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    )
    from datasets import Dataset

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small")
    )

    version_scores = {}

    for version, results in all_results.items():
        print(f"\nCalculating RAGAS for {version}...")

        dataset = Dataset.from_list(results)

        scores = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall
            ],
            llm=llm,
            embeddings=embeddings
        )

        df = scores.to_pandas()
        version_scores[version] = {
            "faithfulness": round(float(df["faithfulness"].mean()), 4),
            "answer_relevancy": round(float(df["answer_relevancy"].mean()), 4),
            "context_precision": round(float(df["context_precision"].mean()), 4),
            "context_recall": round(float(df["context_recall"].mean()), 4),
            "avg_tokens": round(
                sum(r["tokens"] for r in results) / len(results), 1
            )
        }

    return version_scores


def recommend_version(version_scores: dict) -> str:
    """
    Recommend best prompt version based on weighted scoring.
    Weights reflect what matters most in production.
    """
    weights = {
        "faithfulness": 0.35,       # hallucination is critical
        "answer_relevancy": 0.30,   # answers must be on topic
        "context_precision": 0.20,  # retrieval quality
        "context_recall": 0.15      # completeness
    }

    weighted_scores = {}
    for version, scores in version_scores.items():
        weighted = sum(
            scores[metric] * weight
            for metric, weight in weights.items()
        )
        weighted_scores[version] = round(weighted, 4)

    return max(weighted_scores, key=weighted_scores.get), weighted_scores


def display_eval_results(version_scores: dict,
                         recommendation: str,
                         weighted_scores: dict):
    print("\n" + "=" * 75)
    print("PROMPT VERSION EVALUATION RESULTS")
    print("=" * 75)
    print(f"{'Version':<18} {'Faith':<8} {'Relev':<8} "
          f"{'Prec':<8} {'Recall':<8} {'Tokens':<10} {'Weighted'}")
    print("-" * 75)

    for version, scores in version_scores.items():
        marker = " ← RECOMMENDED" if version == recommendation else ""
        print(f"{version:<18} "
              f"{scores['faithfulness']:<8} "
              f"{scores['answer_relevancy']:<8} "
              f"{scores['context_precision']:<8} "
              f"{scores['context_recall']:<8} "
              f"{scores['avg_tokens']:<10} "
              f"{weighted_scores[version]}{marker}")

    print("=" * 75)


if __name__ == "__main__":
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

    # Load test questions from Project 10
    with open("../10-Advaned-RAG/test_dataset.json", "r") as f:
        test_questions = json.load(f)

    test_questions = test_questions[:5]
    print(f"Loaded {len(test_questions)} test questions")

    # Run evaluation
    all_results = run_eval_pipeline(
        prompt_versions=["v1_basic", "v2_strict", "v3_concise"],
        test_questions=test_questions,
        collection=collection,
        all_chunks=all_chunks
    )

    # Calculate RAGAS scores
    version_scores = calculate_ragas_for_versions(all_results)

    # Get recommendation
    recommendation, weighted_scores = recommend_version(version_scores)

    # Display results
    display_eval_results(version_scores, recommendation, weighted_scores)

    # Save full report
    report = {
        "version_scores": version_scores,
        "weighted_scores": weighted_scores,
        "recommendation": recommendation,
        "weights_used": {
            "faithfulness": 0.35,
            "answer_relevancy": 0.30,
            "context_precision": 0.20,
            "context_recall": 0.15
        }
    }

    with open("eval_pipeline_results.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Recommended version: {recommendation}")
    print(f"✅ Full report saved to eval_pipeline_results.json")