import os
import json
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
from langsmith import traceable
from langsmith.wrappers import wrap_openai

load_dotenv()

# ── Token Pricing (as of 2025) ─────────────────────────────────
PRICING = {
    "gpt-4o-mini": {
        "input": 0.00015 / 1000,   # per token
        "output": 0.00060 / 1000   # per token
    },
    "text-embedding-3-small": {
        "input": 0.00002 / 1000,
        "output": 0
    }
}


# ── Cost Tracker ───────────────────────────────────────────────
class CostTracker:
    """
    Tracks token usage and cost across all queries in a session.
    In production this would write to a database per user/session.
    """

    def __init__(self):
        self.session_start = datetime.now()
        self.queries = []
        self.total_tokens = 0
        self.total_cost = 0.0

    def log_query(self,
                  question: str,
                  input_tokens: int,
                  output_tokens: int,
                  model: str,
                  latency_ms: float):

        input_cost = input_tokens * PRICING[model]["input"]
        output_cost = output_tokens * PRICING[model]["output"]
        total_cost = input_cost + output_cost
        total_tokens = input_tokens + output_tokens

        self.total_tokens += total_tokens
        self.total_cost += total_cost

        entry = {
            "timestamp": datetime.now().isoformat(),
            "question": question[:100],
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(total_cost, 6),
            "latency_ms": round(latency_ms, 2)
        }

        self.queries.append(entry)
        return entry

    def get_summary(self) -> dict:
        if not self.queries:
            return {}

        avg_tokens = self.total_tokens / len(self.queries)
        avg_cost = self.total_cost / len(self.queries)
        avg_latency = sum(q["latency_ms"] for q in self.queries) / len(self.queries)

        # Project to daily/monthly costs
        queries_per_day = 1000  # assumption
        daily_cost = avg_cost * queries_per_day
        monthly_cost = daily_cost * 30

        return {
            "session_duration": str(datetime.now() - self.session_start),
            "total_queries": len(self.queries),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost, 6),
            "avg_tokens_per_query": round(avg_tokens, 1),
            "avg_cost_per_query_usd": round(avg_cost, 6),
            "avg_latency_ms": round(avg_latency, 1),
            "projected_daily_cost_1k_queries": round(daily_cost, 2),
            "projected_monthly_cost_1k_queries": round(monthly_cost, 2)
        }

    def save_report(self, filepath: str = "cost_report.json"):
        report = {
            "summary": self.get_summary(),
            "queries": self.queries
        }
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2)
        print(f"✅ Cost report saved to {filepath}")

    def print_summary(self):
        summary = self.get_summary()
        if not summary:
            print("No queries tracked yet")
            return

        print("\n" + "=" * 50)
        print("COST TRACKING SUMMARY")
        print("=" * 50)
        print(f"Total queries:        {summary['total_queries']}")
        print(f"Total tokens:         {summary['total_tokens']}")
        print(f"Total cost:           ${summary['total_cost_usd']}")
        print(f"Avg tokens/query:     {summary['avg_tokens_per_query']}")
        print(f"Avg cost/query:       ${summary['avg_cost_per_query_usd']}")
        print(f"Avg latency:          {summary['avg_latency_ms']}ms")
        print(f"\nProjections (1k queries/day):")
        print(f"  Daily cost:         ${summary['projected_daily_cost_1k_queries']}")
        print(f"  Monthly cost:       ${summary['projected_monthly_cost_1k_queries']}")
        print("=" * 50)


# ── Tracked RAG Call ───────────────────────────────────────────
def tracked_rag_query(question: str,
                      tracker: CostTracker,
                      collection,
                      all_chunks: list) -> dict:
    import time
    from rag_traced import rag_pipeline

    start = time.time()
    result = rag_pipeline(question, collection, all_chunks)
    latency_ms = (time.time() - start) * 1000

    # Use REAL token counts from API response
    entry = tracker.log_query(
        question=question,
        input_tokens=result.get("input_tokens", 0),
        output_tokens=result.get("output_tokens", 0),
        model="gpt-4o-mini",
        latency_ms=latency_ms
    )

    print(f"  Cost: ${entry['cost_usd']} | "
          f"Tokens: {entry['total_tokens']} | "
          f"Latency: {entry['latency_ms']}ms")

    return result


# ── Main ───────────────────────────────────────────────────────
if __name__ == "__main__":
    from pypdf import PdfReader
    import chromadb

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

    tracker = CostTracker()

    questions = [
        "What is the attention mechanism?",
        "How does multi-head attention work?",
        # "What results did the transformer achieve?",
        # "Why did the authors move away from recurrent networks?",
        # "What is positional encoding?"
    ]

    print("\nRunning tracked queries...")
    print("-" * 50)

    for q in questions:
        print(f"\nQ: {q}")
        result = tracked_rag_query(q, tracker, collection, all_chunks)
        print(f"A: {result['answer'][:150]}...")

    tracker.print_summary()
    tracker.save_report()