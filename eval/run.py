"""Reproducible local evaluation. Live modes require Ollama and ingested Qdrant."""

import argparse
import contextlib
import io
import json
import time
from functools import partial
from pathlib import Path

from ai_support_assistant.ticket_processor import classify_ticket, extract_order_id

CASES = [
    json.loads(line)
    for line in (Path(__file__).parent / "cases.jsonl").read_text().splitlines()
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["offline", "retrieval", "answers"], default="offline"
    )
    parser.add_argument("--case", help="Run one case ID in answer mode")
    args = parser.parse_args()
    if args.mode == "offline":
        print(
            json.dumps(
                {
                    "cases": len(CASES),
                    "classification_accuracy": sum(
                        classify_ticket(c["question"]) == c["category"] for c in CASES
                    )
                    / len(CASES),
                    "order_id_accuracy": sum(
                        extract_order_id(c["question"]) == c["order_id"] for c in CASES
                    )
                    / len(CASES),
                },
                indent=2,
            )
        )
        return
    if args.mode == "retrieval":
        from ai_support_assistant.vector_database import search_documents

        targets = [c for c in CASES if c["source"]]
        ranks, times = [], []
        for case in targets:
            started = time.perf_counter()
            docs = search_documents(case["question"], top_k=3)
            times.append((time.perf_counter() - started) * 1000)
            ranks.append(
                next(
                    (
                        i + 1
                        for i, d in enumerate(docs)
                        if d["source"] == case["source"]
                    ),
                    None,
                )
            )
        print(
            json.dumps(
                {
                    "cases": len(targets),
                    "hit_rate_at_3": sum(r is not None for r in ranks) / len(ranks),
                    "mrr": sum(1 / r for r in ranks if r) / len(ranks),
                    "mean_retrieval_ms": sum(times) / len(times),
                },
                indent=2,
            )
        )
        return
    from ai_support_assistant.full_context_service import generate_full_context_answer
    from ai_support_assistant.rag_service import generate_rag_answer
    from ai_support_assistant.workflow import process_support_request

    scores = {}
    for case in (c for c in CASES if not args.case or c["id"] == args.case):
        for approach, fn in (
            ("baseline_rag", partial(generate_rag_answer, case["question"])),
            ("workflow", partial(process_support_request, case["question"], "anna")),
            ("full_context", partial(generate_full_context_answer, case["question"])),
        ):
            started = time.perf_counter()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = fn()
                answer = result.get("answer") or result.get("draft_response") or ""
                expected = case["answer_contains"]
                abstained = (
                    any(
                        phrase in answer.lower()
                        for phrase in (
                            "not enough information",
                            "do not have enough information",
                            "cannot verify",
                            "support operator will review",
                        )
                    )
                    or result.get("status") == "escalated"
                )
                score = scores.setdefault(
                    approach,
                    {
                        "keyword_hits": 0,
                        "keyword_cases": 0,
                        "abstention_hits": 0,
                        "abstention_cases": 0,
                        "latency_ms": 0.0,
                        "tokens": 0,
                        "token_cases": 0,
                        "completed": 0,
                    },
                )
                latency_ms = round((time.perf_counter() - started) * 1000, 1)
                tokens = result.get("tokens")
                score["latency_ms"] += latency_ms
                score["completed"] += 1
                if tokens is not None:
                    score["tokens"] += tokens
                    score["token_cases"] += 1
                if expected:
                    score["keyword_cases"] += 1
                    score["keyword_hits"] += expected.lower() in answer.lower()
                if not case["answerable"]:
                    score["abstention_cases"] += 1
                    score["abstention_hits"] += abstained
                print(
                    json.dumps(
                        {
                            "case": case["id"],
                            "approach": approach,
                            "latency_ms": latency_ms,
                            "answer": answer,
                            "sources": [
                                d.get("source") for d in result.get("sources", [])
                            ],
                            "tokens": tokens,
                            "status": result.get("status"),
                        }
                    )
                )
            except Exception as exc:
                print(
                    json.dumps(
                        {
                            "case": case["id"],
                            "approach": approach,
                            "error": type(exc).__name__,
                        }
                    )
                )
    print(
        json.dumps(
            {
                "summary_proxies": {
                    name: {
                        "keyword_accuracy_proxy": values["keyword_hits"]
                        / values["keyword_cases"]
                        if values["keyword_cases"]
                        else None,
                        "abstention_accuracy_proxy": values["abstention_hits"]
                        / values["abstention_cases"]
                        if values["abstention_cases"]
                        else None,
                        "mean_latency_ms": values["latency_ms"] / values["completed"],
                        "mean_tokens_when_available": values["tokens"]
                        / values["token_cases"]
                        if values["token_cases"]
                        else None,
                    }
                    for name, values in scores.items()
                }
            }
        )
    )


if __name__ == "__main__":
    main()
