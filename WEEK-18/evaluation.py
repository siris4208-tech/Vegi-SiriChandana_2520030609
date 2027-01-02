"""Evaluate the running Week 18 RAG API using test_cases.json."""
import json
import time
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
TEST_FILE = Path(__file__).with_name("test_cases.json")
OUTPUT_FILE = Path(__file__).with_name("evaluation_results.json")

def main():
    cases = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    results = []

    for case in cases:
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{BASE_URL}/ask",
                json={"question": case["question"], "top_k": 3},
                timeout=200,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            response.raise_for_status()
            payload = response.json()
            answer = str(payload.get("answer", ""))
            citations = payload.get("citations", [])
            refused = (
                "don't have enough information" in answer.lower()
                or "do not have enough information" in answer.lower()
                or "cannot answer" in answer.lower()
                or "can't answer" in answer.lower()
            )
            observed = "refusal" if refused else "answer"
            results.append({
                "id": case["id"],
                "question": case["question"],
                "expected": case["expected"],
                "observed": observed,
                "passed": observed == case["expected"],
                "status_code": response.status_code,
                "retrieved_chunks": payload.get("retrieved_chunks", 0),
                "citation_count": len(citations),
                "latency_ms": elapsed_ms,
                "answer": answer,
            })
            print(f'{case["id"]}: {"PASS" if observed == case["expected"] else "CHECK"} '
                  f'({observed}, {elapsed_ms} ms)')
        except Exception as exc:
            results.append({
                "id": case["id"],
                "question": case["question"],
                "expected": case["expected"],
                "observed": "error",
                "passed": False,
                "error": str(exc),
            })
            print(f'{case["id"]}: ERROR - {exc}')

    total = len(results)
    passed = sum(1 for item in results if item.get("passed"))
    summary = {
        "release": "v0.3",
        "total_cases": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate_percent": round((passed / total) * 100, 2) if total else 0,
        "results": results,
    }
    OUTPUT_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nEvaluation: {passed}/{total} passed "
          f"({summary['pass_rate_percent']}%).")
    print(f"Saved: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
