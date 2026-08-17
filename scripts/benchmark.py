from __future__ import annotations
import json
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import DocumentStore

def main() -> None:
    store = DocumentStore(); store.index("bench", {"total": 19.95, "vendor": "Demo Store"}, "Demo Store\nTOTAL 19.95")
    timings=[]
    for _ in range(100):
        started=perf_counter(); store.answer("bench", "What is the total?"); timings.append((perf_counter()-started)*1000)
    report={"queries": len(timings), "mean_latency_ms": round(sum(timings)/len(timings), 4), "p95_latency_ms": round(sorted(timings)[94],4), "note": "In-memory evidence retrieval benchmark."}
    Path("reports").mkdir(exist_ok=True); Path("reports/retrieval_benchmark.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__ == "__main__": main()
