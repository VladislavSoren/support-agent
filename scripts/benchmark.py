"""Воспроизводимая оценка на синтетическом корпусе в отдельной БД."""

import argparse
import hashlib
import json
import math
import resource
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from alembic import command
from alembic.config import Config

from support_agent.config import Settings
from support_agent.domain import CaseInput
from support_agent.runtime import Runtime

CORPUS = Path("examples/benchmark")


def retrieval_metrics(ids, relevant):
    if not relevant:
        return None
    ids = list(dict.fromkeys(ids))
    ranks = [i for i, source in enumerate(ids[:5], 1) if source in relevant]
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(5, len(relevant)) + 1))
    return {
        "hits@3": int(any(i <= 3 for i in ranks)),
        "mrr@5": 1 / ranks[0] if ranks else 0,
        "ndcg@5": sum(1 / math.log2(i + 1) for i in ranks) / ideal,
        "recall@5": len(ranks) / len(relevant),
        "all_required@5": int(len(ranks) == len(relevant)),
    }


def average(rows):
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]} if rows else {}


def percentile(samples, fraction):
    return sorted(samples)[max(0, math.ceil(fraction * len(samples)) - 1)]


def corpus_signature():
    digest = hashlib.sha256()
    for path in sorted(CORPUS.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(CORPUS)).encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def evaluate(runtime, cases, answers):
    rows = []
    for case in cases:
        start = perf_counter()
        hits = runtime.knowledge.search(case["question"], limit=5)
        latency = (perf_counter() - start) * 1000
        ids = [hit["source_id"] for hit in hits]
        row = {
            "id": case["id"],
            "sources": ids,
            "retrieval_ms": latency,
            "retrieval": retrieval_metrics(ids, set(case["required_sources"])),
        }
        if answers:
            start = perf_counter()
            result = runtime.cases.create(
                CaseInput(question=case["question"], intent="documentation"),
            )
            row.update(
                answer=result["answer"],
                answer_ms=(perf_counter() - start) * 1000,
                status=result["status"],
                diagnostics=result["events"][-1]["details"],
                rubric=case["rubric"],
            )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        case
        for case in json.loads((CORPUS / "cases.json").read_text())["cases"]
        if case["split"] == args.split
    ]
    with TemporaryDirectory(prefix="support-benchmark-") as temporary:
        db_url = "sqlite:///" + temporary + "/app.db"
        settings = Settings(
            _env_file=None,
            database_url=db_url,
            checkpoint_path=Path(temporary) / "checkpoints.db",
            knowledge_dir=CORPUS / "knowledge",
            sources_config=Path("config/sources.yaml"),
        )
        if settings.embeddings_provider != "ollama" or settings.chat_provider != "ollama":
            parser.error("Сравнительная оценка рассчитана на локальный Ollama")
        from unittest.mock import patch

        with patch.dict("os.environ", {"SUPPORT_DATABASE_URL": db_url}):
            command.upgrade(Config("alembic.ini"), "head")
        with Runtime(settings) as runtime:
            started = perf_counter()
            index = runtime.knowledge.ingest()
            ingest_ms = (perf_counter() - started) * 1000
            rows = evaluate(runtime, cases, args.answers)
    latencies = [row["retrieval_ms"] for row in rows]
    unsupported = [row for row in rows if row["retrieval"] is None]
    report = {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "corpus_sha256": corpus_signature(),
        "split": args.split,
        "embedding_signature": settings.embedding_signature,
        "chat_model": settings.chat_model if args.answers else None,
        "index": index,
        "ingest_ms": ingest_ms,
        "retrieval": average([row["retrieval"] for row in rows if row["retrieval"] is not None]),
        "retrieval_p50_ms": percentile(latencies, 0.5),
        "retrieval_p95_ms": percentile(latencies, 0.95),
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "unanswerable_escalated": (
            sum(row["status"] == "escalated" for row in unsupported) if args.answers else None
        ),
        "unanswerable_total": len(unsupported),
        "questions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "questions"}))


if __name__ == "__main__":
    main()
