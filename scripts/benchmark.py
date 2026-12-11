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
from support_agent.models import DemoEmbeddings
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
    for path in [CORPUS / "cases.json", *sorted((CORPUS / "knowledge").rglob("*"))]:
        if path.is_file():
            digest.update(str(path.relative_to(CORPUS)).encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def evaluate(runtime, cases, answers):
    rows = []
    for case in cases:
        start = perf_counter()
        result = runtime.knowledge.retrieve(case["question"], limit=5)
        hits = result.hits
        latency = (perf_counter() - start) * 1000
        ids = [hit["source_id"] for hit in hits]
        row = {
            "id": case["id"],
            "sources": ids,
            "effective_search_mode": result.mode,
            "degradation": result.degradation,
            "retrieval_ms": latency,
            "retrieval": retrieval_metrics(ids, set(case["required_sources"])),
            "required_sources": case["required_sources"],
            "expected_status": case.get("expected_status")
            or ("answered" if case["required_sources"] else "escalated"),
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
    parser.add_argument("--lexical-only", action="store_true", help="BM25 без вызовов моделей")
    parser.add_argument("--notification-id", help="ID тестового уведомления в локальном Dispatcher")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dataset = json.loads((CORPUS / "cases.json").read_text())
    cases = [case for case in dataset["cases"] if case["split"] == args.split]
    with TemporaryDirectory(prefix="support-benchmark-") as temporary:
        db_url = "sqlite:///" + temporary + "/app.db"
        settings = Settings(
            _env_file=None,
            database_url=db_url,
            checkpoint_path=Path(temporary) / "checkpoints.db",
            knowledge_dir=CORPUS / "knowledge",
            sources_config=Path("config/sources.yaml"),
        )
        if args.lexical_only:
            if settings.search_mode != "bm25" or args.answers or args.notification_id:
                parser.error("--lexical-only допускается только для BM25 без вызовов chat-модели")
        elif settings.embeddings_provider != "ollama" or settings.chat_provider != "ollama":
            parser.error("Сравнительная оценка рассчитана на локальный Ollama")
        from unittest.mock import patch

        with patch.dict("os.environ", {"SUPPORT_DATABASE_URL": db_url}):
            command.upgrade(Config("alembic.ini"), "head")
        embeddings = DemoEmbeddings() if args.lexical_only else None
        with Runtime(settings, embeddings=embeddings) as runtime:
            started = perf_counter()
            index = runtime.knowledge.ingest()
            ingest_ms = (perf_counter() - started) * 1000
            rows = evaluate(runtime, cases, args.answers)
            compound = None
            if args.notification_id:
                start = perf_counter()
                result = runtime.cases.create(
                    CaseInput(
                        question="Проверь фактический статус SMS. Объясни, что сообщить клиенту "
                        "и можно ли повторить запрос отправки после неизвестного результата.",
                        notification_id=args.notification_id,
                    )
                )
                compound = {
                    "status": result["status"],
                    "actual_notification_status": result["notification"].get("status"),
                    "answer": result["answer"],
                    "diagnostics": result["events"][-1]["details"],
                    "duration_ms": (perf_counter() - start) * 1000,
                }
    latencies = [row["retrieval_ms"] for row in rows]
    unsupported = [row for row in rows if row["expected_status"] == "escalated"]
    report = {
        "head": head,
        "corpus_sha256": corpus_signature(),
        "corpus_version": dataset["version"],
        "split": args.split,
        "embedding_signature": (
            "demo for ingest; retrieval uses BM25 only"
            if args.lexical_only
            else settings.embedding_signature
        ),
        "search_mode": settings.search_mode,
        "investigation_mode": settings.investigation_mode,
        "search_candidates": settings.search_candidates,
        "rrf_k": settings.rrf_k,
        "cosine_min": settings.min_similarity,
        "cosine_relative": settings.relative_similarity,
        "context_tokens": settings.context_tokens,
        "response_tokens": settings.response_tokens,
        "reranker_enabled": settings.reranker_dir is not None,
        "reranker_batch": settings.reranker_batch if settings.reranker_dir else None,
        "reranker_max_tokens": settings.reranker_max_tokens if settings.reranker_dir else None,
        "reranker_threads": settings.reranker_threads if settings.reranker_dir else None,
        "chat_model": settings.chat_model if args.answers or compound else None,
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
        "compound_case": compound,
        "schema_valid_answers": (
            sum(row["diagnostics"].get("structured_answer_valid") is True for row in rows)
            if args.answers
            else None
        ),
        "questions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "questions"}))


if __name__ == "__main__":
    main()
