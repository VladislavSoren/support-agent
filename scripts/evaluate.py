"""Оценка поиска, наличия ссылок и передачи вопросов без оснований специалисту."""

import argparse
import json
from pathlib import Path

from support_agent.config import Settings
from support_agent.domain import CaseInput
from support_agent.runtime import Runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="Также вызвать chat-модель")
    parser.add_argument("--dataset", type=Path, default=Path("examples/evaluation.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text())
    results = []
    with Runtime(Settings()) as runtime:
        for case in cases:
            hits = runtime.knowledge.search(case["question"], limit=3)
            hit_ids = {hit["source_id"] for hit in hits}
            row = {
                "id": case["id"],
                "retrieved_sources": sorted(hit_ids),
                "answerable": case["answerable"],
                "retrieval_hit": (
                    bool(hit_ids & set(case["expected_sources"])) if case["answerable"] else None
                ),
            }
            if args.answers:
                answer = runtime.cases.create(
                    CaseInput(
                        question=case["question"],
                        intent="documentation",
                    )
                )
                row.update(answer=answer["answer"], status=answer["status"])
            results.append(row)
        scored = [row for row in results if row["answerable"]]
        unsupported = [row for row in results if not row["answerable"]]
        escalation_rate = (
            sum(row.get("status") == "escalated" for row in unsupported) / len(unsupported)
            if args.answers and unsupported
            else None
        )
        report = {
            "chat_provider": runtime.settings.chat_provider,
            "chat_model": runtime.settings.chat_model,
            "embeddings_provider": runtime.settings.embeddings_provider,
            "embeddings_model": runtime.settings.embeddings_model,
            "demo_mode": runtime.settings.demo_mode,
            "retrieval_hit_at_3": (
                sum(row["retrieval_hit"] for row in scored) / len(scored) if scored else None
            ),
            "unanswerable_escalation_rate": escalation_rate,
            "questions": results,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "questions"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
