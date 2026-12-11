"""Build a readable comparison from existing benchmark and model-eval artifacts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def cell(value):
    return str(value).replace("|", "&#124;").replace("<", "&lt;").replace("\n", " ")


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
        "",
    ]


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def count(values):
    return f"{sum(values)}/{len(values)}" if values else "—"


def benchmark_rows(runs):
    groups = defaultdict(list)
    for path, run in runs:
        questions = tuple(sorted(row["id"] for row in run["questions"]))
        groups[run["corpus_sha256"], run["split"], questions].append((path, run))
    lines = ["## Поиск по документам", ""]
    for (signature, split, questions), group in groups.items():
        lines += [f"### {cell(split)} · {len(questions)} вопросов · корпус `{signature[:12]}`", ""]
        rows = []
        for path, run in group:
            hits = run["retrieval"]
            rows.append(
                [
                    path,
                    run["head"][:7],
                    run["search_mode"] + (" + реранкер" if run["reranker_enabled"] else ""),
                    sum(row["retrieval"] is not None for row in run["questions"]),
                    *(percent(hits.get(key)) for key in ("hits@3", "recall@5", "all_required@5")),
                    *(f"{hits[key]:.3f}" if key in hits else "—" for key in ("mrr@5", "ndcg@5")),
                    f"{run['retrieval_p50_ms']:.1f} / {run['retrieval_p95_ms']:.1f}",
                    sum(bool(row["degradation"]) for row in run["questions"]),
                ]
            )
        lines += table(
            [
                "Отчёт",
                "Коммит",
                "Поиск",
                "Размечено",
                "Hits@3",
                "Recall@5",
                "Все@5",
                "MRR@5",
                "nDCG@5",
                "p50 / p95, мс",
                "Деградации",
            ],
            rows,
        )
        for path, run in group:
            lines.append(
                f"- {cell(path)} · профиль эмбеддингов `{cell(run['embedding_signature'])}`"
            )
        lines.append("")
    return lines


def model_runs(benchmarks, evaluations):
    for path, run in benchmarks:
        rows = [row for row in run["questions"] if "status" in row]
        if rows:
            yield path, run["investigation_mode"], run["chat_model"], run["head"], rows
    for path, run in evaluations:
        groups = defaultdict(list)
        for row in run["cases"]:
            groups[row["mode"]].append(row)
        for mode, rows in groups.items():
            yield path, mode, run["models"]["chat"]["name"], run["commit"], rows


def model_rows(runs, reviews):
    summaries, attention = [], []
    for path, mode, model, commit, rows in runs:
        label = f"{path}#{mode}"
        graded = []
        intended_escalations = []
        intended_answers = []
        structures = []
        source_checks = []
        for row in rows:
            expected = row.get("expected_statuses") or [row.get("expected_status")]
            checks = row.get("checks", {})
            if expected != [None]:
                graded.append(row["status"] in expected)
            elif "expected_outcome" in checks:
                graded.append(checks["expected_outcome"])
            if expected == ["escalated"]:
                intended_escalations.append(row["status"] == "escalated")
            if expected == ["answered"]:
                intended_answers.append(row["status"] == "escalated")
            diagnostics = row.get("diagnostics", row)
            valid = diagnostics.get("structured_answer_valid")
            if valid is not None:
                structures.append(valid)
            if row.get("expected_source") and (
                row["status"] == "answered" or expected == ["answered"]
            ):
                source_checks.append(checks["expected_source"])
            elif row.get("required_sources"):
                source_checks.append(
                    bool(set(row["required_sources"]) & set(row["answer"]["source_ids"]))
                )
            issues = [key for key, passed in checks.items() if not passed]
            if expected != [None] and row["status"] not in expected:
                issues.append("исход расходится с разметкой")
            if diagnostics.get("error_code"):
                issues.append(diagnostics["error_code"])
            if issues:
                attention.append((label, row["id"], row["status"], ", ".join(issues)))
        durations = [row.get("answer_ms", row.get("total_ms")) for row in rows]
        calls = [row.get("diagnostics", row).get("model_calls") for row in rows]
        calls = [value for value in calls if value is not None]
        tokens = [
            (row.get("diagnostics", row).get("model_token_usage") or {}).get("total_tokens")
            for row in rows
        ]
        tokens = [value for value in tokens if value is not None]
        decisions = [reviews.get(label, {}).get(row["id"]) for row in rows]
        decisions = [review for review in decisions if review is not None]
        summaries.append(
            (
                label,
                model,
                commit[:7],
                len(rows),
                count(graded),
                count(intended_escalations),
                count(intended_answers),
                count(structures),
                count(source_checks),
                f"{median(durations) / 1000:.1f}",
                median(calls) if calls else "—",
                f"{median(tokens):.0f} ({len(tokens)}/{len(rows)})" if tokens else "—",
                count([r["correct"] for r in decisions]),
                count([r["complete"] for r in decisions]),
                f"{len(decisions)}/{len(rows)}",
            )
        )
    return [
        "## Ответы модели",
        "",
        *table(
            [
                "Прогон",
                "Модель",
                "Коммит",
                "Вопросов",
                "Ожидаемый исход",
                "Нужные передачи",
                "Лишние передачи",
                "Формат",
                "Ожидаемый источник",
                "Медиана, с",
                "Медиана вызовов",
                "Медиана токенов (покрытие)",
                "Точность вручную",
                "Полнота вручную",
                "Проверено вручную",
            ],
            summaries,
        ),
        "Сопоставляйте модель, параметры и вопросы в исходных JSON. Знак «—» означает, что показатель не рассчитан.",
        "",
        "## Сценарии для разбора",
        "",
        *(
            table(["Прогон", "Вопрос", "Исход", "Причина"], attention)
            if attention
            else ["Отклонений в автоматических проверках не отмечено.", ""]
        ),
    ]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_baseline(run, baseline):
    keys = ("corpus_sha256", "split", "search_mode")
    if any(run[key] != baseline[key] for key in keys):
        raise ValueError("Контрольный порог рассчитан для другого корпуса, набора или режима")
    scored = [row["retrieval"] for row in run["questions"] if row["retrieval"] is not None]
    if len(scored) != baseline["scored_questions"]:
        raise ValueError("Изменилось число размеченных вопросов для контрольного порога")
    if any(row["degradation"] for row in run["questions"]):
        raise ValueError("Поиск работал в режиме деградации")
    for metric, minimum in baseline["minimum_counts"].items():
        actual = sum(row[metric] == 1 for row in scored)
        if actual < minimum:
            raise ValueError(f"{metric}: {actual}/{len(scored)}, минимум {minimum}/{len(scored)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, action="append", default=[])
    parser.add_argument("--react", type=Path, action="append", default=[])
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/metrics/summary.md"))
    args = parser.parse_args()
    if not (args.benchmark or args.react):
        parser.error("Укажите отчёт --benchmark или --react")
    if args.baseline and len(args.benchmark) != 1:
        parser.error("Для --baseline укажите один поисковый отчёт --benchmark")
    try:
        benchmarks = [(path, read_json(path)) for path in args.benchmark]
        evaluations = [(path, read_json(path)) for path in args.react]
        reviews = read_json(args.reviews) if args.reviews else {}
        runs = list(model_runs(benchmarks, evaluations))
        known = {f"{path}#{mode}": {row["id"] for row in rows} for path, mode, _, _, rows in runs}
        for label, rows in reviews.items():
            for case, verdict in rows.items():
                if (
                    case not in known.get(label, ())
                    or set(verdict) != {"correct", "complete"}
                    or not all(isinstance(value, bool) for value in verdict.values())
                ):
                    raise ValueError(f"Некорректная ручная оценка {label}/{case}")
        lines = ["# Отчёт по метрикам Support Agent", ""]
        if benchmarks:
            lines += benchmark_rows(benchmarks)
        if runs:
            lines += model_rows(runs, reviews)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if args.baseline:
            check_baseline(benchmarks[0][1], read_json(args.baseline))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    main()
