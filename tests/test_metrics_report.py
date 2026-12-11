import json
import subprocess
import sys


def test_metrics_report_displays_outcomes_and_review_coverage(tmp_path):
    report, reviews, output = (tmp_path / name for name in ("run.json", "reviews.json", "out.md"))
    cases = [
        {"id": "covered", "expected_statuses": ["answered"], "status": "answered"},
        {"id": "missing", "expected_statuses": ["escalated"], "status": "escalated"},
        {"id": "ambiguous", "expected_statuses": ["needs_input"], "status": "escalated"},
    ]
    report.write_text(
        json.dumps(
            {
                "commit": "abcdef0",
                "models": {"chat": {"name": "fixture"}},
                "cases": [dict(case, mode="react", total_ms=1000, model_calls=1) for case in cases],
            }
        )
    )
    reviews.write_text(
        json.dumps({f"{report}#react": {"covered": {"correct": True, "complete": False}}})
    )
    command = [
        sys.executable,
        "scripts/metrics_report.py",
        "--react",
        str(report),
        "--reviews",
        str(reviews),
        "--output",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)
    markdown = output.read_text()
    assert "| 3 | 2/3 | 1/1 | 0/1 |" in markdown
    assert "| 1/1 | 0/1 | 1/3 |" in markdown
    assert "| ambiguous | escalated | исход расходится с разметкой |" in markdown
    reviews.write_text(
        json.dumps({f"{report}#react": {"absent": {"correct": True, "complete": True}}})
    )
    invalid = subprocess.run(command, capture_output=True, text=True)
    assert invalid.returncode != 0
    assert "Некорректная ручная оценка" in invalid.stderr
