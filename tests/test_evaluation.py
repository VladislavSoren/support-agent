import json
from pathlib import Path

from support_agent.knowledge import FilesLoader, SourceConfig


def test_evaluation_sources_exist_in_shipped_corpus():
    documents = FilesLoader(
        Path("examples/knowledge"),
        SourceConfig(
            kind="files",
            name="notification-docs",
        ),
    ).load()
    source_ids = {doc.metadata["source_id"] for doc in documents}
    cases = json.loads(Path("examples/evaluation.json").read_text())
    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        assert set(case["expected_sources"]).issubset(source_ids)
        assert bool(case["expected_sources"]) == case["answerable"]
