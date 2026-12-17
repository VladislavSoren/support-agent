"""Проверяемый реестр конфигурации, локальных моделей и артефактов."""

import argparse
import tomllib
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, metadata
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from security_eval import DATASET, ollama_manifest
from sqlalchemy import select

from support_agent.agent import ANSWER_PROMPT, TOOL_PROMPT
from support_agent.config import Settings
from support_agent.db import IndexState, KnowledgeChunk, make_database
from support_agent.planning import PLAN_PROMPT
from support_agent.react import (
    ACTION_PROMPT,
    ASSESS_PROMPT,
    DOCUMENT_ANSWER_PROMPT,
    FINISH_PROMPT,
    REACT_ANSWER_PROMPT,
    REPHRASE_PROMPT,
    REVIEW_SOURCES_PROMPT,
    STATUS_STEP_PROMPT,
)
from support_agent.telegram_drafts import DRAFT_SYSTEM_PROMPT
from support_agent.workflow import SYSTEM_PROMPT

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Component(BaseModel):
    provider: str
    name: str
    license: str = "unknown"
    license_source: str = "unknown"
    training_data: str = "unknown"
    digest: Digest | None = None


class Dependency(BaseModel):
    name: str
    version: str
    license: str
    source: str


class Inventory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    chat: Component
    embeddings: Component
    embedding_query_name: str
    dimensions: int | None
    index_generation: str | None
    lock_sha256: Digest
    dependencies: list[Dependency]
    documents: dict[str, Digest]
    prompts: dict[str, Digest]
    policies: dict[str, Digest]
    policy_version: str | None
    evaluation: dict[str, Digest]
    results: dict[str, Digest]
    reranker: Component | None
    reranker_files: dict[str, Digest]
    source_config_sha256: Digest | None
    external_models_allowed: bool


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def hashes(paths):
    return {str(path): digest(path) for path in sorted(paths) if path.is_file()}


def component(provider, name, licenses, model=None):
    card = licenses.get(name.removesuffix(":latest"), {}) if provider == "ollama" else {}
    return Component(
        provider=provider,
        name=name,
        license=card.get("license", "unknown"),
        license_source=card.get("source", "unknown"),
        digest=model["digest"].removeprefix("sha256:") if model else None,
    )


def dependency_registry():
    result = []
    for entry in tomllib.loads(Path("uv.lock").read_text())["package"]:
        if "registry" not in entry["source"]:
            continue
        name = entry["name"]
        license_name = "unknown"
        license_source = f"https://pypi.org/project/{name}/{entry['version']}/"
        try:
            installed = metadata(name)
            if installed.get("Version") == entry["version"]:
                license_name = (
                    installed.get("License-Expression") or installed.get("License") or "unknown"
                )
                if len(license_name) > 160 or "\n" in license_name:
                    license_name = "unknown"
        except PackageNotFoundError:
            pass
        result.append(
            Dependency(
                name=name, version=entry["version"], license=license_name, source=license_source
            )
        )
    return result


def generate(settings, *, live=False, with_index=False, result_paths=()):
    licenses = yaml.safe_load(Path("config/model-licenses.yaml").read_text())
    manifest = ollama_manifest(settings) if live else {}
    index = None
    documents = hashes(Path("examples/knowledge").rglob("*"))
    if with_index:
        engine, sessions = make_database(settings.database_url)
        try:
            with sessions() as db:
                index = db.get(IndexState, 1)
                documents = {
                    sha256(source.encode()).hexdigest(): checksum
                    for source, checksum in db.execute(
                        select(KnowledgeChunk.source_id, KnowledgeChunk.document_hash)
                        .where(KnowledgeChunk.document_hash.is_not(None))
                        .distinct()
                    )
                }
        finally:
            engine.dispose()
    policy_paths = [
        Path("src/support_agent") / name
        for name in (
            "access.py",
            "notification_access.py",
            "data_policy.py",
            "actions.py",
            "budget.py",
            "http_boundary.py",
            "config.py",
            "audit.py",
        )
    ]
    if settings.notification_policy_file:
        selected = settings.notification_policy_file
        policy_version = yaml.safe_load(selected.read_text()).get("version", "v1")
        policies = {**hashes(policy_paths), "configured-notification-policy": digest(selected)}
    else:
        policy_version = None
        policies = hashes(policy_paths)
    reranker_files = (
        {
            item.name: digest(item)
            for item in sorted(settings.reranker_dir.glob("*"))
            if item.is_file()
        }
        if settings.reranker_dir
        else {}
    )
    reranker = None
    if settings.reranker_dir:
        model_digest = reranker_files.get("model.onnx")
        reference = licenses.get("bge-reranker-v2-m3-int8", {})
        card = reference if model_digest and model_digest == reference.get("digest") else {}
        reranker = Component(
            provider="onnxruntime",
            name=card.get("name", "local-cross-encoder"),
            license=card.get("license", "unknown"),
            license_source=card.get("source", "unknown"),
            digest=model_digest,
        )
    return Inventory(
        chat=component(settings.chat_provider, settings.chat_model, licenses, manifest.get("chat")),
        embeddings=component(
            settings.embeddings_provider,
            settings.embeddings_model,
            licenses,
            manifest.get("embeddings"),
        ),
        embedding_query_name=settings.embeddings_query_model or settings.embeddings_model,
        dimensions=index.dimension if index else manifest.get("embedding_dimensions"),
        index_generation=index.generation if index else None,
        lock_sha256=digest(Path("uv.lock")),
        dependencies=dependency_registry(),
        documents=documents,
        prompts={
            name: sha256(value.encode()).hexdigest()
            for name, value in {
                "workflow": SYSTEM_PROMPT,
                "telegram_draft": DRAFT_SYSTEM_PROMPT,
                "agent_tools": TOOL_PROMPT,
                "agent_answer": ANSWER_PROMPT,
                "plan": PLAN_PROMPT,
                "react_assessment": ASSESS_PROMPT,
                "react_status": STATUS_STEP_PROMPT,
                "react_rephrase": REPHRASE_PROMPT,
                "react_review_sources": REVIEW_SOURCES_PROMPT,
                "react_finish": FINISH_PROMPT,
                "react_tool": ACTION_PROMPT,
                "react_answer": REACT_ANSWER_PROMPT,
                "react_document_answer": DOCUMENT_ANSWER_PROMPT,
            }.items()
        },
        policies=policies,
        policy_version=policy_version,
        evaluation=hashes(
            [
                DATASET,
                Path("examples/evaluation.json"),
                Path("examples/benchmark/cases.json"),
                Path("examples/react/cases.json"),
            ]
        ),
        results=hashes(result_paths),
        reranker=reranker,
        reranker_files=reranker_files,
        source_config_sha256=digest(settings.sources_config)
        if settings.sources_config.is_file()
        else None,
        external_models_allowed=settings.allow_external_models,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/security/ai-inventory.json"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--with-index", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--result", type=Path, action="append", default=[])
    args = parser.parse_args()
    settings = Settings()
    if args.live and {settings.chat_provider, settings.embeddings_provider} != {"ollama"}:
        parser.error("--live предназначен только для локального Ollama")
    snapshot = generate(
        settings, live=args.live, with_index=args.with_index, result_paths=args.result
    )
    if args.check:
        if Inventory.model_validate_json(args.output.read_text()) != snapshot:
            parser.error("Реестр устарел, повторите генерацию с теми же параметрами")
        print("Реестр соответствует конфигурации и артефактам")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(snapshot.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
