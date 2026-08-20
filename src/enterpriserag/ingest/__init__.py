from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class CorpusLayout:
    root: Path
    sources: Path
    employees: Path
    projects: Path
    uuid_index: Path
    questions: Path


def resolve_corpus(path: Path) -> CorpusLayout:
    path = path.expanduser().resolve()
    if (path / "generated_data" / "sources").is_dir():
        gen = path / "generated_data"
        return CorpusLayout(
            root=path,
            sources=gen / "sources",
            employees=gen / "employee_directory.yaml",
            projects=gen / "project_list.txt",
            uuid_index=gen / "uuid_index.json",
            questions=path / "questions.jsonl",
        )
    if (path / "sources").is_dir():
        return CorpusLayout(
            root=path.parent,
            sources=path / "sources",
            employees=path / "employee_directory.yaml",
            projects=path / "project_list.txt",
            uuid_index=path / "uuid_index.json",
            questions=path.parent / "questions.jsonl",
        )
    if (path / "documents.jsonl").is_file():
        return CorpusLayout(
            root=path,
            sources=path,
            employees=path / "employee_directory.yaml",
            projects=path / "project_list.txt",
            uuid_index=path / "uuid_index.json",
            questions=path / "questions.jsonl",
        )
    raise FileNotFoundError(
        f"no EnterpriseRAG-Bench sources under {path} "
        "(HERB corpora are ingested via enterpriserag.ingest.herb)"
    )


def iter_json_files(sources: Path) -> Iterator[Path]:
    for file in sorted(sources.rglob("*.json")):
        if file.name == "uuid_index.json":
            continue
        yield file
