from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from enterpriserag.ingest import CorpusLayout
from enterpriserag.schema import extra_labels_for_source

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
HANDLE_RE = re.compile(r"@([A-Za-z][A-Za-z0-9._\-]{1,40})")
TICKET_RE = re.compile(r"\b[A-Z]{2,10}-\d+\b")
IS_FACT_RE = re.compile(r"\b([A-Z][^.]{2,80}?)\s+(?:is|are|was|were)\s+([^.]{2,80})\.")


@dataclass(frozen=True)
class PersonSeed:
    name: str
    email: str
    handle: str


@dataclass(frozen=True)
class ProjectSeed:
    name: str
    slug: str


@dataclass(frozen=True)
class ExtractedDoc:
    source_id: str
    source_type: str
    path: str
    title: str
    body: str
    timestamp: int
    labels: tuple[str, ...]
    author_emails: tuple[str, ...]
    author_names: tuple[str, ...]
    mentions: tuple[str, ...]
    tickets: tuple[str, ...]
    project_hits: tuple[str, ...]
    facts: tuple[tuple[str, str], ...]


def source_type_from_path(rel_path: str) -> str:
    head = Path(rel_path).parts[0] if rel_path else ""
    return head.replace("-", "_")


def parse_timestamp(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if not text:
        return 0
    if text.isdigit():
        return int(text)
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return int(datetime.strptime(text, fmt).timestamp())
        except ValueError:
            continue
    try:
        return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return 0


def extract_title_body(doc: Mapping[str, Any]) -> tuple[str, str]:
    title_field = doc.get("title_field_name")
    if isinstance(title_field, str) and title_field in doc:
        title = str(doc[title_field])
    else:
        title = str(doc.get("title") or doc.get("name") or doc.get("subject") or "")
    content_fields = doc.get("content_field_names")
    if isinstance(content_fields, list) and content_fields:
        parts: list[str] = []
        for field_name in content_fields:
            if field_name not in doc:
                continue
            value = doc[field_name]
            if isinstance(value, list):
                value = "\n".join(str(item) for item in value)
            if len(content_fields) == 1:
                parts.append(str(value))
            else:
                parts.append(f"{field_name}:\n{value}")
        return title, "\n\n".join(parts)
    for key in ("content", "body", "text", "message", "description"):
        if key in doc:
            return title, str(doc[key])
    skip = {
        "dataset_doc_uuid",
        "title_field_name",
        "content_field_names",
        "source_type",
    }
    leftovers = [f"{key}: {value}" for key, value in doc.items() if key not in skip]
    return title, "\n".join(leftovers)


def load_employees(path: Path) -> list[PersonSeed]:
    if not path.exists():
        return []
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    people: list[PersonSeed] = []
    departments: Any = payload.get("departments", payload) if isinstance(payload, dict) else payload
    buckets: list[Any]
    if isinstance(departments, dict):
        buckets = list(departments.values())
    elif isinstance(departments, list):
        buckets = [departments]
    else:
        buckets = []
    for bucket in buckets:
        if not isinstance(bucket, list):
            continue
        for raw in bucket:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            email = str(raw.get("email") or "").strip().lower()
            handle = str(raw.get("handle") or email.split("@")[0] if email else "").strip()
            if name or email:
                people.append(PersonSeed(name=name, email=email, handle=handle))
    return people


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def load_projects(path: Path) -> list[ProjectSeed]:
    if not path.exists():
        return []
    seeds: list[ProjectSeed] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        seeds.append(ProjectSeed(name=text, slug=slugify(text)))
    return seeds


def load_uuid_index(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value) for key, value in payload.items()}


def load_gold_ids(questions_path: Path) -> set[str]:
    if not questions_path.exists():
        return set()
    gold: set[str] = set()
    for line in questions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for doc_id in row.get("expected_doc_ids") or []:
            gold.add(str(doc_id))
    return gold


def chunk_text(text: str, target_tokens: int = 512) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    width = max(int(target_tokens * 0.75), 32)
    chunks: list[str] = []
    for start in range(0, len(words), width):
        chunks.append(" ".join(words[start : start + width]))
    return chunks


def _strings_in(doc: Mapping[str, Any], keys: Iterable[str]) -> tuple[str, ...]:
    found: list[str] = []
    for key in keys:
        value = doc.get(key)
        if isinstance(value, str) and value.strip():
            found.append(value.strip())
        elif isinstance(value, list):
            found.extend(str(item).strip() for item in value if str(item).strip())
    return tuple(dict.fromkeys(found))


def extract_facts(text: str) -> tuple[tuple[str, str], ...]:
    facts: list[tuple[str, str]] = []
    for match in IS_FACT_RE.finditer(text):
        subject = match.group(1).strip()
        predicate = match.group(2).strip()
        topic = slugify(subject)[:80]
        facts.append((topic, f"{subject} is {predicate}"))
    return tuple(facts[:8])


def extract_document(
    doc: Mapping[str, Any],
    rel_path: str,
    projects: Sequence[ProjectSeed],
    people: Sequence[PersonSeed],
) -> ExtractedDoc:
    source_id = str(doc.get("dataset_doc_uuid") or Path(rel_path).stem)
    source_type = str(doc.get("source_type") or source_type_from_path(rel_path))
    title, body = extract_title_body(doc)
    blob = f"{title}\n{body}"
    timestamp = parse_timestamp(
        doc.get("timestamp")
        or doc.get("created_at")
        or doc.get("updated_at")
        or doc.get("date")
    )
    emails = tuple(dict.fromkeys(email.lower() for email in EMAIL_RE.findall(blob)))
    author_emails = _strings_in(doc, ("author_email", "from_email", "email")) + emails[:1]
    author_names = _strings_in(doc, ("author", "from", "sender", "created_by"))
    handles = tuple(dict.fromkeys(HANDLE_RE.findall(blob)))
    name_hits = tuple(
        person.name
        for person in people
        if person.name and person.name in blob
    )
    project_hits = tuple(
        project.slug
        for project in projects
        if project.name and (project.name in blob or project.slug in rel_path)
    )
    return ExtractedDoc(
        source_id=source_id,
        source_type=source_type,
        path=rel_path,
        title=title,
        body=body,
        timestamp=timestamp,
        labels=extra_labels_for_source(source_type),
        author_emails=tuple(dict.fromkeys(e.lower() for e in author_emails if e)),
        author_names=tuple(dict.fromkeys(author_names + name_hits)),
        mentions=handles + name_hits,
        tickets=tuple(dict.fromkeys(TICKET_RE.findall(blob))),
        project_hits=project_hits,
        facts=extract_facts(blob),
    )
