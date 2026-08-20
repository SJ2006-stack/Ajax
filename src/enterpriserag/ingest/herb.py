"""Flatten Salesforce HERB product JSON into graph documents.

HERB layout: https://github.com/SalesforceAIResearch/HERB
Each `data/products/*.json` bundles Slack, docs, meetings, URLs, and PRs for one
product, plus answerable/unanswerable questions. Metadata lives in
`data/metadata/employee.json` and `customers_data.json`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from enterpriserag.ingest.extract import (
    ExtractedDoc,
    PersonSeed,
    ProjectSeed,
    extract_document,
    slugify,
)
from enterpriserag.schema import Intent

HERB_QUESTION_PREFIX = "herb"


@dataclass(frozen=True)
class HerbLayout:
    root: Path
    products: Path
    employees: Path
    customers: Path


def is_herb_corpus(path: Path) -> bool:
    try:
        resolve_herb(path)
    except FileNotFoundError:
        return False
    return True


def resolve_herb(path: Path) -> HerbLayout:
    path = path.expanduser().resolve()
    candidates = [path, path / "data"]
    if path.name == "products":
        candidates.insert(0, path.parent)
    for cand in candidates:
        products = cand / "products"
        employees = cand / "metadata" / "employee.json"
        customers = cand / "metadata" / "customers_data.json"
        if products.is_dir() and employees.is_file():
            return HerbLayout(
                root=cand,
                products=products,
                employees=employees,
                customers=customers,
            )
    raise FileNotFoundError(f"no HERB data/products + metadata/employee.json under {path}")


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_herb_people(layout: HerbLayout) -> list[PersonSeed]:
    payload = _load_json(layout.employees)
    if not isinstance(payload, dict):
        return []
    people: list[PersonSeed] = []
    for employee_id, raw in payload.items():
        if not isinstance(raw, dict):
            continue
        eid = str(raw.get("employee_id") or employee_id).strip()
        name = str(raw.get("name") or "").strip()
        if not eid and not name:
            continue
        people.append(
            PersonSeed(
                name=name or eid,
                email=f"{eid.lower()}@herb.local" if eid else "",
                handle=eid,
            )
        )
    return people


def load_herb_customers(layout: HerbLayout) -> tuple[list[PersonSeed], list[ProjectSeed]]:
    payload = _load_json(layout.customers)
    rows: list[Any]
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = list(payload.values())
    else:
        rows = []
    people: list[PersonSeed] = []
    companies: dict[str, ProjectSeed] = {}
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        cust_id = str(raw.get("id") or "").strip()
        name = str(raw.get("name") or "").strip()
        company = str(raw.get("company") or "").strip()
        if cust_id or name:
            people.append(
                PersonSeed(
                    name=name or cust_id,
                    email=f"{cust_id.lower()}@customer.herb" if cust_id else "",
                    handle=cust_id,
                )
            )
        if company:
            companies[slugify(company)] = ProjectSeed(name=company, slug=slugify(company))
    return people, list(companies.values())


def iter_product_files(layout: HerbLayout, product: str | None = None) -> list[Path]:
    files = sorted(layout.products.glob("*.json"))
    if product:
        wanted = {product.lower(), slugify(product)}
        files = [file for file in files if file.stem.lower() in wanted]
    return files


def load_herb_projects(layout: HerbLayout, product: str | None = None) -> list[ProjectSeed]:
    projects = [ProjectSeed(name=file.stem, slug=slugify(file.stem)) for file in iter_product_files(layout, product)]
    _, companies = load_herb_customers(layout)
    seen = {project.slug for project in projects}
    for company in companies:
        if company.slug not in seen:
            projects.append(company)
            seen.add(company.slug)
    return projects


def _user_fields(blob: Mapping[str, Any]) -> dict[str, str]:
    if "User" in blob and isinstance(blob["User"], dict):
        user = blob["User"]
    else:
        user = blob
    return {
        "user_id": str(user.get("userId") or user.get("user_id") or ""),
        "timestamp": str(user.get("timestamp") or user.get("created_at") or ""),
        "text": str(user.get("text") or user.get("message") or ""),
        "utterance_id": str(user.get("utterranceID") or user.get("utteranceID") or user.get("id") or ""),
    }


def _slack_body(message: Mapping[str, Any]) -> tuple[str, str, str]:
    channel = message.get("Channel") if isinstance(message.get("Channel"), dict) else {}
    channel_name = str(channel.get("name") or "")
    payload = message.get("Message") if isinstance(message.get("Message"), dict) else message
    user = _user_fields(payload if isinstance(payload, dict) else {})
    source_id = str(message.get("id") or user["utterance_id"] or user["timestamp"])
    lines = [
        f"Message ID: {source_id}",
        f"Channel Name: {channel_name}",
        f"Timestamp: {user['timestamp']}",
        f"{user['user_id']}: {user['text']}",
    ]
    replies = message.get("ThreadReplies")
    if isinstance(replies, list):
        for reply in replies:
            if not isinstance(reply, dict):
                continue
            nested = reply.get("Message") if isinstance(reply.get("Message"), dict) else reply
            fields = _user_fields(nested if isinstance(nested, dict) else {})
            if fields["text"]:
                lines.append(f"{fields['user_id']}: {fields['text']}")
    title = channel_name or source_id
    return source_id, title, "\n".join(lines)


def _as_bench_doc(
    source_id: str,
    source_type: str,
    title: str,
    body: str,
    timestamp: object,
    author: str = "",
    rel_path: str = "",
) -> dict[str, object]:
    return {
        "dataset_doc_uuid": source_id,
        "source_type": source_type,
        "title_field_name": "title",
        "content_field_names": ["body"],
        "title": title,
        "body": body,
        "author": author,
        "timestamp": timestamp,
        "path": rel_path,
    }


def _gold_ids(product: Mapping[str, Any]) -> set[str]:
    gold: set[str] = set()
    questions = product.get("answerable_questions")
    if not isinstance(questions, list):
        return gold
    for row in questions:
        if not isinstance(row, dict):
            continue
        for citation in row.get("citations") or []:
            gold.add(str(citation))
    return gold


def _keep(source_id: str, gold: set[str], full: bool) -> bool:
    return full or not gold or source_id in gold


def flatten_product(
    product: Mapping[str, Any],
    product_name: str,
    people: Sequence[PersonSeed],
    projects: Sequence[ProjectSeed],
    full: bool,
) -> list[ExtractedDoc]:
    gold = _gold_ids(product)
    product_slug = slugify(product_name)
    docs: list[ExtractedDoc] = []

    def emit(raw: dict[str, object], rel: str) -> None:
        if not _keep(str(raw["dataset_doc_uuid"]), gold, full):
            return
        raw["body"] = f"[product={product_name}]\n{raw['body']}"
        extracted = extract_document(raw, rel, projects, people)
        if product_slug not in extracted.project_hits:
            extracted = replace(extracted, project_hits=extracted.project_hits + (product_slug,))
        docs.append(extracted)

    for message in product.get("slack") or []:
        if not isinstance(message, dict):
            continue
        source_id, title, body = _slack_body(message)
        user = _user_fields(message.get("Message") if isinstance(message.get("Message"), dict) else message)
        emit(
            _as_bench_doc(source_id, "slack", title, body, user["timestamp"], author=user["user_id"]),
            f"{product_name}/slack/{source_id}.json",
        )

    for document in product.get("documents") or []:
        if not isinstance(document, dict):
            continue
        source_id = str(document.get("id") or "")
        title = str(document.get("type") or source_id)
        body = (
            f"Doc ID: {source_id}\nLink: {document.get('document_link')}\n"
            f"{document.get('date')}\nAuthor: {document.get('author')}\n\n"
            f"{document.get('type')}\n{document.get('content')}"
        )
        emit(
            _as_bench_doc(
                source_id,
                "confluence",
                title,
                body,
                document.get("date"),
                author=str(document.get("author") or ""),
            ),
            f"{product_name}/documents/{source_id}.json",
        )

    for meeting in product.get("meeting_transcripts") or []:
        if not isinstance(meeting, dict):
            continue
        source_id = str(meeting.get("id") or "")
        participants = meeting.get("participants") or []
        body = (
            f"Meeting ID: {source_id}\n{meeting.get('date')}\n"
            f"Participants: {participants}\n\n{meeting.get('transcript')}"
        )
        emit(
            _as_bench_doc(source_id, "fireflies", source_id, body, meeting.get("date")),
            f"{product_name}/meetings/{source_id}.json",
        )

    for chat in product.get("meeting_chats") or []:
        if not isinstance(chat, dict):
            continue
        source_id = str(chat.get("id") or "")
        emit(
            _as_bench_doc(source_id, "slack", source_id, f"Meeting ID: {source_id}\n\nChats:\n{chat.get('text')}", 0),
            f"{product_name}/meeting_chats/{source_id}.json",
        )

    for url in product.get("urls") or []:
        if not isinstance(url, dict):
            continue
        source_id = str(url.get("id") or "")
        link = str(url.get("link") or "")
        body = f"URL: {link}\nID: {source_id}\n{url.get('description')}"
        emit(
            _as_bench_doc(source_id, "url", link or source_id, body, 0),
            f"{product_name}/urls/{source_id}.json",
        )

    for pull in product.get("prs") or []:
        if not isinstance(pull, dict):
            continue
        source_id = str(pull.get("id") or "")
        link = str(pull.get("link") or "")
        user = pull.get("user") if isinstance(pull.get("user"), dict) else {}
        reviews = pull.get("reviews") or []
        body = (
            f"PR ID: {source_id}\nLink: {link}\nTitle: {pull.get('title')}\n"
            f"State: {pull.get('state')} merged={pull.get('merged')} "
            f"number={pull.get('number')}\nAuthor: {user.get('login')}\n"
            f"Created: {pull.get('created_at')}\nReviews: {reviews}\n\n{pull.get('summary')}"
        )
        emit(
            _as_bench_doc(
                source_id,
                "github",
                str(pull.get("title") or source_id),
                body,
                pull.get("created_at"),
                author=str(user.get("login") or ""),
            ),
            f"{product_name}/prs/{source_id}.json",
        )
    return docs


def _directory_doc(source_id: str, title: str, body: str, people: Sequence[PersonSeed], projects: Sequence[ProjectSeed]) -> ExtractedDoc:
    raw = _as_bench_doc(source_id, "confluence", title, body, 0)
    return extract_document(raw, f"metadata/{source_id}.json", projects, people)


def flatten_herb(
    layout: HerbLayout,
    people: Sequence[PersonSeed],
    projects: Sequence[ProjectSeed],
    full: bool,
    product: str | None = None,
) -> list[ExtractedDoc]:
    docs: list[ExtractedDoc] = []
    employee_lines = [f"{person.handle}\t{person.name}" for person in people if person.handle.startswith("eid_")]
    customer_people, _ = load_herb_customers(layout)
    customer_lines = [f"{person.handle}\t{person.name}" for person in customer_people]
    company_index = _load_json(layout.customers)
    if isinstance(company_index, list):
        customer_lines = [
            f"{row.get('id')}\t{row.get('name')}\t{row.get('company')}\t{row.get('role')}"
            for row in company_index
            if isinstance(row, dict)
        ]
    docs.append(
        _directory_doc(
            "herb_employee_directory",
            "HERB employee directory",
            "Employee directory (employee_id, name):\n" + "\n".join(employee_lines),
            people,
            projects,
        )
    )
    docs.append(
        _directory_doc(
            "herb_customer_directory",
            "HERB customer directory",
            "Customer directory (id, name, company, role):\n" + "\n".join(str(line) for line in customer_lines),
            people,
            projects,
        )
    )
    for file in iter_product_files(layout, product):
        payload = _load_json(file)
        if not isinstance(payload, dict):
            continue
        docs.extend(flatten_product(payload, file.stem, people, projects, full=full))
    return docs


def _herb_intent(herb_type: str) -> Intent:
    if herb_type in {"person", "company", "pr", "url"}:
        return Intent.COMPLETENESS
    return Intent.BASIC


def _gold_text(ground_truth: object) -> str:
    if ground_truth is None:
        return ""
    if isinstance(ground_truth, list):
        return ", ".join(str(item) for item in ground_truth)
    return str(ground_truth)


def load_herb_questions(
    layout: HerbLayout,
    mode: str = "ans",
    product: str | None = None,
    limit: int | None = None,
) -> list[dict[str, object]]:
    if mode not in {"ans", "unans"}:
        raise ValueError(f"unknown HERB mode: {mode}")
    rows: list[dict[str, object]] = []
    for file in iter_product_files(layout, product):
        payload = _load_json(file)
        if not isinstance(payload, dict):
            continue
        if mode == "unans":
            questions = payload.get("unanswerable_questions") or []
            for index, question in enumerate(questions, start=1):
                rows.append(
                    {
                        "question_id": f"{HERB_QUESTION_PREFIX}_{file.stem}_unans_{index:04d}",
                        "question_type": Intent.INFO_NOT_FOUND.value,
                        "question": str(question),
                        "expected_doc_ids": [],
                        "gold_answer": "",
                        "answer_facts": [],
                        "herb_type": "unanswerable",
                        "ground_truth": [],
                        "product": file.stem,
                        "answerable": False,
                    }
                )
            continue
        questions = payload.get("answerable_questions") or []
        for index, raw in enumerate(questions, start=1):
            if not isinstance(raw, dict):
                continue
            herb_type = str(raw.get("type") or "content")
            citations = [str(item) for item in raw.get("citations") or []]
            ground_truth = raw.get("ground_truth")
            rows.append(
                {
                    "question_id": f"{HERB_QUESTION_PREFIX}_{file.stem}_ans_{index:04d}",
                        "question_type": _herb_intent(herb_type).value,
                    "question": str(raw.get("question") or ""),
                    "expected_doc_ids": citations,
                    "gold_answer": _gold_text(ground_truth),
                    "answer_facts": citations[:8],
                    "herb_type": herb_type,
                    "ground_truth": ground_truth if isinstance(ground_truth, list) else [ground_truth],
                    "product": file.stem,
                    "answerable": True,
                }
            )
    if limit is not None:
        rows = rows[:limit]
    return rows
