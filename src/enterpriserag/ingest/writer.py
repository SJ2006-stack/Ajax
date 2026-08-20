"""Layer 0 ingest: UNWIND MERGE through graph-node Bolt, one commit per batch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from enterpriserag.cypher import RelWrite, VertexWrite
from enterpriserag.graph_store import GraphStore
from enterpriserag.ids import IdAllocator
from enterpriserag.ingest import CorpusLayout, iter_json_files, resolve_corpus
from enterpriserag.ingest.extract import (
    ExtractedDoc,
    PersonSeed,
    ProjectSeed,
    chunk_text,
    extract_document,
    load_employees,
    load_gold_ids,
    load_projects,
    load_uuid_index,
)
from enterpriserag.ingest.herb import (
    flatten_herb,
    is_herb_corpus,
    load_herb_customers,
    load_herb_people,
    load_herb_projects,
    resolve_herb,
)
from enterpriserag.ingest.resolve import resolve_people
from enterpriserag.llm import LlmClient
from enterpriserag.schema import (
    KIND_CHUNK,
    KIND_DOCUMENT,
    KIND_FACT,
    KIND_PERSON,
    KIND_PROJECT,
    KIND_REL,
    REL_AUTHORED,
    REL_BELONGS_TO,
    REL_MENTIONED_IN,
    REL_PART_OF,
    REL_STATES,
    authority_for,
    extra_labels_for_source,
    load_authority_ranks,
)
from enterpriserag.stores import Embedder, HashEmbedder, LocalCatalog


@dataclass
class IngestStats:
    people: int = 0
    projects: int = 0
    documents: int = 0
    chunks: int = 0
    facts: int = 0
    relationships: int = 0


def _rel(allocator: IdAllocator, rel_type: str, src: int, dst: int, extra: str = "") -> RelWrite:
    rel_id = allocator.get_or_create(KIND_REL, f"{rel_type}:{src}:{dst}:{extra}")
    return RelWrite(source_vertex=src, destination_vertex=dst, relationship_vertex=rel_id)


class GraphWriter:
    def __init__(
        self,
        graph: GraphStore,
        catalog: LocalCatalog,
        allocator: IdAllocator,
        embedder: Embedder,
        ranks: dict[str, int],
    ) -> None:
        self.graph = graph
        self.catalog = catalog
        self.allocator = allocator
        self.embedder = embedder
        self.ranks = ranks
        self.stats = IngestStats()
        self._people_by_email: dict[str, int] = {}
        self._people_by_name: dict[str, int] = {}
        self._people_by_handle: dict[str, int] = {}
        self._projects_by_slug: dict[str, int] = {}
        self._projects_by_name: dict[str, int] = {}

    def seed_people(self, people: Sequence[PersonSeed], llm: LlmClient | None) -> None:
        resolved = resolve_people(list(people), llm=llm)
        writes: list[VertexWrite] = []
        for item in resolved:
            vertex = self.allocator.get_or_create(KIND_PERSON, item.canonical_key)
            writes.append(
                VertexWrite(
                    vertex=vertex,
                    labels=("Person",),
                    properties={
                        "name": item.seed.name,
                        "email": item.seed.email,
                        "handle": item.seed.handle,
                        "canonical": True,
                    },
                )
            )
            self._index_person(vertex, item.seed)
            for alias in item.aliases:
                self._index_person(vertex, alias)
        if writes:
            self.graph.upsert_vertices(writes)
        self.stats.people += len(writes)

    def seed_projects(self, projects: Sequence[ProjectSeed]) -> None:
        writes: list[VertexWrite] = []
        for project in projects:
            vertex = self.allocator.get_or_create(KIND_PROJECT, project.slug)
            writes.append(
                VertexWrite(
                    vertex=vertex,
                    labels=("Project",),
                    properties={"name": project.name, "slug": project.slug},
                )
            )
            self._projects_by_slug[project.slug] = vertex
            self._projects_by_name[project.name.lower()] = vertex
        if writes:
            self.graph.upsert_vertices(writes)
        self.stats.projects += len(writes)

    def _index_person(self, vertex: int, person: PersonSeed) -> None:
        if person.email:
            self._people_by_email[person.email.lower()] = vertex
        if person.name:
            self._people_by_name[person.name.lower()] = vertex
        if person.handle:
            self._people_by_handle[person.handle.lower()] = vertex

    def _person_vertex(self, email: str = "", name: str = "", handle: str = "") -> int | None:
        if email and email.lower() in self._people_by_email:
            return self._people_by_email[email.lower()]
        if name and name.lower() in self._people_by_name:
            return self._people_by_name[name.lower()]
        if handle and handle.lower() in self._people_by_handle:
            return self._people_by_handle[handle.lower()]
        return None

    def write_document(self, extracted: ExtractedDoc) -> None:
        vertex = self.allocator.get_or_create(KIND_DOCUMENT, extracted.source_id)
        authority = authority_for(extracted.source_type, self.ranks)
        labels = extracted.labels or extra_labels_for_source(extracted.source_type)
        self.graph.upsert_vertices(
            [
                VertexWrite(
                    vertex=vertex,
                    labels=labels,
                    properties={
                        "source_id": extracted.source_id,
                        "source_type": extracted.source_type,
                        "path": extracted.path,
                        "title": extracted.title[:500],
                        "timestamp": extracted.timestamp,
                        "authority": authority,
                    },
                )
            ]
        )
        self.catalog.upsert_document(
            vertex=vertex,
            source_id=extracted.source_id,
            source_type=extracted.source_type,
            path=extracted.path,
            title=extracted.title,
            body=extracted.body,
            timestamp=extracted.timestamp,
            authority=authority,
        )
        self.stats.documents += 1

        chunks = chunk_text(f"{extracted.title}\n\n{extracted.body}")
        vectors = self.embedder.embed(chunks)
        chunk_writes: list[VertexWrite] = []
        part_ofs: list[RelWrite] = []
        for ord_, (text, vector) in enumerate(zip(chunks, vectors, strict=True)):
            chunk_key = f"{extracted.source_id}:{ord_}"
            chunk_id = self.allocator.get_or_create(KIND_CHUNK, chunk_key)
            chunk_writes.append(
                VertexWrite(
                    vertex=chunk_id,
                    labels=("Chunk",),
                    properties={"ord": ord_, "chunk_key": chunk_key},
                )
            )
            part_ofs.append(_rel(self.allocator, REL_PART_OF, chunk_id, vertex, str(ord_)))
            self.catalog.upsert_chunk(chunk_id, vertex, extracted.source_id, ord_, text, vector)
            self.stats.chunks += 1
        if chunk_writes:
            self.graph.upsert_vertices(chunk_writes)
            self.graph.upsert_relationships(REL_PART_OF, part_ofs)
            self.stats.relationships += len(part_ofs)

        authored: list[RelWrite] = []
        for email in extracted.author_emails:
            person_id = self._person_vertex(email=email)
            if person_id is None:
                continue
            authored.append(_rel(self.allocator, REL_AUTHORED, person_id, vertex, email))
        for name in extracted.author_names:
            person_id = self._person_vertex(name=name, handle=name)
            if person_id is None:
                continue
            authored.append(_rel(self.allocator, REL_AUTHORED, person_id, vertex, name))
        if authored:
            self.graph.upsert_relationships(REL_AUTHORED, authored)
            self.stats.relationships += len(authored)

        mentioned: list[RelWrite] = []
        for mention in extracted.mentions:
            person_id = self._person_vertex(name=mention, handle=mention)
            if person_id is None:
                continue
            mentioned.append(_rel(self.allocator, REL_MENTIONED_IN, person_id, vertex, mention))
        if mentioned:
            self.graph.upsert_relationships(REL_MENTIONED_IN, mentioned)
            self.stats.relationships += len(mentioned)

        belongs: list[RelWrite] = []
        for slug in extracted.project_hits:
            project_id = self._projects_by_slug.get(slug)
            if project_id is None:
                continue
            belongs.append(_rel(self.allocator, REL_BELONGS_TO, vertex, project_id, slug))
        if belongs:
            self.graph.upsert_relationships(REL_BELONGS_TO, belongs)
            self.stats.relationships += len(belongs)

        if extracted.facts:
            fact_writes: list[VertexWrite] = []
            states: list[RelWrite] = []
            for topic, text in extracted.facts:
                fact_id = self.allocator.get_or_create(KIND_FACT, f"{extracted.source_id}:{topic}")
                fact_writes.append(
                    VertexWrite(
                        vertex=fact_id,
                        labels=("Fact",),
                        properties={"text": text[:500], "polarity": "true", "topic_key": topic},
                    )
                )
                rel = _rel(self.allocator, REL_STATES, vertex, fact_id, topic)
                rel.properties = {
                    "source": extracted.source_type,
                    "timestamp": extracted.timestamp,
                    "confidence": 0.7,
                    "authority": authority,
                }
                states.append(rel)
            self.graph.upsert_vertices(fact_writes)
            self.graph.upsert_relationships(REL_STATES, states)
            self.stats.facts += len(fact_writes)
            self.stats.relationships += len(states)


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _normalize_jsonl_doc(raw: dict[str, object]) -> dict[str, object]:
    doc = dict(raw)
    if "dataset_doc_uuid" not in doc:
        doc_id = doc.get("doc_id") or doc.get("id")
        if doc_id:
            doc["dataset_doc_uuid"] = str(doc_id)
    if "body" not in doc and "content" in doc:
        doc["body"] = doc["content"]
    if "title_field_name" not in doc:
        doc["title_field_name"] = "title"
    if "content_field_names" not in doc:
        doc["content_field_names"] = ["body"]
    return doc


def selected_documents_jsonl(
    path: Path,
    questions_path: Path,
    full: bool,
) -> list[tuple[str, dict[str, object]]]:
    gold = load_gold_ids(questions_path)
    selected: list[tuple[str, dict[str, object]]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                continue
            doc = _normalize_jsonl_doc(payload)
            source_id = str(doc.get("dataset_doc_uuid") or "")
            if not full and gold and source_id not in gold:
                continue
            source_type = str(doc.get("source_type") or "url")
            rel = f"{source_type}/{source_id}.json"
            selected.append((rel, doc))
    return selected


def selected_documents(
    layout: CorpusLayout,
    full: bool,
) -> list[tuple[str, dict[str, object]]]:
    jsonl = layout.root / "documents.jsonl"
    if jsonl.is_file():
        return selected_documents_jsonl(jsonl, layout.questions, full)
    uuid_index = load_uuid_index(layout.uuid_index)
    inverse = {rel: uuid for uuid, rel in uuid_index.items()}
    gold = load_gold_ids(layout.questions)
    selected: list[tuple[str, dict[str, object]]] = []
    neighbor_dirs: set[Path] = set()
    files = list(iter_json_files(layout.sources))
    for file in files:
        rel = str(file.relative_to(layout.sources))
        doc = _load_json(file)
        source_id = str(doc.get("dataset_doc_uuid") or inverse.get(rel) or file.stem)
        if not full and gold and source_id not in gold:
            continue
        selected.append((rel, doc))
        neighbor_dirs.add(file.parent)
    if not full and gold:
        known = {source_id for _, doc in selected for source_id in [str(doc.get("dataset_doc_uuid") or "")]}
        for directory in neighbor_dirs:
            for file in directory.glob("*.json"):
                rel = str(file.relative_to(layout.sources))
                doc = _load_json(file)
                source_id = str(doc.get("dataset_doc_uuid") or inverse.get(rel) or file.stem)
                if source_id in known:
                    continue
                selected.append((rel, doc))
                known.add(source_id)
    return selected


def ingest_corpus(
    corpus: Path,
    graph: GraphStore,
    catalog: LocalCatalog,
    allocator: IdAllocator,
    embedder: Embedder | None = None,
    llm: LlmClient | None = None,
    full: bool = False,
    authority_path: Path | None = None,
    product: str | None = None,
) -> IngestStats:
    ranks = load_authority_ranks(authority_path)
    writer = GraphWriter(
        graph=graph,
        catalog=catalog,
        allocator=allocator,
        embedder=embedder or HashEmbedder(),
        ranks=ranks,
    )
    if is_herb_corpus(corpus):
        layout = resolve_herb(corpus)
        people = load_herb_people(layout)
        customer_people, _ = load_herb_customers(layout)
        projects = load_herb_projects(layout, product=product)
        writer.seed_people(people + customer_people, llm=llm)
        writer.seed_projects(projects)
        docs = flatten_herb(layout, people + customer_people, projects, full=full, product=product)
        _write_documents(writer, docs)
        return writer.stats
    layout = resolve_corpus(corpus)
    people = load_employees(layout.employees)
    projects = load_projects(layout.projects)
    writer.seed_people(people, llm=llm)
    writer.seed_projects(projects)
    docs = selected_documents(layout, full=full)
    extracted_docs = [extract_document(doc, rel, projects, people) for rel, doc in docs]
    _write_documents(writer, extracted_docs)
    return writer.stats


def _write_documents(writer: GraphWriter, docs: Sequence[ExtractedDoc]) -> None:
    total = len(docs)
    print(f"ingest writing {total} documents", flush=True)
    writer.catalog.begin_bulk()
    try:
        for index, extracted in enumerate(docs, start=1):
            writer.write_document(extracted)
            if index == 1 or index % 200 == 0 or index == total:
                print(f"ingest documents {index}/{total}", flush=True)
    finally:
        writer.catalog.flush()
