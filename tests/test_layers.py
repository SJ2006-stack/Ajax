from __future__ import annotations

import json
from pathlib import Path

from enterpriserag.cli import FIXTURE_CORPUS
from enterpriserag.cypher import merge_relationships_query, merge_vertices_query, ss_paths_query
from enterpriserag.eval_run import eval_worker_count, run_eval, stratified_questions
from enterpriserag.gate import confidence_score, should_abstain
from enterpriserag.generate import EvidenceSentence, synthesize
from enterpriserag.graph_store import DocHit, MemoryGraph, MemoryNode, MemoryRel
from enterpriserag.hydra_client import (
    is_routing_retry,
    path_vertex_ids,
    routing_uri,
    save_bookmark_payload,
    load_bookmark_payload,
)
from enterpriserag.ids import IdAllocator
from enterpriserag.ingest.extract import (
    PersonSeed,
    ProjectSeed,
    extract_document,
    extract_title_body,
    load_employees,
)
from enterpriserag.ingest.resolve import resolve_people
from enterpriserag.ingest.writer import ingest_corpus
from enterpriserag.llm import (
    CloudLlmError,
    GeminiLlm,
    OllamaLlm,
    gemini_model_list,
    make_llm,
)
from enterpriserag.plan import QueryPlan, heuristic_intent, plan_query
from enterpriserag.schema import (
    ABSTAIN_MESSAGE,
    Intent,
    authority_for,
    extra_labels_for_source,
    parse_intent,
)
from enterpriserag.stores import HashEmbedder, LocalCatalog


class _TestLlm:
    """Network-free stub for unit tests. Not a product fallback."""

    def complete(self, system: str, user: str) -> str:
        return ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return HashEmbedder().embed(texts)


def test_id_allocator_never_reuses(tmp_path: Path) -> None:
    alloc = IdAllocator.open(tmp_path / "ids.sqlite")
    first = alloc.get_or_create("person", "ava")
    second = alloc.get_or_create("person", "mateo")
    again = alloc.get_or_create("person", "ava")
    assert first == 1
    assert second == 2
    assert again == 1


def test_authority_and_labels() -> None:
    assert authority_for("jira") > authority_for("slack")
    assert extra_labels_for_source("slack") == ("Document", "Message")
    assert extra_labels_for_source("linear") == ("Document", "Ticket")
    assert parse_intent("conflicting_info") is Intent.CONFLICTING


def test_merge_cypher_is_id_only() -> None:
    query = merge_vertices_query(("Person",), ("name", "email"))
    assert "MERGE (n {id: row.vertex})" in query
    assert "SET n:Person" in query
    assert "name = row.name" in query
    rel = merge_relationships_query("STATES", ("source", "timestamp"))
    assert "MERGE (s)-[r:STATES {id: row.relationship_vertex}]->(d)" in rel
    assert "UNWIND $rows AS row" in rel
    paths = ss_paths_query("BELONGS_TO")
    assert "CALL algo.SSpaths" in paths
    assert "relTypes: ['BELONGS_TO']" in paths
    assert "YIELD path RETURN path" in paths


def test_routing_and_path_helpers(tmp_path: Path) -> None:
    assert routing_uri("bolt://127.0.0.1:7687", routed=True) == "neo4j://127.0.0.1:7687"
    assert routing_uri("bolt://127.0.0.1:7687", routed=False) == "bolt://127.0.0.1:7687"
    err = Exception("NotCellWriter cell-1")
    err.code = "Neo.ClientError.Cluster.NotALeader"  # type: ignore[attr-defined]
    assert is_routing_retry(err)
    assert path_vertex_ids({"nodes": [{"id": 1}, {"id": 7}]}) == [1, 7]
    path = tmp_path / "hydra_bookmarks.json"
    save_bookmark_payload(path, ["bm:1"], "causal")
    values, consistency = load_bookmark_payload(path)
    assert values == ["bm:1"]
    assert consistency == "causal"


def test_memory_expand_paths() -> None:
    graph = MemoryGraph()
    graph.nodes[1] = MemoryNode(
        labels={"Document"},
        properties={"source_id": "dsid_a", "title": "a", "source_type": "jira", "timestamp": 1, "authority": 80},
    )
    graph.nodes[2] = MemoryNode(labels={"Project"}, properties={"name": "Phoenix"})
    graph.nodes[3] = MemoryNode(
        labels={"Document"},
        properties={"source_id": "dsid_b", "title": "b", "source_type": "confluence", "timestamp": 2, "authority": 90},
    )
    graph.rels.append(MemoryRel("BELONGS_TO", 1, 2, 10, {}))
    graph.rels.append(MemoryRel("BELONGS_TO", 3, 2, 11, {}))
    hits = graph.expand_paths(1, "BELONGS_TO", max_len=2, direction="both")
    assert {hit.source_id for hit in hits} == {"dsid_b"}


def test_extract_title_body() -> None:
    title, body = extract_title_body(
        {
            "title_field_name": "title",
            "content_field_names": ["body"],
            "title": "Hello",
            "body": "World",
        }
    )
    assert title == "Hello"
    assert body == "World"


def test_extract_project_and_person() -> None:
    doc = {
        "dataset_doc_uuid": "dsid_x",
        "title_field_name": "title",
        "content_field_names": ["body"],
        "title": "Status",
        "body": "Ava Chen said Project Phoenix is delayed.",
        "author": "Ava Chen",
        "author_email": "ava.chen@redwoodinference.com",
    }
    extracted = extract_document(
        doc,
        "slack/eng/a.json",
        [ProjectSeed(name="Project Phoenix", slug="project-phoenix")],
        [PersonSeed(name="Ava Chen", email="ava.chen@redwoodinference.com", handle="ava.chen")],
    )
    assert extracted.source_type == "slack"
    assert "project-phoenix" in extracted.project_hits
    assert extracted.facts


def test_resolve_people_merges_email() -> None:
    people = [
        PersonSeed(name="Ava Chen", email="ava.chen@redwoodinference.com", handle="ava"),
        PersonSeed(name="A. Chen", email="ava.chen@redwoodinference.com", handle="ava.chen"),
    ]
    resolved = resolve_people(people)
    assert len(resolved) == 1
    assert resolved[0].aliases


def test_heuristic_intents() -> None:
    assert heuristic_intent("List every Project Phoenix ticket") is Intent.COMPLETENESS
    assert heuristic_intent("Is Phoenix delayed or is it on track?") is Intent.CONFLICTING
    assert heuristic_intent("What is the cafeteria menu") is Intent.INFO_NOT_FOUND
    plan = plan_query("What are upload limits?", _TestLlm(), question_type="basic")
    assert plan.intent is Intent.BASIC
    assert plan.keywords


def test_gemini_model_list() -> None:
    models = gemini_model_list("gemma-4-31b-it")
    assert models[0] == "gemma-4-31b-it"
    assert models[1] == "gemma-4-26b-a4b-it"


def test_make_llm_uses_local_ollama_without_gemini_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setattr("enterpriserag.llm.OpenAI", lambda **_kwargs: object())
    llm = make_llm()
    assert isinstance(llm, OllamaLlm)
    assert llm.model == "qwen2.5:3b"


def test_ollama_client_uses_local_api_and_long_timeout(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("enterpriserag.llm.OpenAI", FakeOpenAI)
    monkeypatch.setattr("enterpriserag.llm.OLLAMA_TIMEOUT_S", 300.0)
    monkeypatch.setattr("enterpriserag.llm.OLLAMA_MAX_RETRIES", 0)
    OllamaLlm()
    assert captured["base_url"] == "http://127.0.0.1:11434/v1"
    assert captured["api_key"] == "ollama"
    assert captured["timeout"] == 300.0
    assert captured["max_retries"] == 0


def test_gemini_client_disables_sdk_retries(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("enterpriserag.llm.OpenAI", FakeOpenAI)
    monkeypatch.setattr("enterpriserag.llm.GEMINI_TIMEOUT_S", 20.0)
    monkeypatch.setattr("enterpriserag.llm.GEMINI_MAX_RETRIES", 0)
    GeminiLlm(api_key="test-key")
    assert captured["max_retries"] == 0
    assert captured["timeout"] == 20.0


def test_eval_worker_count_defaults(monkeypatch) -> None:
    monkeypatch.delenv("ENTERPRISERAG_WORKERS", raising=False)
    assert eval_worker_count(None) == 1
    assert eval_worker_count(1) == 1
    monkeypatch.setenv("ENTERPRISERAG_WORKERS", "4")
    assert eval_worker_count(None) == 4


def test_stratified_questions_selects_same_count_per_category() -> None:
    questions = [
        {"question_id": "b1", "question_type": "basic"},
        {"question_id": "b2", "question_type": "basic"},
        {"question_id": "c1", "question_type": "completeness"},
        {"question_id": "c2", "question_type": "completeness"},
    ]

    selected = stratified_questions(questions, 1)

    assert [item["question_id"] for item in selected] == ["b1", "c1"]


def test_synthesize_falls_back_when_gemini_fails() -> None:
    class Boom:
        def complete(self, system: str, user: str) -> str:
            raise CloudLlmError("down")

        def embed(self, texts: list[str]) -> list[list[float]]:
            return HashEmbedder().embed(texts)

    text = synthesize(
        Boom(),
        "What is the upload limit?",
        [EvidenceSentence(text="Upload limits are 10 MiB per file.", source_id="dsid_upload")],
    )
    assert "10 MiB" in text
    assert "dsid_upload" in text


def test_gate_abstains_for_info_not_found() -> None:
    plan = QueryPlan(intent=Intent.INFO_NOT_FOUND, question="menu?")
    assert should_abstain(plan, 0.99)
    docs = [
        DocHit(
            vertex=1,
            source_id="dsid_upload",
            title="limits",
            source_type="confluence",
            timestamp=1,
            authority=90,
            text="10 MiB per file 50 MiB total",
            score=0.9,
        )
    ]
    score = confidence_score("10 MiB per file and 50 MiB total", docs, 1, [])
    assert score >= 0.75


def test_fixture_pipeline(tmp_path: Path) -> None:
    graph = MemoryGraph()
    alloc = IdAllocator.open(tmp_path / "ids.sqlite")
    catalog = LocalCatalog.open(tmp_path / "catalog.sqlite")
    stats = ingest_corpus(
        corpus=FIXTURE_CORPUS,
        graph=graph,
        catalog=catalog,
        allocator=alloc,
        embedder=HashEmbedder(),
        full=True,
    )
    assert stats.documents == 5
    assert stats.people == 2
    authored = graph.authored_docs(graph.lookup_by_property("Person", "name", "Ava Chen")[0])
    assert authored
    project_id = graph.lookup_by_property("Project", "name", "Project Phoenix")[0]
    assert graph.project_docs(project_id)
    rows = run_eval(
        questions_path=FIXTURE_CORPUS / "questions.jsonl",
        out_path=tmp_path / "answers.jsonl",
        graph=graph,
        catalog=catalog,
        llm=_TestLlm(),
        embedder=HashEmbedder(),
        workers=2,
    )
    by_id = {row.question_id: row for row in rows}
    assert by_id["qst_0001"].document_ids
    assert "dsid_upload" in by_id["qst_0001"].document_ids
    assert not by_id["qst_0001"].abstained
    assert by_id["qst_0004"].abstained
    assert by_id["qst_0004"].answer == ABSTAIN_MESSAGE
    assert by_id["qst_0004"].document_ids == []
    payload = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert payload[0]["question_id"] == "qst_0001"
    assert "document_ids" in payload[0]
    employees = load_employees(FIXTURE_CORPUS / "generated_data" / "employee_directory.yaml")
    assert employees[0].email.endswith("@redwoodinference.com")
