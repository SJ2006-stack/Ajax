from __future__ import annotations

import json
from pathlib import Path

from enterpriserag.cli import FIXTURE_HERB
from enterpriserag.eval_run import load_questions, run_eval
from enterpriserag.graph_store import MemoryGraph
from enterpriserag.ids import IdAllocator
from enterpriserag.ingest.herb import (
    flatten_herb,
    is_herb_corpus,
    load_herb_people,
    load_herb_projects,
    load_herb_questions,
    resolve_herb,
)
from enterpriserag.ingest.writer import ingest_corpus
from enterpriserag.plan import plan_query
from enterpriserag.schema import ABSTAIN_MESSAGE, Intent, extra_labels_for_source
from enterpriserag.stores import HashEmbedder, LocalCatalog


class _TestLlm:
    def complete(self, system: str, user: str) -> str:
        return ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return HashEmbedder().embed(texts)


def test_herb_layout_and_flatten() -> None:
    assert is_herb_corpus(FIXTURE_HERB)
    layout = resolve_herb(FIXTURE_HERB)
    people = load_herb_people(layout)
    projects = load_herb_projects(layout)
    assert {person.handle for person in people} == {"eid_aaa111", "eid_bbb222"}
    assert any(project.name == "ActionGenie" for project in projects)
    docs = flatten_herb(layout, people, projects, full=True)
    by_id = {doc.source_id: doc for doc in docs}
    assert by_id["ag_market_research"].source_type == "confluence"
    assert by_id["20260301-0-aaa11"].source_type == "slack"
    assert by_id["ag_planning_1"].source_type == "fireflies"
    assert by_id["github_com_salesforce_ActionGenie_pull_45"].source_type == "github"
    assert extra_labels_for_source("github") == ("Document", "Ticket")
    gold = flatten_herb(layout, people, projects, full=False)
    gold_ids = {doc.source_id for doc in gold}
    assert "ag_market_research" in gold_ids
    assert "herb_employee_directory" in gold_ids
    assert "www_ai-blog_com_actiongenie" not in gold_ids


def test_herb_questions_and_eid_slots() -> None:
    layout = resolve_herb(FIXTURE_HERB)
    answerable = load_herb_questions(layout, mode="ans")
    unanswerable = load_herb_questions(layout, mode="unans")
    assert answerable[0]["question_type"] == Intent.COMPLETENESS.value
    assert unanswerable[0]["question_type"] == Intent.INFO_NOT_FOUND.value
    loaded = load_questions(FIXTURE_HERB, mode="unans")
    assert loaded[0]["question_id"].endswith("unans_0001")
    plan = plan_query(
        "Find all PR links submitted by eid_aaa111 to resolve bugs reported by TechCorp",
        _TestLlm(),
    )
    assert any(slot.surface == "eid_aaa111" for slot in plan.entities)


def test_herb_fixture_pipeline(tmp_path: Path) -> None:
    graph = MemoryGraph()
    alloc = IdAllocator.open(tmp_path / "ids.sqlite")
    catalog = LocalCatalog.open(tmp_path / "catalog.sqlite")
    stats = ingest_corpus(
        corpus=FIXTURE_HERB,
        graph=graph,
        catalog=catalog,
        allocator=alloc,
        embedder=HashEmbedder(),
        full=True,
    )
    assert stats.documents >= 7
    assert graph.lookup_by_property("Person", "handle", "eid_aaa111")
    assert graph.lookup_by_property("Project", "name", "ActionGenie")
    herb_out = tmp_path / "herb.json"
    rows = run_eval(
        questions_path=FIXTURE_HERB,
        out_path=tmp_path / "answers.jsonl",
        graph=graph,
        catalog=catalog,
        llm=_TestLlm(),
        embedder=HashEmbedder(),
        mode="unans",
        herb_out=herb_out,
        workers=2,
    )
    assert rows[0].abstained
    assert rows[0].answer == ABSTAIN_MESSAGE
    payload = json.loads(herb_out.read_text(encoding="utf-8"))
    assert payload["question"]
    assert payload["answer"][0] == ABSTAIN_MESSAGE
