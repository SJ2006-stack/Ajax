from __future__ import annotations

import json
from pathlib import Path

from enterpriserag.cli import FIXTURE_CORPUS
from enterpriserag.eval_run import write_herb_eval_json
from enterpriserag.graph_store import MemoryGraph
from enterpriserag.ids import IdAllocator
from enterpriserag.ingest import resolve_corpus
from enterpriserag.ingest.writer import ingest_corpus, selected_documents
from enterpriserag.pipeline import AnswerRow
from enterpriserag.score import format_score_report, score_erb, score_herb_json, write_score_report
from enterpriserag.stores import HashEmbedder, LocalCatalog


def test_score_erb_fixture_predictions(tmp_path: Path) -> None:
    answers = tmp_path / "answers.jsonl"
    answers.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "question_id": "qst_0001",
                        "answer": "max_file_size is 10 MiB and max_total_request_size is 50 MiB.",
                        "document_ids": ["dsid_upload"],
                        "latency_ms": 12.5,
                    }
                ),
                json.dumps(
                    {
                        "question_id": "qst_0004",
                        "answer": "I cannot find a reliable, verifiable answer to this query in the provided corpora.",
                        "document_ids": [],
                        "latency_ms": 7.5,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = score_erb(FIXTURE_CORPUS / "questions.jsonl", answers)
    by_id = {row.question_id: row for row in report.rows}
    assert by_id["qst_0001"].doc_recall == 1.0
    assert by_id["qst_0001"].overall == 1.0
    assert by_id["qst_0004"].overall == 1.0
    assert report.questions == 2
    assert report.mean_extra_docs == 0.0
    assert report.abstention_rate == 0.5
    assert report.mean_latency_ms == 10.0
    by_type = {category.question_type: category for category in report.categories}
    assert by_type["basic"].doc_recall == 1.0
    assert by_type["basic"].mean_latency_ms == 12.5
    assert by_type["info_not_found"].abstain_accuracy == 1.0
    assert by_type["info_not_found"].abstention_rate == 1.0

    score_path = tmp_path / "score.json"
    write_score_report(score_path, report)
    payload = json.loads(score_path.read_text(encoding="utf-8"))
    assert [category["question_type"] for category in payload["categories"]] == [
        "basic",
        "info_not_found",
    ]
    formatted = format_score_report(report)
    assert "by question type" in formatted
    assert "basic (1):" in formatted
    assert "info_not_found (1):" in formatted


def test_score_herb_unanswerable(tmp_path: Path) -> None:
    rows = [
        AnswerRow(
            question_id="herb_ActionGenie_unans_0001",
            answer="I cannot find a reliable, verifiable answer to this query in the provided corpora.",
            document_ids=[],
            confidence=0.0,
            abstained=True,
            intent="info_not_found",
        )
    ]
    questions = [
        {
            "question_id": "herb_ActionGenie_unans_0001",
            "question": "What is the cafeteria menu?",
            "answerable": False,
        }
    ]
    out = tmp_path / "herb_unans.json"
    write_herb_eval_json(out, rows, questions)
    report = score_herb_json(out)
    assert report.questions == 1
    assert report.overall == 1.0
    assert report.abstention_rate == 1.0
    assert report.mean_latency_ms == 0.0
    assert report.categories[0].question_type == "unanswerable"
    assert report.categories[0].abstain_accuracy == 1.0


def test_jsonl_corpus_ingest(tmp_path: Path) -> None:
    corpus = tmp_path / "erb"
    corpus.mkdir()
    (corpus / "questions.jsonl").write_text(
        json.dumps({"question_id": "qst_x", "expected_doc_ids": ["dsid_a"]}) + "\n",
        encoding="utf-8",
    )
    (corpus / "documents.jsonl").write_text(
        json.dumps(
            {
                "doc_id": "dsid_a",
                "source_type": "confluence",
                "title": "Limits",
                "content": "max_file_size is 10 MiB.",
            }
        )
        + "\n"
        + json.dumps(
            {
                "doc_id": "dsid_noise",
                "source_type": "slack",
                "title": "Noise",
                "content": "unrelated",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    layout = resolve_corpus(corpus)
    gold_only = selected_documents(layout, full=False)
    assert [doc["dataset_doc_uuid"] for _, doc in gold_only] == ["dsid_a"]
    stats = ingest_corpus(
        corpus=corpus,
        graph=MemoryGraph(),
        catalog=LocalCatalog.open(tmp_path / "catalog.sqlite"),
        allocator=IdAllocator.open(tmp_path / "ids.sqlite"),
        embedder=HashEmbedder(),
        full=False,
    )
    assert stats.documents == 1
