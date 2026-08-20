from __future__ import annotations

import json
from pathlib import Path

from enterpriserag.cli import build_parser
from enterpriserag.runlog import (
    append_run,
    build_run,
    comparison_key,
    format_history_markdown,
    format_history_table,
    load_runs,
    record_run,
    record_score_file,
    run_slice,
    write_history_markdown,
)
from enterpriserag.score import QuestionScore, ScoreReport, load_score_report


def _report() -> ScoreReport:
    rows = [
        QuestionScore("qst_0001", "basic", 1.0, 1.0, 0, 1.0, False, 1.0, 10.0),
        QuestionScore("qst_0002", "completeness", 1.0, 0.5, 2, 0.0, False, 0.0, 20.0),
    ]
    return ScoreReport(
        benchmark="enterpriserag-bench",
        questions=2,
        overall=0.5,
        doc_recall=1.0,
        doc_precision=0.75,
        fact_completeness=0.5,
        abstain_accuracy=None,
        mean_extra_docs=1.0,
        abstention_rate=0.0,
        mean_latency_ms=15.0,
        categories=[],
        rows=rows,
    )


def test_record_run_appends_jsonl_and_rewrites_markdown(tmp_path: Path) -> None:
    log_path = tmp_path / "benchmark-runs.jsonl"
    report_path = tmp_path / "benchmark.md"
    report_path.write_text("# title\n\nintro\n", encoding="utf-8")
    recorded = record_run(
        _report(),
        flags={"command": "erb", "smoke": True, "note": "first smoke"},
        answers=tmp_path / "erb-smoke-answers.jsonl",
        score_path=tmp_path / "erb-smoke-answers.jsonl.score.json",
        ingest={"people": 2, "documents": 5},
        elapsed_s=12.5,
        log_path=log_path,
        report_path=report_path,
    )
    assert recorded is not None
    assert recorded["smoke"] is True
    assert recorded["metrics"]["overall"] == 0.5
    assert recorded["ingest"]["people"] == 2
    runs = load_runs(log_path)
    assert len(runs) == 1
    text = report_path.read_text(encoding="utf-8")
    assert "<!-- run-history:start -->" in text
    assert "first smoke" in text
    assert "0.500" in text
    assert "# title" in text


def test_delta_vs_previous_matching_slice(tmp_path: Path) -> None:
    log_path = tmp_path / "runs.jsonl"
    first = build_run(_report(), flags={"command": "erb", "smoke": True})
    improved = _report()
    improved.overall = 0.75
    second = build_run(improved, flags={"command": "erb", "smoke": True})
    append_run(first, log_path=log_path, update_report=False)
    append_run(second, log_path=log_path, update_report=False)
    md = format_history_markdown(load_runs(log_path))
    assert "+0.250" in md
    table = format_history_table(load_runs(log_path))
    assert "+0.250" in table
    assert comparison_key(first) == comparison_key(second)
    assert run_slice(first) == "smoke"


def test_record_run_skips_non_score_report() -> None:
    assert record_run({"ok": True}) is None


def test_load_score_report_legacy_shape(tmp_path: Path) -> None:
    path = tmp_path / "old.score.json"
    path.write_text(
        json.dumps(
            {
                "benchmark": "enterpriserag-bench",
                "questions": 1,
                "overall": 1.0,
                "doc_recall": 1.0,
                "doc_precision": 1.0,
                "fact_completeness": 1.0,
                "abstain_accuracy": None,
                "rows": [
                    {
                        "question_id": "qst_0001",
                        "question_type": "basic",
                        "doc_recall": 1.0,
                        "doc_precision": 1.0,
                        "extra_docs": 0,
                        "fact_completeness": 1.0,
                        "abstained": False,
                        "overall": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = load_score_report(path)
    assert report.questions == 1
    assert report.mean_extra_docs == 0.0
    assert report.categories[0].question_type == "basic"


def test_record_score_file_and_history_command(tmp_path: Path, monkeypatch) -> None:
    score = tmp_path / "answers.jsonl.score.json"
    score.write_text(
        json.dumps(
            {
                "benchmark": "enterpriserag-bench",
                "questions": 1,
                "overall": 0.625,
                "doc_recall": 1.0,
                "doc_precision": 0.775,
                "fact_completeness": 0.625,
                "abstain_accuracy": 1.0,
                "rows": [
                    {
                        "question_id": "qst_0001",
                        "question_type": "basic",
                        "doc_recall": 1.0,
                        "doc_precision": 1.0,
                        "extra_docs": 0,
                        "fact_completeness": 1.0,
                        "abstained": False,
                        "overall": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    log_path = tmp_path / "benchmark-runs.jsonl"
    report_path = tmp_path / "benchmark.md"
    monkeypatch.setenv("ENTERPRISERAG_RUNLOG", str(log_path))
    monkeypatch.setenv("ENTERPRISERAG_BENCH_REPORT", str(report_path))
    record_score_file(score, flags={"command": "erb", "smoke": True, "note": "seed"}, update_report=False)
    parser = build_parser()
    args = parser.parse_args(["bench", "history", "--no-write"])
    assert args.write is False
    from enterpriserag.bench import cmd_bench_history

    assert cmd_bench_history(args) == 0
    assert log_path.exists()
    assert not report_path.exists()
    args_write = parser.parse_args(["bench", "history"])
    assert args_write.write is True
    assert cmd_bench_history(args_write) == 0
    assert "Run history" in report_path.read_text(encoding="utf-8")


def test_parser_record_and_note() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["bench", "record", "answers.jsonl.score.json", "--smoke", "--note", "baseline"]
    )
    assert args.score == "answers.jsonl.score.json"
    assert args.smoke is True
    assert args.note == "baseline"
    erb = parser.parse_args(["bench", "erb", "--smoke", "--note", "try bge later"])
    assert erb.note == "try bge later"
    assert erb.model == "qwen2.5:3b"
    herb = parser.parse_args(["bench", "herb", "--product", "ActionGenie", "--model", "qwen2.5:3b"])
    assert herb.model == "qwen2.5:3b"
    official = parser.parse_args(["bench", "herb", "--official"])
    assert official.official is True


def test_write_history_replaces_markers(tmp_path: Path) -> None:
    report = tmp_path / "benchmark.md"
    report.write_text(
        "# keep me\n\n<!-- run-history:start -->\nPLACEHOLDER_OLD_HISTORY\n<!-- run-history:end -->\n\n# after\n",
        encoding="utf-8",
    )
    log_path = tmp_path / "runs.jsonl"
    append_run(build_run(_report(), flags={"command": "erb", "smoke": True}), log_path=log_path, update_report=False)
    write_history_markdown(report, log_path=log_path)
    text = report.read_text(encoding="utf-8")
    assert "# keep me" in text
    assert "# after" in text
    assert "PLACEHOLDER_OLD_HISTORY" not in text
    assert text.count("<!-- run-history:start -->") == 1
