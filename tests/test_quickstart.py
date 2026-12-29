from __future__ import annotations

from pathlib import Path

import pytest

from enterpriserag.bench import cmd_bench_quickstart
from enterpriserag.cli import build_parser
from enterpriserag.llm import ExtractiveLlm, OllamaLlm, make_llm
from enterpriserag.score import score_erb


def test_make_llm_extractive_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTERPRISERAG_LLM", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    llm = make_llm("extractive")
    assert isinstance(llm, ExtractiveLlm)
    assert llm.complete("sys", "user") == ""
    assert isinstance(make_llm("offline"), ExtractiveLlm)
    monkeypatch.setenv("ENTERPRISERAG_LLM", "extractive")
    assert isinstance(make_llm(), ExtractiveLlm)


def test_make_llm_default_stays_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTERPRISERAG_LLM", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setattr("enterpriserag.llm.OpenAI", lambda **_kwargs: object())
    llm = make_llm()
    assert isinstance(llm, OllamaLlm)


def test_parser_quickstart_and_no_record() -> None:
    parser = build_parser()
    quickstart = parser.parse_args(["bench", "quickstart"])
    assert quickstart.bench_command == "quickstart"
    assert quickstart.no_record is True
    erb = parser.parse_args(["bench", "erb", "--smoke", "--model", "extractive", "--no-record"])
    assert erb.model == "extractive"
    assert erb.no_record is True
    herb = parser.parse_args(["bench", "herb", "--smoke", "--no-record"])
    assert herb.no_record is True
    score = parser.parse_args(["bench", "score", "answers.jsonl", "--no-record"])
    assert score.no_record is True


def test_quickstart_runs_fixture_and_does_not_touch_committed_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "benchmark-runs.jsonl"
    report_path = tmp_path / "benchmark.md"
    committed_log = Path("benchmark-runs.jsonl")
    committed_report = Path("benchmark.md")
    before_log = committed_log.read_text(encoding="utf-8")
    before_report = committed_report.read_text(encoding="utf-8")
    monkeypatch.setenv("ENTERPRISERAG_RUNLOG", str(log_path))
    monkeypatch.setenv("ENTERPRISERAG_BENCH_REPORT", str(report_path))
    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "quickstart",
            "--data-dir",
            str(tmp_path / "data"),
            "--out",
            str(tmp_path / "answers.jsonl"),
        ]
    )
    assert cmd_bench_quickstart(args) == 0
    output = capsys.readouterr().out
    assert "extractive" in output
    assert "enterpriserag-bench:" in output
    assert "overall" in output
    assert "run log: skipped (--no-record)" in output
    answers = tmp_path / "answers.jsonl"
    score_path = Path(str(answers) + ".score.json")
    assert answers.exists()
    assert score_path.exists()
    report = score_erb(Path("src/enterpriserag/fixtures/corpus/questions.jsonl"), answers)
    assert report.questions == 4
    assert 0.0 <= report.overall <= 1.0
    assert not log_path.exists()
    assert committed_log.read_text(encoding="utf-8") == before_log
    assert committed_report.read_text(encoding="utf-8") == before_report
