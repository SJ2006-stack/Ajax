from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest

from enterpriserag.bench import (
    FIXTURE_CORPUS,
    FIXTURE_HERB,
    _benchmark_reranker_preference,
    _force_in_memory_graph,
    _select_herb_bench,
    cmd_bench_erb,
    cmd_bench_herb,
    export_erb_gold_docs,
    run_official_herb,
)
from enterpriserag.cli import _graph, build_parser
from enterpriserag.graph_store import MemoryGraph


def test_force_in_memory_graph_ignores_env_token() -> None:
    args = Namespace(token="from-HYDRA_AUTH_TOKEN", memory=False)
    _force_in_memory_graph(args)
    assert args.memory is True


def test_parser_token_from_env_does_not_set_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYDRA_AUTH_TOKEN", "secret-from-env")
    parser = build_parser()
    args = parser.parse_args(["bench", "erb", "--smoke"])
    assert args.token == "secret-from-env"
    assert args.memory is False


def test_benchmark_defaults_to_bge_when_installed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("enterpriserag.bench.bge_available", lambda: True)
    args = build_parser().parse_args(["bench", "erb", "--smoke"])

    assert _benchmark_reranker_preference(args) is True
    assert "reranker: BGE" in capsys.readouterr().out


def test_benchmark_reports_lexical_fallback_when_bge_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("enterpriserag.bench.bge_available", lambda: False)
    args = build_parser().parse_args(["bench", "herb", "--smoke"])

    assert _benchmark_reranker_preference(args) is False
    assert "reranker: lexical fallback" in capsys.readouterr().out


def test_benchmark_allows_explicit_lexical_reranking(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("enterpriserag.bench.bge_available", lambda: True)
    args = build_parser().parse_args(["bench", "erb", "--smoke", "--no-bge"])

    assert _benchmark_reranker_preference(args) is False
    assert "reranker: lexical (--no-bge)" in capsys.readouterr().out


def test_benchmark_ablation_defaults_to_combined_and_accepts_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENTERPRISERAG_ABLATION", raising=False)
    assert build_parser().parse_args(["bench", "erb", "--smoke"]).ablation == "combined"

    monkeypatch.setenv("ENTERPRISERAG_ABLATION", "fusion-only")
    assert build_parser().parse_args(["bench", "herb", "--smoke"]).ablation == "fusion-only"


def test_cmd_bench_erb_forces_memory_even_with_token(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, bool] = {}

    def fake_ingest(args, *rest) -> None:
        captured["memory"] = args.memory

    monkeypatch.setattr("enterpriserag.bench._ingest_and_eval", fake_ingest)
    monkeypatch.setattr("enterpriserag.bench.score_erb", lambda *a, **k: {"ok": True})
    monkeypatch.setattr("enterpriserag.bench.write_score_report", lambda *a, **k: None)
    monkeypatch.setattr("enterpriserag.bench.format_score_report", lambda report: "ok")

    parser = build_parser()
    args = parser.parse_args(["bench", "erb", "--smoke", "--token", "from-env"])
    assert args.memory is False
    assert cmd_bench_erb(args) == 0
    assert captured["memory"] is True


def test_cmd_bench_herb_forces_memory_even_with_token(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, bool] = {}

    def fake_open(args):
        captured["memory"] = args.memory
        raise RuntimeError("stop-before-hydra")

    monkeypatch.setattr("enterpriserag.bench._open_runtime", fake_open)

    parser = build_parser()
    args = parser.parse_args(["bench", "herb", "--smoke", "--token", "from-env"])
    assert args.memory is False
    with pytest.raises(RuntimeError, match="stop-before-hydra"):
        cmd_bench_herb(args)
    assert captured["memory"] is True


def test_parser_herb_product_actiongenie(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(["bench", "herb", "--product", "ActionGenie"])
    assert args.product == "ActionGenie"
    product, _smoke, _corpus = _select_herb_bench(args, root=tmp_path)
    assert product == "ActionGenie"


def test_select_herb_bench_smoke_is_opt_in(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(["bench", "herb", "--product", "ActionGenie"])
    product, smoke, corpus = _select_herb_bench(args, root=tmp_path)
    assert product == "ActionGenie"
    assert smoke is False
    assert corpus != FIXTURE_HERB


def test_select_herb_bench_explicit_smoke_uses_fixture(tmp_path: Path) -> None:
    products = tmp_path / "herb-data" / "products"
    products.mkdir(parents=True)
    (products / "ActionGenie.json").write_text("{}", encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(["bench", "herb", "--smoke"])
    product, smoke, corpus = _select_herb_bench(args, root=tmp_path)
    assert smoke is True
    assert product is None
    assert corpus == FIXTURE_HERB


def test_select_herb_bench_filters_full_corpus(tmp_path: Path) -> None:
    products = tmp_path / "herb-data" / "products"
    products.mkdir(parents=True)
    (products / "ActionGenie.json").write_text("{}", encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(["bench", "herb", "--product", "ActionGenie"])
    product, smoke, corpus = _select_herb_bench(args, root=tmp_path)
    assert product == "ActionGenie"
    assert smoke is False
    assert corpus == tmp_path / "herb-data"


def test_select_herb_bench_no_product_uses_full_set(tmp_path: Path) -> None:
    products = tmp_path / "herb-data" / "products"
    products.mkdir(parents=True)
    parser = build_parser()
    args = parser.parse_args(["bench", "herb"])
    product, smoke, corpus = _select_herb_bench(args, root=tmp_path)
    assert product is None
    assert smoke is False
    assert corpus == tmp_path / "herb-data"


def test_cmd_bench_herb_non_smoke_product_filters_ingest_eval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    products = tmp_path / "herb-data" / "products"
    products.mkdir(parents=True)
    (products / "ActionGenie.json").write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    class _Dummy:
        people = 0
        projects = 0
        documents = 0
        chunks = 0

        def close(self) -> None:
            return None

    def fake_open(args):
        captured["memory"] = args.memory
        dummy = _Dummy()
        return tmp_path, dummy, dummy, dummy, None, lambda _graph, _path: None

    def fake_ingest(**kwargs):
        captured["ingest_product"] = kwargs.get("product")
        return _Dummy()

    def fake_eval(**kwargs):
        captured["eval_product"] = kwargs.get("product")
        return []

    monkeypatch.setattr("enterpriserag.bench.bench_root", lambda: tmp_path)
    monkeypatch.setattr("enterpriserag.bench.setup_herb_repo", lambda root: tmp_path)
    monkeypatch.setattr("enterpriserag.bench._open_runtime", fake_open)
    monkeypatch.setattr("enterpriserag.bench.ingest_corpus", fake_ingest)
    monkeypatch.setattr("enterpriserag.bench.make_llm", lambda *_a, **_k: object())
    monkeypatch.setattr("enterpriserag.bench.run_eval", fake_eval)
    monkeypatch.setattr("enterpriserag.bench.score_herb_json", lambda *_a, **_k: {"ok": True})
    monkeypatch.setattr("enterpriserag.bench.write_score_report", lambda *_a, **_k: None)
    monkeypatch.setattr("enterpriserag.bench.format_score_report", lambda _report: "ok")

    parser = build_parser()
    args = parser.parse_args(["bench", "herb", "--product", "ActionGenie", "--mode", "ans"])
    args.data_dir = str(tmp_path)
    assert cmd_bench_herb(args) == 0
    assert captured["memory"] is True
    assert captured["ingest_product"] == "ActionGenie"
    assert captured["eval_product"] == "ActionGenie"


def test_cmd_bench_herb_non_smoke_all_products_does_not_unboundlocal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    products = tmp_path / "herb-data" / "products"
    products.mkdir(parents=True)
    (products / "ActionGenie.json").write_text("{}", encoding="utf-8")
    (products / "SearchForce.json").write_text("{}", encoding="utf-8")

    def fake_open(args):
        raise RuntimeError("stop-before-hydra")

    monkeypatch.setattr("enterpriserag.bench.bench_root", lambda: tmp_path)
    monkeypatch.setattr("enterpriserag.bench.setup_herb_repo", lambda root: tmp_path)
    monkeypatch.setattr("enterpriserag.bench._open_runtime", fake_open)

    parser = build_parser()
    args = parser.parse_args(["bench", "herb"])
    with pytest.raises(RuntimeError, match="stop-before-hydra"):
        cmd_bench_herb(args)
    assert "all 30 products" in capsys.readouterr().out


def test_cmd_bench_erb_default_uses_gold_corpus_not_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = tmp_path / "erb-data"
    data.mkdir()
    questions = data / "questions.jsonl"
    questions.write_text(
        json.dumps({"question_id": "qst_0001", "expected_doc_ids": ["dsid_a"], "gold_answer": "x"})
        + "\n",
        encoding="utf-8",
    )
    (data / "documents.jsonl").write_text(
        json.dumps({"doc_id": "dsid_a", "title": "t", "content": "c"}) + "\n",
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def fake_ingest(args, corpus, questions_path, out, *_rest) -> None:
        captured["corpus"] = corpus
        captured["questions"] = questions_path
        captured["out"] = out

    monkeypatch.setattr("enterpriserag.bench.bench_root", lambda: tmp_path)
    monkeypatch.setattr("enterpriserag.bench.export_erb_gold_docs", lambda root, limit=None: data / "documents.jsonl")
    monkeypatch.setattr("enterpriserag.bench.setup_erb_questions", lambda root: questions)
    monkeypatch.setattr("enterpriserag.bench._ingest_and_eval", fake_ingest)
    monkeypatch.setattr("enterpriserag.bench.score_erb", lambda *a, **k: {"ok": True})
    monkeypatch.setattr("enterpriserag.bench.write_score_report", lambda *a, **k: None)
    monkeypatch.setattr("enterpriserag.bench.format_score_report", lambda report: "ok")

    parser = build_parser()
    args = parser.parse_args(["bench", "erb"])
    args.data_dir = str(tmp_path)
    assert cmd_bench_erb(args) == 0
    assert captured["corpus"] == data
    assert captured["questions"] == questions
    assert captured["out"] == Path("erb-answers.jsonl")
    assert captured["corpus"] != FIXTURE_CORPUS


def test_cmd_bench_erb_download_failure_does_not_fall_back_to_smoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, bool] = {}

    def fake_ingest(*_a, **_k) -> None:
        captured["ingest"] = True

    monkeypatch.setattr("enterpriserag.bench.bench_root", lambda: tmp_path)
    monkeypatch.setattr(
        "enterpriserag.bench.export_erb_gold_docs",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no docs")),
    )
    monkeypatch.setattr("enterpriserag.bench._ingest_and_eval", fake_ingest)

    parser = build_parser()
    args = parser.parse_args(["bench", "erb"])
    args.data_dir = str(tmp_path)
    assert cmd_bench_erb(args) == 1
    assert "ingest" not in captured


def test_export_erb_gold_docs_github_without_datasets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = tmp_path / "erb-harness"
    harness.mkdir()
    row = {"question_id": "qst_1", "expected_doc_ids": ["dsid_aaa", "dsid_bbb"]}
    (harness / "questions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def fake_setup(root: Path) -> Path:
        dest = tmp_path / "erb-data" / "questions.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return harness / "questions.jsonl"

    def fake_fetch(rel: str) -> dict[str, object]:
        doc_id = "dsid_aaa" if rel.startswith("github/") else "dsid_bbb"
        return {
            "dataset_doc_uuid": doc_id,
            "title": rel,
            "body": "hello",
            "title_field_name": "title",
            "content_field_names": ["body"],
        }

    monkeypatch.setattr("enterpriserag.bench.setup_erb_questions", fake_setup)
    monkeypatch.setattr(
        "enterpriserag.bench.ensure_uuid_index",
        lambda root: {"dsid_aaa": "github/a.json", "dsid_bbb": "linear/b.json"},
    )
    monkeypatch.setattr("enterpriserag.bench.fetch_github_source_json", fake_fetch)

    out = export_erb_gold_docs(tmp_path)
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {item["doc_id"] for item in records} == {"dsid_aaa", "dsid_bbb"}
    assert all(item["source_type"] in {"github", "linear"} for item in records)


def test_cmd_bench_herb_missing_data_errors_instead_of_smoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, bool] = {}

    def fake_open(args):
        captured["opened"] = True
        raise RuntimeError("should-not-run")

    monkeypatch.setattr("enterpriserag.bench.bench_root", lambda: tmp_path)
    monkeypatch.setattr("enterpriserag.bench.setup_herb_repo", lambda root: tmp_path)
    monkeypatch.setattr("enterpriserag.bench._open_runtime", fake_open)

    parser = build_parser()
    args = parser.parse_args(["bench", "herb"])
    args.data_dir = str(tmp_path)
    assert cmd_bench_herb(args) == 1
    assert "opened" not in captured


def test_run_official_herb_uses_local_ollama_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = tmp_path / "code"
    code.mkdir()
    (code / "evaluate.py").write_text("print('ok')\n", encoding="utf-8")
    herb_json = tmp_path / "herb_ans.json"
    herb_json.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_call(command, env=None, cwd=None):
        captured["command"] = command
        captured["env"] = env
        return 0

    monkeypatch.setattr("enterpriserag.bench.herb_repo_dir", lambda: tmp_path)
    monkeypatch.setattr("enterpriserag.bench.subprocess.call", fake_call)
    assert run_official_herb(herb_json, model="qwen2.5:3b") == 0
    command = captured["command"]
    assert isinstance(command, list)
    assert command[1:3] == ["-m", "enterpriserag.herb_ollama_eval"]
    assert "--model" in command and "qwen2.5:3b" in command
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:11434/v1"
    assert env["OPENAI_API_KEY"] == "ollama"
    assert herb_json.with_suffix(herb_json.suffix + ".bak").exists()


def test_graph_memory_true_ignores_token(tmp_path: Path) -> None:
    graph, memory_path = _graph(
        "bolt://127.0.0.1:7687",
        "secret",
        "default",
        True,
        tmp_path,
        "causal",
        False,
    )
    try:
        assert isinstance(graph, MemoryGraph)
        assert memory_path == tmp_path / "memory_graph.json"
    finally:
        graph.close()
