"""Append-only log of every benchmark run, and the living table in benchmark.md."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from enterpriserag.score import ScoreReport, load_score_report, score_report_payload

HISTORY_START = "<!-- run-history:start -->"
HISTORY_END = "<!-- run-history:end -->"


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_runlog_path() -> Path:
    raw = os.environ.get("ENTERPRISERAG_RUNLOG", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return package_root() / "benchmark-runs.jsonl"


def default_report_path() -> Path:
    raw = os.environ.get("ENTERPRISERAG_BENCH_REPORT", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return package_root() / "benchmark.md"


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(package_root()),
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip() or None
    except Exception:
        return None


def _model_name() -> str:
    return (
        os.environ.get("OLLAMA_MODEL", "").strip()
        or os.environ.get("ENTERPRISERAG_MODEL", "").strip()
        or "qwen2.5:3b"
    )


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(parts: list[str | None]) -> str:
    tokens = [token for token in parts if token]
    return "-".join(tokens) if tokens else "run"


def comparison_key(record: Mapping[str, Any]) -> tuple[object, ...]:
    return (
        record.get("benchmark"),
        record.get("command"),
        bool(record.get("smoke")),
        record.get("product") or "",
        record.get("mode") or "",
        record.get("limit"),
        record.get("sample_per_category"),
        bool(record.get("full")),
        bool(record.get("bge")),
        record.get("ablation") or "combined",
    )


def run_slice(record: Mapping[str, Any]) -> str:
    command = str(record.get("command") or "")
    if command == "score":
        answers = Path(str(record.get("answers") or "")).name or "answers"
        return f"score {answers}"
    bits: list[str] = []
    if record.get("smoke"):
        bits.append("smoke")
    elif record.get("product"):
        bits.append(str(record["product"]))
    else:
        bits.append("full")
    mode = record.get("mode")
    if command == "herb" and mode:
        bits.append(str(mode))
    if record.get("limit") is not None:
        bits.append(f"limit={record['limit']}")
    if record.get("sample_per_category") is not None:
        bits.append(f"sample/category={record['sample_per_category']}")
    if record.get("bge"):
        bits.append("bge")
    if record.get("ablation"):
        bits.append(f"ablation={record['ablation']}")
    if command == "erb" and record.get("full"):
        bits.append("ingest-all-local")
    if record.get("official"):
        bits.append("official")
    return " ".join(bits) or "default"


def format_cli(record: Mapping[str, Any]) -> str:
    command = str(record.get("command") or "erb")
    if command == "score":
        answers = record.get("answers") or "answers.jsonl"
        bench = "herb" if record.get("benchmark") == "herb" else "erb"
        return f"python3 -m enterpriserag bench score {answers} --benchmark {bench}"
    parts = ["python3 -m enterpriserag bench", command]
    if record.get("smoke"):
        parts.append("--smoke")
    product = record.get("product")
    if product:
        parts.append(f"--product {product}")
    mode = record.get("mode")
    if command == "herb" and mode and mode != "both":
        parts.append(f"--mode {mode}")
    if record.get("limit") is not None:
        parts.append(f"--limit {record['limit']}")
    if record.get("sample_per_category") is not None:
        parts.append(f"--sample-per-category {record['sample_per_category']}")
    if record.get("full"):
        parts.append("--full")
    if record.get("bge"):
        parts.append("--bge")
    if record.get("ablation"):
        parts.append(f"--ablation {record['ablation']}")
    if record.get("official"):
        parts.append("--official")
    if record.get("skip_ingest"):
        parts.append("--skip-ingest")
    note = record.get("note")
    if note:
        parts.append(f"--note {json.dumps(str(note))}")
    return " ".join(parts)


def flags_from_args(args: object) -> dict[str, Any]:
    note = getattr(args, "note", "") or os.environ.get("ENTERPRISERAG_BENCH_NOTE", "").strip()
    return {
        "command": getattr(args, "bench_command", "") or "",
        "smoke": bool(getattr(args, "smoke", False)),
        "product": getattr(args, "product", "") or None,
        "mode": getattr(args, "mode", None) or None,
        "limit": getattr(args, "limit", None),
        "sample_per_category": getattr(args, "sample_per_category", None),
        "full": bool(getattr(args, "full", False)),
        "bge": bool(getattr(args, "bge", False)),
        "ablation": getattr(args, "ablation", None) or None,
        "official": bool(getattr(args, "official", False)),
        "skip_ingest": bool(getattr(args, "skip_ingest", False)),
        "note": note or None,
        "model": getattr(args, "model", None) or os.environ.get("OLLAMA_MODEL") or None,
    }


def load_runs(path: Path | None = None) -> list[dict[str, Any]]:
    log_path = path or default_runlog_path()
    if not log_path.exists():
        return []
    runs: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            runs.append(payload)
    return runs


def _metrics_block(report: ScoreReport) -> dict[str, Any]:
    payload = score_report_payload(report)
    return {
        "questions": payload["questions"],
        "overall": payload["overall"],
        "doc_recall": payload["doc_recall"],
        "doc_precision": payload["doc_precision"],
        "fact_completeness": payload["fact_completeness"],
        "abstain_accuracy": payload["abstain_accuracy"],
        "mean_extra_docs": payload["mean_extra_docs"],
        "abstention_rate": payload["abstention_rate"],
        "mean_latency_ms": payload["mean_latency_ms"],
        "categories": payload["categories"],
        "rows": payload["rows"],
    }


def build_run(
    report: ScoreReport,
    *,
    flags: Mapping[str, Any] | None = None,
    answers: Path | str | None = None,
    score_path: Path | str | None = None,
    herb_out: Path | str | None = None,
    ingest: Mapping[str, Any] | None = None,
    elapsed_s: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    meta = dict(flags or {})
    recorded_at = _now()
    command = str(meta.get("command") or "score")
    run_id = _slug(
        [
            recorded_at.replace(":", "").replace("-", ""),
            command,
            "smoke" if meta.get("smoke") else None,
            str(meta.get("product") or "") or None,
            str(meta.get("mode") or "") or None,
        ]
    )
    record: dict[str, Any] = {
        "id": run_id,
        "recorded_at": recorded_at,
        "benchmark": report.benchmark,
        "command": command,
        "smoke": bool(meta.get("smoke")),
        "product": meta.get("product"),
        "mode": meta.get("mode"),
        "limit": meta.get("limit"),
        "sample_per_category": meta.get("sample_per_category"),
        "full": bool(meta.get("full")),
        "bge": bool(meta.get("bge")),
        "ablation": meta.get("ablation"),
        "official": bool(meta.get("official")),
        "skip_ingest": bool(meta.get("skip_ingest")),
        "note": meta.get("note"),
        "model": meta.get("model") or _model_name(),
        "git": _git_sha(),
        "elapsed_s": elapsed_s,
        "ingest": dict(ingest) if ingest else None,
        "answers": str(answers) if answers else None,
        "score_file": str(score_path) if score_path else None,
        "herb_out": str(herb_out) if herb_out else None,
        "cli": "",
        "metrics": _metrics_block(report),
    }
    if extra:
        record.update(extra)
    record["cli"] = format_cli(record)
    return record


def append_run(
    record: Mapping[str, Any],
    *,
    log_path: Path | None = None,
    report_path: Path | None = None,
    update_report: bool = True,
) -> dict[str, Any]:
    path = log_path or default_runlog_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    if update_report:
        write_history_markdown(report_path or default_report_path(), log_path=path)
    return dict(record)


def record_run(
    report: object,
    *,
    flags: Mapping[str, Any] | None = None,
    answers: Path | str | None = None,
    score_path: Path | str | None = None,
    herb_out: Path | str | None = None,
    ingest: Mapping[str, Any] | None = None,
    elapsed_s: float | None = None,
    extra: Mapping[str, Any] | None = None,
    log_path: Path | None = None,
    report_path: Path | None = None,
    update_report: bool = True,
) -> dict[str, Any] | None:
    if not isinstance(report, ScoreReport):
        return None
    record = build_run(
        report,
        flags=flags,
        answers=answers,
        score_path=score_path,
        herb_out=herb_out,
        ingest=ingest,
        elapsed_s=elapsed_s,
        extra=extra,
    )
    return append_run(record, log_path=log_path, report_path=report_path, update_report=update_report)


def record_score_file(
    score_path: Path,
    *,
    flags: Mapping[str, Any] | None = None,
    answers: Path | str | None = None,
    log_path: Path | None = None,
    report_path: Path | None = None,
    update_report: bool = True,
) -> dict[str, Any]:
    report = load_score_report(score_path)
    record = build_run(report, flags=flags, answers=answers, score_path=score_path)
    return append_run(record, log_path=log_path, report_path=report_path, update_report=update_report)


def _fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _delta(current: float | None, previous: float | None) -> str:
    if current is None or previous is None:
        return ""
    change = current - previous
    if abs(change) < 1e-9:
        return "0"
    sign = "+" if change > 0 else ""
    return f"{sign}{change:.3f}"


def format_history_markdown(runs: list[Mapping[str, Any]]) -> str:
    lines = [
        "## Run history",
        "",
        "Auto-generated from `benchmark-runs.jsonl` every time `bench erb`, `bench herb`,",
        "`bench score`, or `bench record` finishes. Newest last. Edit notes via `--note`,",
        "not this table.",
        "",
        "| # | When (UTC) | Track | Slice | Q | Overall | Δ overall | Facts | Recall | Prec | Abstain | Extra | Latency | Model |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    previous: dict[tuple[object, ...], Mapping[str, Any]] = {}
    for index, record in enumerate(runs, start=1):
        metrics = record.get("metrics") or {}
        key = comparison_key(record)
        prior = previous.get(key)
        prior_overall = (prior.get("metrics") or {}).get("overall") if prior else None
        track = "ERB" if record.get("benchmark") != "herb" else "HERB"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    str(record.get("recorded_at") or ""),
                    track,
                    run_slice(record),
                    _fmt(metrics.get("questions"), 0),
                    _fmt(metrics.get("overall")),
                    _delta(metrics.get("overall"), prior_overall) or "—",
                    _fmt(metrics.get("fact_completeness")),
                    _fmt(metrics.get("doc_recall")),
                    _fmt(metrics.get("doc_precision")),
                    _fmt(metrics.get("abstain_accuracy")),
                    _fmt(metrics.get("mean_extra_docs")),
                    _fmt(metrics.get("mean_latency_ms"), 1),
                    str(record.get("model") or "—"),
                ]
            )
            + " |"
        )
        previous[key] = record
    lines.extend(["", "### Run details", ""])
    for index, record in enumerate(runs, start=1):
        metrics = record.get("metrics") or {}
        lines.append(f"#### {index}. `{record.get('id')}`")
        lines.append("")
        lines.append(f"- CLI: `{format_cli(record)}`")
        if record.get("note"):
            lines.append(f"- Note: {record['note']}")
        if record.get("git"):
            lines.append(f"- Git: `{record['git']}`")
        if record.get("elapsed_s") is not None:
            lines.append(f"- Wall time: {float(record['elapsed_s']):.1f}s")
        ingest = record.get("ingest") or {}
        if ingest:
            lines.append(
                "- Ingest: "
                + ", ".join(f"{key}={ingest[key]}" for key in ingest if ingest[key] is not None)
            )
        if record.get("score_file"):
            lines.append(f"- Score file: `{record['score_file']}`")
        categories = metrics.get("categories") or []
        if categories:
            lines.append("")
            lines.append("| Type | Q | Overall | Facts | Recall | Prec | Extra | Abstain |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for category in categories:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            str(category.get("question_type") or ""),
                            _fmt(category.get("questions"), 0),
                            _fmt(category.get("overall")),
                            _fmt(category.get("fact_completeness")),
                            _fmt(category.get("doc_recall")),
                            _fmt(category.get("doc_precision")),
                            _fmt(category.get("mean_extra_docs")),
                            _fmt(category.get("abstention_rate")),
                        ]
                    )
                    + " |"
                )
        rows = metrics.get("rows") or []
        if 0 < len(rows) <= 20:
            lines.append("")
            lines.append("| ID | Type | Overall | Facts | Recall | Prec | Extra | Abstained | Latency ms |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
            for row in rows:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            str(row.get("question_id") or ""),
                            str(row.get("question_type") or ""),
                            _fmt(row.get("overall")),
                            _fmt(row.get("fact_completeness")),
                            _fmt(row.get("doc_recall")),
                            _fmt(row.get("doc_precision")),
                            _fmt(row.get("extra_docs"), 0),
                            "yes" if row.get("abstained") else "no",
                            _fmt(row.get("latency_ms"), 1),
                        ]
                    )
                    + " |"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_history_markdown(report_path: Path, *, log_path: Path | None = None) -> Path:
    body = format_history_markdown(load_runs(log_path))
    block = f"{HISTORY_START}\n\n{body}\n{HISTORY_END}\n"
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8")
        start = text.find(HISTORY_START)
        end = text.find(HISTORY_END)
        if start != -1 and end != -1 and end > start:
            text = text[:start] + block + text[end + len(HISTORY_END) :].lstrip("\n")
        else:
            text = text.rstrip() + "\n\n" + block
    else:
        text = "# enterpriserag benchmark report\n\n" + block
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return report_path


def format_history_table(runs: list[Mapping[str, Any]]) -> str:
    if not runs:
        return "no recorded runs yet (run `bench erb` / `bench herb`, or `bench record <score.json>`)"
    lines = [
        f"{len(runs)} recorded run(s)",
        f"{'when':20} {'track':5} {'slice':28} {'q':>4} {'overall':>8} {'Δ':>8} {'facts':>8}",
    ]
    previous: dict[tuple[object, ...], Mapping[str, Any]] = {}
    for record in runs:
        metrics = record.get("metrics") or {}
        key = comparison_key(record)
        prior = previous.get(key)
        prior_overall = (prior.get("metrics") or {}).get("overall") if prior else None
        track = "ERB" if record.get("benchmark") != "herb" else "HERB"
        lines.append(
            f"{str(record.get('recorded_at') or '')[:19]:20} "
            f"{track:5} {run_slice(record)[:28]:28} "
            f"{_fmt(metrics.get('questions'), 0):>4} "
            f"{_fmt(metrics.get('overall')):>8} "
            f"{(_delta(metrics.get('overall'), prior_overall) or '—'):>8} "
            f"{_fmt(metrics.get('fact_completeness')):>8}"
        )
        previous[key] = record
    return "\n".join(lines)
