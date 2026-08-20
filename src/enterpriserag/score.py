"""Deterministic local scores for EnterpriseRAG-Bench and HERB predictions.

Official leaderboard numbers still come from the Onyx / Salesforce LLM judges.
These metrics let you iterate without a judge API key: citation F1, fact coverage,
and abstain accuracy.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from enterpriserag.schema import ABSTAIN_MESSAGE

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class QuestionScore:
    question_id: str
    question_type: str
    doc_recall: float | None
    doc_precision: float | None
    extra_docs: int
    fact_completeness: float
    abstained: bool
    overall: float
    latency_ms: float | None = None


@dataclass
class CategoryScore:
    question_type: str
    questions: int
    overall: float
    doc_recall: float | None
    doc_precision: float | None
    mean_extra_docs: float
    fact_completeness: float
    abstention_rate: float
    abstain_accuracy: float | None
    mean_latency_ms: float | None


@dataclass
class ScoreReport:
    benchmark: str
    questions: int
    overall: float
    doc_recall: float | None
    doc_precision: float | None
    fact_completeness: float
    abstain_accuracy: float | None
    mean_extra_docs: float
    abstention_rate: float
    mean_latency_ms: float | None
    categories: list[CategoryScore]
    rows: list[QuestionScore]


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(text.lower()) if len(token) > 1}


def _fact_supported(fact: str, answer: str) -> bool:
    needed = _tokens(fact)
    if not needed:
        return False
    return len(needed & _tokens(answer)) / len(needed) >= 0.7


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _looks_abstained(answer: str) -> bool:
    text = answer.strip()
    if text == ABSTAIN_MESSAGE:
        return True
    lowered = text.lower()
    return "cannot find a reliable" in lowered or lowered in {"i don't know.", "i don't know"}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _category_scores(rows: list[QuestionScore]) -> list[CategoryScore]:
    grouped: dict[str, list[QuestionScore]] = {}
    for row in rows:
        grouped.setdefault(row.question_type or "unknown", []).append(row)
    categories: list[CategoryScore] = []
    for question_type, category_rows in sorted(grouped.items()):
        recalls = [row.doc_recall for row in category_rows if row.doc_recall is not None]
        precisions = [row.doc_precision for row in category_rows if row.doc_precision is not None]
        latencies = [row.latency_ms for row in category_rows if row.latency_ms is not None]
        expected_abstain = question_type in {"info_not_found", "unanswerable"}
        categories.append(
            CategoryScore(
                question_type=question_type,
                questions=len(category_rows),
                overall=_mean([row.overall for row in category_rows]) or 0.0,
                doc_recall=_mean(recalls),
                doc_precision=_mean(precisions),
                mean_extra_docs=_mean([float(row.extra_docs) for row in category_rows]) or 0.0,
                fact_completeness=_mean([row.fact_completeness for row in category_rows]) or 0.0,
                abstention_rate=_mean([float(row.abstained) for row in category_rows]) or 0.0,
                abstain_accuracy=(
                    _mean([float(row.abstained and row.extra_docs == 0) for row in category_rows])
                    if expected_abstain
                    else None
                ),
                mean_latency_ms=_mean(latencies),
            )
        )
    return categories


def score_erb(questions_path: Path, answers_path: Path) -> ScoreReport:
    gold_rows = _load_jsonl(questions_path)
    pred_rows = {str(row.get("question_id") or ""): row for row in _load_jsonl(answers_path)}
    scored: list[QuestionScore] = []
    abstain_hits = 0
    abstain_total = 0
    for gold in gold_rows:
        question_id = str(gold.get("question_id") or "")
        pred = pred_rows.get(question_id)
        if pred is None:
            continue
        question_type = str(gold.get("question_type") or "")
        expected = [str(item) for item in gold.get("expected_doc_ids") or []]
        predicted = [str(item) for item in pred.get("document_ids") or []]
        answer = str(pred.get("answer") or "")
        latency_value = pred.get("latency_ms")
        latency_ms = float(latency_value) if isinstance(latency_value, int | float) else None
        abstained = _looks_abstained(answer)
        expected_set = set(expected)
        predicted_set = set(predicted)
        if expected:
            recall = len(expected_set & predicted_set) / len(expected_set)
            precision = len(expected_set & predicted_set) / len(predicted_set) if predicted_set else 0.0
            extra = len(predicted_set - expected_set)
        else:
            recall = 1.0 if not predicted_set else 0.0
            precision = 1.0 if not predicted_set else 0.0
            extra = len(predicted_set)
        facts = [str(item) for item in gold.get("answer_facts") or []]
        if question_type == "info_not_found":
            completeness = 1.0 if abstained and not predicted_set else 0.0
            correct = completeness
            abstain_total += 1
            abstain_hits += int(abstained and not predicted_set)
        elif facts:
            completeness = sum(1 for fact in facts if _fact_supported(fact, answer)) / len(facts)
            correct = 1.0 if completeness >= 0.5 else 0.0
        else:
            completeness = 0.0 if abstained else 1.0
            correct = completeness
        scored.append(
            QuestionScore(
                question_id=question_id,
                question_type=question_type,
                doc_recall=recall,
                doc_precision=precision,
                extra_docs=extra,
                fact_completeness=completeness,
                abstained=abstained,
                overall=correct * completeness,
                latency_ms=latency_ms,
            )
        )
    recalls = [row.doc_recall for row in scored if row.doc_recall is not None]
    precisions = [row.doc_precision for row in scored if row.doc_precision is not None]
    latencies = [row.latency_ms for row in scored if row.latency_ms is not None]
    return ScoreReport(
        benchmark="enterpriserag-bench",
        questions=len(scored),
        overall=_mean([row.overall for row in scored]) or 0.0,
        doc_recall=_mean(recalls),
        doc_precision=_mean(precisions),
        fact_completeness=_mean([row.fact_completeness for row in scored]) or 0.0,
        abstain_accuracy=(abstain_hits / abstain_total) if abstain_total else None,
        mean_extra_docs=_mean([float(row.extra_docs) for row in scored]) or 0.0,
        abstention_rate=_mean([float(row.abstained) for row in scored]) or 0.0,
        mean_latency_ms=_mean(latencies),
        categories=_category_scores(scored),
        rows=scored,
    )


def _normalize_item(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).lower()).strip()


def _f1(truth: list[str], pred: list[str]) -> float:
    truth_set = {_normalize_item(item) for item in truth if str(item).strip()}
    pred_set = {_normalize_item(item) for item in pred if str(item).strip()}
    if not truth_set and not pred_set:
        return 1.0
    overlap = len(truth_set & pred_set)
    precision = overlap / len(pred_set) if pred_set else 0.0
    recall = overlap / len(truth_set) if truth_set else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _extract_listed(answer: str, pattern: str) -> list[str]:
    return re.findall(pattern, answer, flags=re.IGNORECASE)


def score_herb_json(path: Path) -> ScoreReport:
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload.get("question") or []
    answers = payload.get("answer") or []
    truths = payload.get("ground_truth") or [[] for _ in questions]
    types = payload.get("type") or ["content" for _ in questions]
    latencies = payload.get("latency_ms") or []
    scored: list[QuestionScore] = []
    unanswerable = "unans" in path.name.lower() or not payload.get("ground_truth")
    for index, question in enumerate(questions):
        answer = str(answers[index] if index < len(answers) else "")
        truth = truths[index] if index < len(truths) else []
        herb_type = str(types[index] if index < len(types) else "content")
        latency_value = latencies[index] if index < len(latencies) else None
        latency_ms = float(latency_value) if isinstance(latency_value, int | float) else None
        abstained = _looks_abstained(answer)
        if unanswerable:
            overall = 1.0 if abstained else 0.0
            completeness = overall
        elif herb_type == "person":
            predicted = _extract_listed(answer, r"eid_[a-z0-9]+")
            overall = _f1([str(item) for item in truth], predicted)
            completeness = overall
        elif herb_type in {"url", "pr"}:
            predicted = _extract_listed(answer, r"https?://[^\s\]\)>,]+")
            overall = _f1([str(item) for item in truth], predicted)
            completeness = overall
        elif herb_type == "company":
            predicted = [part.strip() for part in re.split(r"[,;\n]", answer) if part.strip()]
            overall = _f1([str(item) for item in truth], predicted)
            completeness = overall
        else:
            blobs = truth if isinstance(truth, list) else [truth]
            facts = [str(item) for item in blobs if str(item).strip()]
            completeness = (
                sum(1 for fact in facts if _fact_supported(fact, answer)) / len(facts) if facts else float(not abstained)
            )
            overall = completeness
        scored.append(
            QuestionScore(
                question_id=f"{index:04d}",
                question_type=herb_type if not unanswerable else "unanswerable",
                doc_recall=None,
                doc_precision=None,
                extra_docs=0,
                fact_completeness=completeness,
                abstained=abstained,
                overall=overall,
                latency_ms=latency_ms,
            )
        )
        del question
    return ScoreReport(
        benchmark="herb",
        questions=len(scored),
        overall=_mean([row.overall for row in scored]) or 0.0,
        doc_recall=None,
        doc_precision=None,
        fact_completeness=_mean([row.fact_completeness for row in scored]) or 0.0,
        abstain_accuracy=_mean([row.overall for row in scored if row.question_type == "unanswerable"]),
        mean_extra_docs=0.0,
        abstention_rate=_mean([float(row.abstained) for row in scored]) or 0.0,
        mean_latency_ms=_mean([row.latency_ms for row in scored if row.latency_ms is not None]),
        categories=_category_scores(scored),
        rows=scored,
    )


def _opt_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def score_report_payload(report: ScoreReport) -> dict[str, object]:
    return {
        "benchmark": report.benchmark,
        "questions": report.questions,
        "overall": report.overall,
        "doc_recall": report.doc_recall,
        "doc_precision": report.doc_precision,
        "fact_completeness": report.fact_completeness,
        "abstain_accuracy": report.abstain_accuracy,
        "mean_extra_docs": report.mean_extra_docs,
        "abstention_rate": report.abstention_rate,
        "mean_latency_ms": report.mean_latency_ms,
        "categories": [asdict(category) for category in report.categories],
        "rows": [asdict(row) for row in report.rows],
    }


def load_score_report(path: Path) -> ScoreReport:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"score file is not an object: {path}")
    rows = [_question_score_from_dict(raw) for raw in payload.get("rows") or [] if isinstance(raw, dict)]
    raw_categories = payload.get("categories") or []
    categories = [
        _category_score_from_dict(raw) for raw in raw_categories if isinstance(raw, dict)
    ] or _category_scores(rows)
    extra_docs = _opt_float(payload.get("mean_extra_docs"))
    if extra_docs is None:
        extra_docs = _mean([float(row.extra_docs) for row in rows]) or 0.0
    abstention = _opt_float(payload.get("abstention_rate"))
    if abstention is None:
        abstention = _mean([float(row.abstained) for row in rows]) or 0.0
    return ScoreReport(
        benchmark=str(payload.get("benchmark") or "enterpriserag-bench"),
        questions=int(payload.get("questions") or len(rows)),
        overall=float(payload.get("overall") or 0.0),
        doc_recall=_opt_float(payload.get("doc_recall")),
        doc_precision=_opt_float(payload.get("doc_precision")),
        fact_completeness=float(payload.get("fact_completeness") or 0.0),
        abstain_accuracy=_opt_float(payload.get("abstain_accuracy")),
        mean_extra_docs=extra_docs,
        abstention_rate=abstention,
        mean_latency_ms=_opt_float(payload.get("mean_latency_ms")),
        categories=categories,
        rows=rows,
    )


def _question_score_from_dict(raw: dict[str, object]) -> QuestionScore:
    return QuestionScore(
        question_id=str(raw.get("question_id") or ""),
        question_type=str(raw.get("question_type") or ""),
        doc_recall=_opt_float(raw.get("doc_recall")),
        doc_precision=_opt_float(raw.get("doc_precision")),
        extra_docs=int(raw.get("extra_docs") or 0),
        fact_completeness=float(raw.get("fact_completeness") or 0.0),
        abstained=bool(raw.get("abstained")),
        overall=float(raw.get("overall") or 0.0),
        latency_ms=_opt_float(raw.get("latency_ms")),
    )


def _category_score_from_dict(raw: dict[str, object]) -> CategoryScore:
    return CategoryScore(
        question_type=str(raw.get("question_type") or "unknown"),
        questions=int(raw.get("questions") or 0),
        overall=float(raw.get("overall") or 0.0),
        doc_recall=_opt_float(raw.get("doc_recall")),
        doc_precision=_opt_float(raw.get("doc_precision")),
        mean_extra_docs=float(raw.get("mean_extra_docs") or 0.0),
        fact_completeness=float(raw.get("fact_completeness") or 0.0),
        abstention_rate=float(raw.get("abstention_rate") or 0.0),
        abstain_accuracy=_opt_float(raw.get("abstain_accuracy")),
        mean_latency_ms=_opt_float(raw.get("mean_latency_ms")),
    )


def write_score_report(path: Path, report: ScoreReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(score_report_payload(report), indent=2), encoding="utf-8")


def format_score_report(report: ScoreReport) -> str:
    lines = [
        f"{report.benchmark}: {report.questions} questions",
        f"  overall              {report.overall:.3f}",
        f"  fact completeness    {report.fact_completeness:.3f}",
    ]
    if report.doc_recall is not None:
        lines.append(f"  document recall      {report.doc_recall:.3f}")
    if report.doc_precision is not None:
        lines.append(f"  document precision   {report.doc_precision:.3f}")
    if report.abstain_accuracy is not None:
        lines.append(f"  abstain accuracy     {report.abstain_accuracy:.3f}")
    lines.extend(
        [
            f"  mean extra docs      {report.mean_extra_docs:.3f}",
            f"  abstention rate      {report.abstention_rate:.3f}",
        ]
    )
    if report.mean_latency_ms is not None:
        lines.append(f"  mean latency         {report.mean_latency_ms:.1f} ms")
    if report.categories:
        lines.append("  by question type")
        for category in report.categories:
            details = [
                f"overall={category.overall:.3f}",
                f"complete={category.fact_completeness:.3f}",
                f"extra={category.mean_extra_docs:.2f}",
                f"abstain={category.abstention_rate:.3f}",
            ]
            if category.doc_recall is not None:
                details.append(f"recall={category.doc_recall:.3f}")
            if category.doc_precision is not None:
                details.append(f"precision={category.doc_precision:.3f}")
            if category.abstain_accuracy is not None:
                details.append(f"abstain_accuracy={category.abstain_accuracy:.3f}")
            if category.mean_latency_ms is not None:
                details.append(f"latency={category.mean_latency_ms:.1f}ms")
            lines.append(f"    {category.question_type} ({category.questions}): " + " ".join(details))
    lines.append("  (local proxy — official LLM judge is --official)")
    return "\n".join(lines)
