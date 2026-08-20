from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from enterpriserag.graph_store import GraphStore
from enterpriserag.ingest.herb import is_herb_corpus, load_herb_questions, resolve_herb
from enterpriserag.llm import LlmClient
from enterpriserag.pipeline import AnswerRow, answer_question, write_answers_jsonl
from enterpriserag.retrieve import make_reranker
from enterpriserag.schema import AblationConfig
from enterpriserag.stores import Embedder, LocalCatalog

DEFAULT_EVAL_WORKERS = 1


def eval_worker_count(explicit: int | None = None) -> int:
    if explicit is not None:
        return max(1, explicit)
    raw = os.environ.get("ENTERPRISERAG_WORKERS", str(DEFAULT_EVAL_WORKERS))
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_EVAL_WORKERS


def load_questions(path: Path, mode: str = "ans", product: str | None = None) -> list[dict[str, object]]:
    if path.is_dir() or is_herb_corpus(path):
        return load_herb_questions(resolve_herb(path), mode=mode, product=product)
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def stratified_questions(
    questions: list[dict[str, object]],
    per_category: int | None,
) -> list[dict[str, object]]:
    if per_category is None:
        return questions
    cap = max(1, per_category)
    counts: dict[str, int] = {}
    selected: list[dict[str, object]] = []
    for item in questions:
        category = str(
            item.get("question_type")
            or item.get("herb_type")
            or ("answerable" if item.get("answerable", True) else "unanswerable")
        )
        count = counts.get(category, 0)
        if count >= cap:
            continue
        counts[category] = count + 1
        selected.append(item)
    return selected


def run_eval(
    questions_path: Path,
    out_path: Path,
    graph: GraphStore,
    catalog: LocalCatalog,
    llm: LlmClient,
    embedder: Embedder,
    limit: int | None = None,
    prefer_bge: bool = False,
    mode: str = "ans",
    product: str | None = None,
    herb_out: Path | None = None,
    workers: int | None = None,
    ablation: AblationConfig | None = None,
    sample_per_category: int | None = None,
) -> list[AnswerRow]:
    questions = load_questions(questions_path, mode=mode, product=product)
    questions = stratified_questions(questions, sample_per_category)
    if limit is not None:
        questions = questions[:limit]
    worker_count = eval_worker_count(workers)
    print(f"answering {len(questions)} questions with {worker_count} worker(s)", flush=True)
    reranker = make_reranker(prefer_bge=prefer_bge)

    def _one(item: dict[str, object]) -> AnswerRow:
        raw_sources = item.get("source_types")
        question_sources = (
            [str(source) for source in raw_sources]
            if isinstance(raw_sources, list)
            else None
        )
        return answer_question(
            question=str(item.get("question") or ""),
            graph=graph,
            catalog=catalog,
            llm=llm,
            embedder=embedder,
            question_id=str(item.get("question_id") or ""),
            question_type=str(item.get("question_type") or "") or None,
            question_sources=question_sources,
            prefer_bge=prefer_bge,
            reranker=reranker,
            ablation=ablation,
        )

    ordered: list[AnswerRow | None] = [None] * len(questions)
    done = 0
    if worker_count == 1 or len(questions) <= 1:
        for index, item in enumerate(questions):
            row = _one(item)
            ordered[index] = row
            done += 1
            print(
                f"  [{done}/{len(questions)}] {row.question_id} {row.latency_ms:.0f}ms",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {pool.submit(_one, item): index for index, item in enumerate(questions)}
            for future in as_completed(futures):
                index = futures[future]
                row = future.result()
                ordered[index] = row
                done += 1
                print(
                    f"  [{done}/{len(questions)}] {row.question_id} {row.latency_ms:.0f}ms",
                    flush=True,
                )
    rows = [row for row in ordered if row is not None]
    write_answers_jsonl(out_path, rows)
    if herb_out is not None:
        write_herb_eval_json(herb_out, rows, questions)
    return rows


def write_herb_eval_json(path: Path, rows: list[AnswerRow], questions: list[dict[str, object]]) -> None:
    """Salesforce HERB evaluate.py accepts this JSON shape (or a pickle of it)."""
    dataset: dict[str, list[object]] = {
        "question": [],
        "answer": [],
        "latency_ms": [],
    }
    answerable = any(bool(item.get("answerable", True)) for item in questions)
    if answerable:
        dataset["ground_truth"] = []
        dataset["citations"] = []
        dataset["type"] = []
    by_id = {row.question_id: row for row in rows}
    for item in questions:
        question_id = str(item.get("question_id") or "")
        row = by_id.get(question_id)
        dataset["question"].append(item.get("question") or "")
        dataset["answer"].append("" if row is None else row.answer)
        dataset["latency_ms"].append(None if row is None else row.latency_ms)
        if answerable:
            dataset["ground_truth"].append(item.get("ground_truth") or item.get("gold_answer") or "")
            dataset["citations"].append(item.get("expected_doc_ids") or [])
            dataset["type"].append(item.get("herb_type") or "content")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
