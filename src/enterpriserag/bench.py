"""Download harnesses and run EnterpriseRAG-Bench / HERB predict+score loops."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from enterpriserag.eval_run import run_eval
from enterpriserag.ingest.extract import load_gold_ids
from enterpriserag.ingest.writer import ingest_corpus
from enterpriserag.llm import (
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_THREAD,
    is_extractive_model,
    make_llm,
    resolved_model,
)
from enterpriserag.retrieve import bge_available
from enterpriserag.runlog import (
    default_report_path,
    default_runlog_path,
    flags_from_args,
    format_history_table,
    load_runs,
    record_run,
    record_score_file,
    write_history_markdown,
)
from enterpriserag.schema import AblationConfig, AblationMode
from enterpriserag.score import format_score_report, load_score_report, score_erb, score_herb_json, write_score_report
from enterpriserag.stores import HashEmbedder

try:
    from huggingface_hub import hf_hub_download
except Exception:  # pragma: no cover - optional; lzma-free parquet path
    hf_hub_download = None  # type: ignore[assignment]

try:
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover - optional parquet scanner
    pq = None  # type: ignore[assignment]

FIXTURE_CORPUS = Path(__file__).resolve().parent / "fixtures" / "corpus"
FIXTURE_HERB = Path(__file__).resolve().parent / "fixtures" / "herb"
ABLATION_CHOICES = tuple(mode.value for mode in AblationMode)

ERB_QUESTIONS_URL = "https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/questions.jsonl"
ERB_EXTRA_URL = "https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/extra_questions.jsonl"
ERB_REPO = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench.git"
ERB_UUID_INDEX_URL = (
    "https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/"
    "generated_data/uuid_index.json"
)
ERB_SOURCE_RAW = (
    "https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/"
    "generated_data/sources/"
)
ERB_SOURCE_API = (
    "https://api.github.com/repos/onyx-dot-app/EnterpriseRAG-Bench/contents/"
    "generated_data/sources/"
)
ERB_HF_DATASET = "onyx-dot-app/EnterpriseRAG-Bench"
ERB_HF_PARQUET = "data/documents/test.parquet"
ERB_RELEASE_TAG = "v1.0.0"
ERB_ALL_DOCS_ZIP = (
    f"https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/download/"
    f"{ERB_RELEASE_TAG}/all_documents.zip"
)
ERB_FULL_CORPUS_DOCS = 511_962
HERB_REPO = "https://github.com/SalesforceAIResearch/HERB.git"
HERB_OFFICIAL_PRODUCTS = 30

ERB_CORPUS_NOTE = (
    f"Official EnterpriseRAG-Bench is 500 questions over ~{ERB_FULL_CORPUS_DOCS:,} documents "
    "(1.17GB GitHub all_documents.zip / 1.41GB HuggingFace parquet). This command downloads "
    "the ~722 gold expected_doc_ids and still answers the official 500-question set. "
    "A 500k-doc ingest is not started automatically. There is no hosted eval API; "
    "'online' means GitHub/HuggingFace download. Pass --smoke for the 4-question fixture."
)
HERB_CORPUS_NOTE = (
    f"Official Salesforce HERB is {HERB_OFFICIAL_PRODUCTS} products "
    "(~815 answerable + ~699 unanswerable questions) from the local clone at "
    ".benches/herb-repo/data. Pass --smoke for the bundled ActionGenie fixture, "
    "or --product ActionGenie to run one product from the full corpus."
)

_github_headers_cache: dict[str, str] | None = None


def bench_root() -> Path:
    raw = os.environ.get("ENTERPRISERAG_BENCH_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    package_root = Path(__file__).resolve().parents[2]
    package_benches = package_root / ".benches"
    cwd_benches = Path.cwd().resolve() / ".benches"
    if package_benches.exists():
        return package_benches
    return cwd_benches


def erb_harness_dir(root: Path | None = None) -> Path:
    return (root or bench_root()) / "erb-harness"


def erb_data_dir(root: Path | None = None) -> Path:
    return (root or bench_root()) / "erb-data"


def herb_repo_dir(root: Path | None = None) -> Path:
    return (root or bench_root()) / "herb-repo"


def herb_data_dir(root: Path | None = None) -> Path:
    repo = herb_repo_dir(root)
    nested = repo / "data"
    if (nested / "products").is_dir():
        return nested
    return (root or bench_root()) / "herb-data"


def _github_headers() -> dict[str, str]:
    global _github_headers_cache
    if _github_headers_cache is not None:
        return dict(_github_headers_cache)
    headers = {"User-Agent": "enterpriserag-bench"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token:
        try:
            token = subprocess.check_output(
                ["gh", "auth", "token"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
        except Exception:
            token = ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/vnd.github.raw"
    _github_headers_cache = headers
    return dict(headers)


def _http_get_bytes(url: str, timeout: int = 60, retries: int = 5) -> bytes:
    last: Exception | None = None
    headers = {"User-Agent": "enterpriserag-bench"}
    if "github.com" in url or "githubusercontent.com" in url:
        headers.update(_github_headers())
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
            if data.startswith(b"<!DOCTYPE") or data.startswith(b"<html"):
                raise RuntimeError(f"HTML error page from {url}")
            return data
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            last = exc
            time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"GET failed after {retries} tries: {url}: {last}") from last


def _download(url: str, dest: Path, timeout: int = 120, retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(_http_get_bytes(url, timeout=timeout, retries=retries))
    tmp.replace(dest)


def _run(command: list[str], cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def setup_erb_questions(root: Path) -> Path:
    dest = erb_harness_dir(root) / "questions.jsonl"
    if not dest.exists():
        print(f"downloading EnterpriseRAG-Bench questions → {dest}")
        _download(ERB_QUESTIONS_URL, dest)
    extra = erb_harness_dir(root) / "extra_questions.jsonl"
    if not extra.exists():
        try:
            _download(ERB_EXTRA_URL, extra)
        except Exception as exc:
            print(f"skipping extra_questions.jsonl: {exc}")
    data_questions = erb_data_dir(root) / "questions.jsonl"
    data_questions.parent.mkdir(parents=True, exist_ok=True)
    if not data_questions.exists() or dest.stat().st_mtime >= data_questions.stat().st_mtime:
        shutil.copy2(dest, data_questions)
    print(f"ERB questions: {dest} ({sum(1 for _ in dest.open())} lines)")
    return dest


def setup_herb_repo(root: Path) -> Path:
    dest = herb_repo_dir(root)
    if not (dest / ".git").exists() and not (dest / "code" / "evaluate.py").exists():
        print(f"cloning HERB → {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--depth", "1", HERB_REPO, str(dest)])
    data = herb_data_dir(root)
    products = data / "products"
    count = len(list(products.glob("*.json"))) if products.is_dir() else 0
    print(f"HERB data: {data} ({count} products)")
    return dest


def _doc_id_of(row: dict[str, object]) -> str:
    return str(row.get("dataset_doc_uuid") or row.get("doc_id") or row.get("id") or "")


def _read_jsonl_docs(path: Path) -> dict[str, dict[str, object]]:
    found: dict[str, dict[str, object]] = {}
    if not path.exists() or path.stat().st_size == 0:
        return found
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                continue
            doc_id = _doc_id_of(payload)
            if doc_id:
                found[doc_id] = payload
    return found


def _write_jsonl_docs(path: Path, records: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for doc_id in sorted(records):
            handle.write(json.dumps(records[doc_id], ensure_ascii=False) + "\n")


def _normalize_source_record(doc_id: str, rel: str, payload: dict[str, object]) -> dict[str, object]:
    record = dict(payload)
    source_type = str(record.get("source_type") or rel.split("/", 1)[0] or "url")
    record["doc_id"] = str(record.get("dataset_doc_uuid") or doc_id)
    record["dataset_doc_uuid"] = record["doc_id"]
    record["source_type"] = source_type
    if "body" not in record and "content" in record:
        record["body"] = record["content"]
    return record


def ensure_uuid_index(root: Path) -> dict[str, str]:
    path = erb_data_dir(root) / "uuid_index.json"
    if not path.exists() or path.stat().st_size < 1_000_000:
        print(f"downloading ERB uuid_index → {path}")
        _download(ERB_UUID_INDEX_URL, path, timeout=180)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"uuid_index.json is not an object: {path}")
    return {str(key): str(value) for key, value in payload.items()}


def fetch_github_source_json(rel: str) -> dict[str, object]:
    encoded = rel.replace(" ", "%20")
    try:
        data = _http_get_bytes(ERB_SOURCE_RAW + encoded, timeout=45, retries=4)
    except Exception:
        data = _http_get_bytes(ERB_SOURCE_API + encoded, timeout=45, retries=4)
    payload = json.loads(data.decode("utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"not a JSON object: {rel}")
    return payload


def _export_gold_from_github(
    wanted: set[str],
    index: dict[str, str],
    existing: dict[str, dict[str, object]],
    workers: int = 16,
) -> dict[str, dict[str, object]]:
    missing = [doc_id for doc_id in sorted(wanted) if doc_id not in existing]
    if not missing:
        return existing
    unknown = [doc_id for doc_id in missing if doc_id not in index]
    if unknown:
        print(f"uuid_index missing {len(unknown)} gold ids (first: {unknown[:3]})")
    todo = [(doc_id, index[doc_id]) for doc_id in missing if doc_id in index]
    print(f"fetching {len(todo)} gold ERB documents from GitHub (no datasets/lzma)…")
    done = 0
    errors: list[str] = []

    def _one(item: tuple[str, str]) -> tuple[str, dict[str, object]]:
        doc_id, rel = item
        payload = fetch_github_source_json(rel)
        return doc_id, _normalize_source_record(doc_id, rel, payload)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, item) for item in todo]
        for future in as_completed(futures):
            try:
                doc_id, record = future.result()
            except Exception as exc:
                errors.append(str(exc))
                continue
            existing[doc_id] = record
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"  wrote {done}/{len(todo)} gold docs")
    if errors:
        print(f"GitHub fetch errors: {len(errors)} (first: {errors[0][:200]})")
    return existing


def _record_from_parquet_row(row: dict[str, object]) -> dict[str, object]:
    doc_id = str(row.get("doc_id") or "")
    return {
        "doc_id": doc_id,
        "dataset_doc_uuid": doc_id,
        "source_type": row.get("source_type") or "url",
        "title": row.get("title") or "",
        "body": row.get("content") or "",
        "content": row.get("content") or "",
        "title_field_name": "title",
        "content_field_names": ["body"],
    }


def _export_gold_from_hf_parquet(
    wanted: set[str],
    existing: dict[str, dict[str, object]],
    cache_dir: Path,
) -> dict[str, dict[str, object]]:
    missing = wanted - set(existing)
    if not missing:
        return existing
    if hf_hub_download is None or pq is None:
        raise RuntimeError(
            "HuggingFace parquet fallback needs huggingface_hub and pyarrow "
            "(not the datasets library / lzma)."
        )
    print(
        f"HuggingFace parquet fallback: downloading {ERB_HF_PARQUET} "
        f"(~1.41GB, {ERB_FULL_CORPUS_DOCS:,} docs) then keeping gold ids only"
    )
    parquet_path = hf_hub_download(
        repo_id=ERB_HF_DATASET,
        filename=ERB_HF_PARQUET,
        repo_type="dataset",
        local_dir=str(cache_dir / "hf"),
    )
    parquet_file = pq.ParquetFile(parquet_path)
    found = 0
    scanned = 0
    for batch in parquet_file.iter_batches(
        columns=["doc_id", "source_type", "title", "content"],
        batch_size=8192,
    ):
        for row in batch.to_pylist():
            scanned += 1
            doc_id = str(row.get("doc_id") or "")
            if doc_id not in missing:
                continue
            existing[doc_id] = _record_from_parquet_row(row)
            found += 1
            missing.discard(doc_id)
            if found % 25 == 0:
                print(f"  parquet gold {found}, scanned {scanned}")
            if not missing:
                return existing
    print(f"parquet scan finished scanned={scanned} gold_added={found}")
    return existing


def _doc_id_from_zip_name(name: str) -> str:
    stem = Path(name).name
    if stem.startswith("dsid_"):
        return stem.split("__", 1)[0].split(".", 1)[0]
    return ""


def _record_from_zip_text(name: str, text: str) -> dict[str, object]:
    doc_id = _doc_id_from_zip_name(name)
    source_type = name.split("/", 1)[0] if "/" in name else "url"
    lines = text.splitlines()
    title = lines[0] if lines else doc_id
    return {
        "doc_id": doc_id,
        "dataset_doc_uuid": doc_id,
        "source_type": source_type,
        "title": title,
        "body": text,
        "content": text,
        "title_field_name": "title",
        "content_field_names": ["body"],
    }


def _export_gold_from_release_zip(
    wanted: set[str],
    existing: dict[str, dict[str, object]],
    zip_path: Path,
) -> dict[str, dict[str, object]]:
    missing = wanted - set(existing)
    if not missing:
        return existing
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            doc_id = _doc_id_from_zip_name(name)
            if doc_id not in missing:
                continue
            text = archive.read(name).decode("utf-8", errors="replace")
            existing[doc_id] = _record_from_zip_text(name, text)
            missing.discard(doc_id)
            if not missing:
                break
    return existing


def export_erb_gold_docs(root: Path, limit: int | None = None) -> Path:
    """Download gold expected_doc_ids into documents.jsonl. Does not require datasets/lzma."""
    questions = setup_erb_questions(root)
    wanted = load_gold_ids(questions)
    if limit is not None:
        wanted = set(sorted(wanted)[:limit])
    out = erb_data_dir(root) / "documents.jsonl"
    existing = _read_jsonl_docs(out)
    have = set(existing) & wanted
    if wanted and have >= wanted:
        print(f"ERB gold documents already present: {out} ({len(have)}/{len(wanted)})")
        return out
    errors: list[str] = []
    try:
        index = ensure_uuid_index(root)
        existing = _export_gold_from_github(wanted, index, existing)
    except Exception as exc:
        errors.append(f"github: {exc}")
        print(f"GitHub gold-doc download failed: {exc}")
    missing = wanted - set(existing)
    if missing:
        try:
            existing = _export_gold_from_hf_parquet(wanted, existing, erb_data_dir(root))
        except Exception as exc:
            errors.append(f"hf-parquet: {exc}")
            print(f"skipping HuggingFace parquet fallback: {exc}")
    missing = wanted - set(existing)
    if missing:
        zip_path = erb_data_dir(root) / "all_documents.zip"
        try:
            if not zip_path.exists():
                print(
                    f"last-resort GitHub release zip (~1.17GB) → {zip_path}. "
                    f"Not extracting the full {ERB_FULL_CORPUS_DOCS:,} docs; gold ids only."
                )
                _download(ERB_ALL_DOCS_ZIP, zip_path, timeout=600, retries=3)
            existing = _export_gold_from_release_zip(wanted, existing, zip_path)
        except Exception as exc:
            errors.append(f"release-zip: {exc}")
            print(f"skipping all_documents.zip fallback: {exc}")
    gold_records = {doc_id: existing[doc_id] for doc_id in wanted if doc_id in existing}
    if not gold_records:
        detail = "; ".join(errors) if errors else "no download path succeeded"
        raise RuntimeError(
            "could not download ERB gold documents without `datasets`/`lzma`. "
            f"{detail}. Place documents.jsonl at {out} or pass --smoke for the 4-question fixture."
        )
    _write_jsonl_docs(out, gold_records)
    print(f"wrote {len(gold_records)}/{len(wanted)} gold documents to {out}")
    if len(gold_records) < len(wanted):
        print(f"warning: missing {len(wanted) - len(gold_records)} gold docs")
    return out


def setup_benches(root: Path, gold_docs: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    setup_erb_questions(root)
    setup_herb_repo(root)
    if gold_docs:
        try:
            export_erb_gold_docs(root)
        except Exception as exc:
            print(f"ERB gold-document download failed: {exc}")


def _open_runtime(args):
    # Imported here to avoid a module-level cycle with cli.register_bench.
    from enterpriserag.cli import _close_graph, _data_dir, _graph, _open_stores

    data_dir = _data_dir(args.data_dir)
    allocator, catalog = _open_stores(data_dir)
    graph, memory_path = _graph(
        args.uri,
        args.token,
        args.database,
        args.memory,
        data_dir,
        args.consistency,
        args.routed,
    )
    return data_dir, allocator, catalog, graph, memory_path, _close_graph


def _print_llm_banner(args) -> None:
    model = resolved_model(getattr(args, "model", None))
    workers = getattr(args, "workers", None)
    worker_label = workers if workers is not None else 1
    if is_extractive_model(model):
        print(
            f"local LLM: extractive (no network; heuristic plan + evidence sentences; workers={worker_label})",
            flush=True,
        )
        return
    print(
        f"local LLM: {model} @ {OLLAMA_BASE_URL} "
        f"(num_thread={OLLAMA_NUM_THREAD} num_ctx={OLLAMA_NUM_CTX} workers={worker_label})",
        flush=True,
    )


def _ingest_stats(stats) -> dict[str, int]:
    return {
        "people": int(getattr(stats, "people", 0) or 0),
        "projects": int(getattr(stats, "projects", 0) or 0),
        "documents": int(getattr(stats, "documents", 0) or 0),
        "chunks": int(getattr(stats, "chunks", 0) or 0),
        "facts": int(getattr(stats, "facts", 0) or 0),
        "relationships": int(getattr(stats, "relationships", 0) or 0),
    }


def _benchmark_reranker_preference(args) -> bool:
    requested = getattr(args, "bge", None)
    if requested is False:
        print("reranker: lexical (--no-bge)", flush=True)
        return False
    if not bge_available():
        suffix = (
            "requested but sentence-transformers is not installed"
            if requested
            else "sentence-transformers is not installed"
        )
        print(f"reranker: lexical fallback ({suffix})", flush=True)
        args.bge = False
        return False
    print("reranker: BGE (BAAI/bge-reranker-v2-m3)", flush=True)
    args.bge = True
    return True


def _ablation_config(args) -> AblationConfig:
    config = AblationConfig(getattr(args, "ablation", AblationMode.COMBINED.value))
    print(f"ablation: {config.mode.value}", flush=True)
    return config


def _publish_run(
    args,
    report,
    *,
    answers: Path | None = None,
    score_path: Path | None = None,
    herb_out: Path | None = None,
    ingest: dict[str, int] | None = None,
    elapsed_s: float | None = None,
    mode: str | None = None,
) -> None:
    if getattr(args, "no_record", False):
        print("run log: skipped (--no-record)")
        return
    flags = flags_from_args(args)
    if mode is not None:
        flags["mode"] = mode
    recorded = record_run(
        report,
        flags=flags,
        answers=answers,
        score_path=score_path,
        herb_out=herb_out,
        ingest=ingest,
        elapsed_s=elapsed_s,
    )
    if recorded is None:
        return
    print(f"run log: {default_runlog_path()}")
    print(f"run history: {default_report_path()}")


def _ingest_and_eval(
    args,
    corpus: Path,
    questions: Path,
    out: Path,
    herb_out: Path | None,
    mode: str,
    product: str | None,
    full: bool,
) -> dict[str, object]:
    data_dir, allocator, catalog, graph, memory_path, close_graph = _open_runtime(args)
    ingest: dict[str, int] | None = None
    n_answers = 0
    try:
        if not getattr(args, "skip_ingest", False):
            stats = ingest_corpus(
                corpus=corpus,
                graph=graph,
                catalog=catalog,
                allocator=allocator,
                embedder=HashEmbedder(),
                full=full,
                product=product,
            )
            ingest = _ingest_stats(stats)
            print(
                f"ingested people={stats.people} projects={stats.projects} "
                f"documents={stats.documents} chunks={stats.chunks}",
                flush=True,
            )
        rows = run_eval(
            questions_path=questions,
            out_path=out,
            graph=graph,
            catalog=catalog,
            llm=make_llm(getattr(args, "model", None)),
            embedder=HashEmbedder(),
            limit=getattr(args, "limit", None),
            prefer_bge=_benchmark_reranker_preference(args),
            mode=mode,
            product=product,
            herb_out=herb_out,
            workers=getattr(args, "workers", None),
            ablation=_ablation_config(args),
            sample_per_category=getattr(args, "sample_per_category", None),
        )
        n_answers = len(rows)
        print(f"wrote {len(rows)} answers to {out}")
    finally:
        close_graph(graph, memory_path)
        catalog.close()
        allocator.close()
    return {"ingest": ingest, "n_answers": n_answers}


def run_official_erb(answers: Path, questions: Path, results: Path) -> int:
    src = erb_harness_dir() / "src" / "scripts" / "answer_evaluation" / "metrics_based_eval.py"
    if not src.exists():
        print(
            "official ERB harness src/ is missing (the full git clone is ~4GB). "
            "Local scores were written; set OPENAI_API_KEY and clone the harness to use --official.",
            file=sys.stderr,
        )
        return 1
    env = os.environ.copy()
    command = [
        sys.executable,
        "-m",
        "src.scripts.answer_evaluation.metrics_based_eval",
        "--answers-file",
        str(answers),
        "--questions-file",
        str(questions),
        "--results-file",
        str(results),
        "--no-correction",
    ]
    return subprocess.call(command, cwd=str(erb_harness_dir()), env=env)


def run_official_herb(herb_json: Path, model: str | None = None) -> int:
    evaluate = herb_repo_dir() / "code" / "evaluate.py"
    if not evaluate.exists():
        print(f"missing {evaluate}", file=sys.stderr)
        return 1
    backup = herb_json.with_suffix(herb_json.suffix + ".bak")
    shutil.copy2(herb_json, backup)
    judge_model = resolved_model(model)
    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", "ollama")
    env["OPENAI_BASE_URL"] = OLLAMA_BASE_URL
    env["OLLAMA_MODEL"] = judge_model
    print(f"HERB official judge: Ollama {judge_model} @ {OLLAMA_BASE_URL}", flush=True)
    code = subprocess.call(
        [
            sys.executable,
            "-m",
            "enterpriserag.herb_ollama_eval",
            "--code-dir",
            str(evaluate.parent),
            "--output-file",
            str(herb_json),
            "--model",
            judge_model,
            "--base-url",
            OLLAMA_BASE_URL,
        ],
        env=env,
    )
    print(f"kept a JSON copy at {backup} (evaluate.py pickles over the input)")
    return code


def _force_in_memory_graph(args) -> None:
    """Bench evals always use MemoryGraph so HYDRA_AUTH_TOKEN cannot open HydraDB."""
    args.memory = True


def _select_herb_bench(args, *, root: Path | None = None) -> tuple[str | None, bool, Path]:
    """Pick HERB product filter, smoke vs full, and corpus. Product is assigned first.

    `--smoke` is the only path onto the ActionGenie fixture. Missing local data does
    not silently fall back to smoke; `cmd_bench_herb` clones or errors instead.
    """
    product = args.product or None
    resolved_root = root or bench_root()
    smoke = bool(args.smoke)
    corpus = FIXTURE_HERB if smoke else herb_data_dir(resolved_root)
    return product, smoke, corpus


def _print_erb_banner(corpus: Path, questions: Path, gold_n: int, local_n: int, full: bool) -> None:
    q_n = sum(1 for _ in questions.open()) if questions.exists() else 0
    print(ERB_CORPUS_NOTE, flush=True)
    print(
        f"ERB full path: {q_n} questions at {questions}; "
        f"{local_n} local docs at {corpus / 'documents.jsonl'} "
        f"(gold expected_doc_ids={gold_n}; ingest_all={full})",
        flush=True,
    )


def _print_herb_banner(corpus: Path, product: str | None, count: int) -> None:
    print(HERB_CORPUS_NOTE, flush=True)
    if product:
        print(
            f"HERB full path: {count} products at {corpus}, filtering --product {product}",
            flush=True,
        )
    else:
        print(
            f"HERB full path: all {count} products at {corpus} (~1514 questions unless --limit)",
            flush=True,
        )
        print(
            "all 30 products; pass --product ActionGenie to run one product from this corpus",
            flush=True,
        )


def cmd_bench_quickstart(args) -> int:
    """Fresh-clone path: fixture ingest, extractive answers, local score, no run-log write."""
    args.smoke = True
    args.full = False
    args.skip_ingest = False
    args.official = False
    args.limit = None
    args.sample_per_category = None
    args.workers = getattr(args, "workers", None)
    args.ablation = getattr(args, "ablation", None) or AblationMode.COMBINED.value
    args.bge = False
    args.note = getattr(args, "note", "") or "quickstart extractive fixture"
    args.model = "extractive"
    args.no_record = True
    if not getattr(args, "out", ""):
        args.out = str(Path(".data-quickstart") / "erb-smoke-answers.jsonl")
    if getattr(args, "data_dir", ".data") == ".data":
        args.data_dir = ".data-quickstart"
    print("quickstart: bundled ERB fixture, extractive generator, local deterministic score")
    print("this run is not appended to benchmark-runs.jsonl")
    return cmd_bench_erb(args)


def cmd_bench_setup(args) -> int:
    root = Path(args.bench_dir).expanduser().resolve() if args.bench_dir else bench_root()
    setup_benches(root, gold_docs=not args.skip_docs)
    print(f"bench dir: {root}")
    print(ERB_CORPUS_NOTE)
    print(HERB_CORPUS_NOTE)
    print("next (local qwen2.5:3b; keep `ollama run qwen2.5:3b` running):")
    print("  ./er bench erb --smoke --note qwen2.5:3b")
    print("  ./er bench herb --smoke --note qwen2.5:3b")
    print("  ./er bench erb --limit 2 --note qwen2.5:3b")
    print("  ./er bench herb --product ActionGenie --note qwen2.5:3b")
    print("  ./er bench herb --product ActionGenie --official --note qwen2.5:3b")
    print("  ./er bench history")
    return 0


def cmd_bench_erb(args) -> int:
    _force_in_memory_graph(args)
    _print_llm_banner(args)
    if args.data_dir == ".data":
        args.data_dir = ".data-erb"
    root = bench_root()
    if args.smoke:
        corpus = FIXTURE_CORPUS
        questions = FIXTURE_CORPUS / "questions.jsonl"
        out = Path(args.out or "erb-smoke-answers.jsonl")
        print("ERB smoke: bundled 4-question fixture (not the 500-question leaderboard set)")
        full = True
    else:
        try:
            export_erb_gold_docs(root)
        except Exception as exc:
            print(f"{exc}", file=sys.stderr)
            print("Pass --smoke only if you want the 4-question fixture.", file=sys.stderr)
            return 1
        setup_erb_questions(root)
        corpus = erb_data_dir(root)
        questions = corpus / "questions.jsonl"
        docs = corpus / "documents.jsonl"
        if not docs.exists() or docs.stat().st_size == 0:
            print(
                f"ERB documents missing at {docs}. "
                "Pass --smoke for the 4-question fixture.",
                file=sys.stderr,
            )
            return 1
        out = Path(args.out or "erb-answers.jsonl")
        full = args.full
        gold_n = len(load_gold_ids(questions))
        local_n = len(_read_jsonl_docs(docs))
        _print_erb_banner(corpus, questions, gold_n, local_n, full)
    started = time.perf_counter()
    eval_info = _ingest_and_eval(args, corpus, questions, out, None, "ans", None, full) or {}
    elapsed_s = time.perf_counter() - started
    report = score_erb(questions, out)
    score_path = Path(str(out) + ".score.json")
    write_score_report(score_path, report)
    print(format_score_report(report))
    print(f"score file: {score_path}")
    ingest = eval_info.get("ingest") if isinstance(eval_info, dict) else None
    _publish_run(
        args,
        report,
        answers=out,
        score_path=score_path,
        ingest=ingest if isinstance(ingest, dict) else None,
        elapsed_s=elapsed_s,
    )
    if args.official:
        return run_official_erb(out, questions, Path(str(out) + ".official.json"))
    return 0


def cmd_bench_herb(args) -> int:
    _force_in_memory_graph(args)
    _print_llm_banner(args)
    if args.data_dir == ".data":
        args.data_dir = ".data-herb"
    root = bench_root()
    product, smoke, corpus = _select_herb_bench(args, root=root)
    if smoke:
        print("HERB smoke: bundled ActionGenie fixture (not the 30-product official set)")
    else:
        setup_herb_repo(root)
        corpus = herb_data_dir(root)
        products = corpus / "products"
        count = len(list(products.glob("*.json"))) if products.is_dir() else 0
        if count == 0:
            print(
                f"HERB full data missing at {products}. "
                "Clone SalesforceAIResearch/HERB into .benches/herb-repo or pass --smoke.",
                file=sys.stderr,
            )
            return 1
        _print_herb_banner(corpus, product, count)
    modes = ["ans", "unans"] if args.mode == "both" else [args.mode]
    data_dir, allocator, catalog, graph, memory_path, close_graph = _open_runtime(args)
    ingest: dict[str, int] | None = None
    try:
        if not getattr(args, "skip_ingest", False):
            stats = ingest_corpus(
                corpus=corpus,
                graph=graph,
                catalog=catalog,
                allocator=allocator,
                embedder=HashEmbedder(),
                full=True,
                product=product,
            )
            ingest = _ingest_stats(stats)
            print(
                f"ingested people={stats.people} projects={stats.projects} "
                f"documents={stats.documents} chunks={stats.chunks}",
                flush=True,
            )
        llm = make_llm(getattr(args, "model", None))
        prefer_bge = _benchmark_reranker_preference(args)
        ablation = _ablation_config(args)
        for mode in modes:
            suffix = "unans" if mode == "unans" else "ans"
            out = Path(args.out or f"herb-{suffix}-answers.jsonl")
            herb_json = Path(args.herb_out or f"herb_{suffix}.json")
            started = time.perf_counter()
            rows = run_eval(
                questions_path=corpus,
                out_path=out,
                graph=graph,
                catalog=catalog,
                llm=llm,
                embedder=HashEmbedder(),
                limit=getattr(args, "limit", None),
                prefer_bge=prefer_bge,
                mode=mode,
                product=product,
                herb_out=herb_json,
                workers=getattr(args, "workers", None),
                ablation=ablation,
                sample_per_category=getattr(args, "sample_per_category", None),
            )
            elapsed_s = time.perf_counter() - started
            print(f"wrote {len(rows)} answers to {out}")
            report = score_herb_json(herb_json)
            score_path = Path(str(herb_json) + ".score.json")
            write_score_report(score_path, report)
            print(format_score_report(report))
            print(f"score file: {score_path}")
            _publish_run(
                args,
                report,
                answers=out,
                score_path=score_path,
                herb_out=herb_json,
                ingest=ingest,
                elapsed_s=elapsed_s,
                mode=mode,
            )
    finally:
        close_graph(graph, memory_path)
        catalog.close()
        allocator.close()
    if args.official:
        code = 0
        for mode in modes:
            suffix = "unans" if mode == "unans" else "ans"
            code = max(
                code,
                run_official_herb(
                    Path(args.herb_out or f"herb_{suffix}.json"),
                    model=getattr(args, "model", None),
                ),
            )
        return code
    return 0


def cmd_bench_score(args) -> int:
    answers = Path(args.answers)
    if args.benchmark == "erb":
        questions = Path(args.questions) if args.questions else FIXTURE_CORPUS / "questions.jsonl"
        report = score_erb(questions, answers)
    else:
        report = score_herb_json(answers)
    out = Path(args.out or str(answers) + ".score.json")
    write_score_report(out, report)
    print(format_score_report(report))
    print(f"score file: {out}")
    _publish_run(args, report, answers=answers, score_path=out)
    return 0


def cmd_bench_history(args) -> int:
    log_path = Path(args.log).expanduser().resolve() if args.log else default_runlog_path()
    report_path = Path(args.report).expanduser().resolve() if args.report else default_report_path()
    runs = load_runs(log_path)
    print(format_history_table(runs))
    if args.write:
        write_history_markdown(report_path, log_path=log_path)
        print(f"wrote {report_path}")
    print(f"run log: {log_path} ({len(runs)} runs)")
    return 0


def cmd_bench_record(args) -> int:
    score_path = Path(args.score).expanduser().resolve()
    report = load_score_report(score_path)
    flags = flags_from_args(args)
    flags["command"] = "herb" if report.benchmark == "herb" else "erb"
    record = record_score_file(
        score_path,
        flags=flags,
        answers=Path(args.answers).expanduser().resolve() if args.answers else None,
    )
    print(format_history_table(load_runs()))
    print(f"recorded {record['id']}")
    print(f"run log: {default_runlog_path()}")
    print(f"run history: {default_report_path()}")
    return 0


def register_bench(sub, common) -> None:
    bench = sub.add_parser("bench", help="Download datasets and run EnterpriseRAG-Bench / HERB eval+score")
    inner = bench.add_subparsers(dest="bench_command", required=True)

    setup = inner.add_parser(
        "setup",
        help="Clone HERB and fetch ERB questions + gold documents (not the 500k-doc dump)",
    )
    setup.add_argument("--bench-dir", default="")
    setup.add_argument(
        "--skip-docs",
        action="store_true",
        help="Skip gold-document download (questions and HERB clone still run)",
    )
    setup.set_defaults(func=cmd_bench_setup)

    quickstart = inner.add_parser(
        "quickstart",
        parents=[common],
        help="Install check: ingest the ERB fixture, answer with the extractive baseline, print a local score",
    )
    quickstart.add_argument("--out", default="")
    quickstart.add_argument(
        "--ablation",
        choices=ABLATION_CHOICES,
        default=AblationMode.COMBINED.value,
    )
    quickstart.set_defaults(func=cmd_bench_quickstart, no_record=True, smoke=True, bge=False)

    erb = inner.add_parser(
        "erb",
        parents=[common],
        help="Official 500-question ERB eval vs gold docs (not the 4-q fixture)",
    )
    erb.add_argument(
        "--smoke",
        action="store_true",
        help="Opt-in: bundled 4-question fixture instead of the official 500-question set",
    )
    erb.add_argument(
        "--full",
        action="store_true",
        help=(
            "Ingest every local document, not just expected_doc_ids. "
            f"Does not download the {ERB_FULL_CORPUS_DOCS:,}-doc dump (~1.2–1.4GB)."
        ),
    )
    erb.add_argument("--skip-ingest", action="store_true")
    erb.add_argument("--out", default="")
    erb.add_argument("--limit", type=int, default=None)
    erb.add_argument("--sample-per-category", type=int, default=None)
    erb.add_argument("--workers", type=int, default=None)
    erb.add_argument(
        "--ablation",
        choices=ABLATION_CHOICES,
        default=os.environ.get("ENTERPRISERAG_ABLATION", AblationMode.COMBINED.value),
        help="Retrieval/gating profile (default: combined; env: ENTERPRISERAG_ABLATION)",
    )
    erb.add_argument(
        "--bge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use BGE when available (default: auto; pass --no-bge for lexical reranking)",
    )
    erb.add_argument("--official", action="store_true", help="Also run Onyx metrics_based_eval (needs harness + LLM key)")
    erb.add_argument("--note", default="", help="Stored on this run in benchmark-runs.jsonl / benchmark.md")
    erb.add_argument(
        "--no-record",
        action="store_true",
        help="Print the score without appending benchmark-runs.jsonl or rewriting benchmark.md",
    )
    erb.set_defaults(func=cmd_bench_erb)

    herb = inner.add_parser(
        "herb",
        parents=[common],
        help="Official 30-product Salesforce HERB eval (not the ActionGenie fixture)",
    )
    herb.add_argument(
        "--smoke",
        action="store_true",
        help="Opt-in: bundled ActionGenie fixture instead of all 30 products",
    )
    herb.add_argument("--skip-ingest", action="store_true")
    herb.add_argument("--out", default="")
    herb.add_argument("--herb-out", default="")
    herb.add_argument("--limit", type=int, default=None)
    herb.add_argument("--sample-per-category", type=int, default=None)
    herb.add_argument("--workers", type=int, default=None)
    herb.add_argument(
        "--ablation",
        choices=ABLATION_CHOICES,
        default=os.environ.get("ENTERPRISERAG_ABLATION", AblationMode.COMBINED.value),
        help="Retrieval/gating profile (default: combined; env: ENTERPRISERAG_ABLATION)",
    )
    herb.add_argument(
        "--bge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use BGE when available (default: auto; pass --no-bge for lexical reranking)",
    )
    herb.add_argument(
        "--product",
        default="",
        help="Optional single product stem from the full 30-product set, e.g. ActionGenie",
    )
    herb.add_argument("--mode", choices=("ans", "unans", "both"), default="both")
    herb.add_argument(
        "--official",
        action="store_true",
        help="Also run Salesforce evaluate.py, judged by local Ollama (qwen2.5:3b by default)",
    )
    herb.add_argument("--note", default="", help="Stored on this run in benchmark-runs.jsonl / benchmark.md")
    herb.add_argument(
        "--no-record",
        action="store_true",
        help="Print the score without appending benchmark-runs.jsonl or rewriting benchmark.md",
    )
    herb.set_defaults(func=cmd_bench_herb)

    score = inner.add_parser("score", help="Score an existing answers file locally")
    score.add_argument("answers")
    score.add_argument("--benchmark", choices=("erb", "herb"), default="erb")
    score.add_argument("--questions", default="")
    score.add_argument("--out", default="")
    score.add_argument("--note", default="", help="Stored on this run in benchmark-runs.jsonl / benchmark.md")
    score.add_argument(
        "--no-record",
        action="store_true",
        help="Print the score without appending benchmark-runs.jsonl or rewriting benchmark.md",
    )
    score.set_defaults(func=cmd_bench_score)

    history = inner.add_parser(
        "history",
        help="Print every recorded bench run and rewrite the Run history section of benchmark.md",
    )
    history.add_argument("--log", default="", help="JSONL log path (default: benchmark-runs.jsonl)")
    history.add_argument("--report", default="", help="Markdown report path (default: benchmark.md)")
    history.add_argument(
        "--write",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rewrite benchmark.md run history (default: true; pass --no-write to only print)",
    )
    history.set_defaults(func=cmd_bench_history)

    record = inner.add_parser(
        "record",
        help="Append an existing *.score.json into the run log (for runs that predate auto-logging)",
    )
    record.add_argument("score", help="Path to a local *.score.json")
    record.add_argument("--answers", default="", help="Optional answers.jsonl / herb JSON that produced the score")
    record.add_argument("--smoke", action="store_true")
    record.add_argument("--product", default="")
    record.add_argument("--mode", choices=("ans", "unans", "both"), default="")
    record.add_argument("--limit", type=int, default=None)
    record.add_argument("--sample-per-category", type=int, default=None)
    record.add_argument("--full", action="store_true")
    record.add_argument("--bge", action="store_true")
    record.add_argument("--ablation", choices=ABLATION_CHOICES, default="")
    record.add_argument("--note", default="")
    record.set_defaults(func=cmd_bench_record, bench_command="record")
