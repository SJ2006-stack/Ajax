from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from enterpriserag.bench import ABLATION_CHOICES, register_bench
from enterpriserag.eval_run import run_eval
from enterpriserag.graph_store import MemoryGraph
from enterpriserag.hydra_client import HydraClient
from enterpriserag.ids import IdAllocator
from enterpriserag.ingest.writer import ingest_corpus
from enterpriserag.llm import CloudLlmError, make_llm
from enterpriserag.pipeline import answer_question
from enterpriserag.schema import AblationConfig, AblationMode
from enterpriserag.stores import HashEmbedder, LocalCatalog

FIXTURE_CORPUS = Path(__file__).resolve().parent / "fixtures" / "corpus"
FIXTURE_HERB = Path(__file__).resolve().parent / "fixtures" / "herb"


def _data_dir(raw: str) -> Path:
    return Path(raw).expanduser().resolve()


def _graph(
    uri: str,
    token: str,
    database: str,
    memory: bool,
    data_dir: Path,
    consistency: str,
    routed: bool,
):
    memory_path = data_dir / "memory_graph.json"
    if memory or not token:
        return MemoryGraph.load(memory_path), memory_path
    return (
        HydraClient(
            uri=uri,
            token=token,
            database=database,
            consistency=consistency,
            routed=routed,
            bookmark_path=data_dir / "hydra_bookmarks.json",
        ),
        None,
    )


def _close_graph(graph, memory_path: Path | None) -> None:
    if memory_path is not None and isinstance(graph, MemoryGraph):
        graph.save(memory_path)
    graph.close()


def _open_stores(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    allocator = IdAllocator.open(data_dir / "ids.sqlite")
    catalog = LocalCatalog.open(data_dir / "catalog.sqlite")
    return allocator, catalog


def cmd_ingest(args: argparse.Namespace) -> int:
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
    llm = make_llm(getattr(args, "model", None)) if args.resolve_llm else None
    embedder = HashEmbedder()
    stats = ingest_corpus(
        corpus=Path(args.corpus),
        graph=graph,
        catalog=catalog,
        allocator=allocator,
        embedder=embedder,
        llm=llm,
        full=args.full,
        authority_path=Path(args.authority) if args.authority else None,
        product=getattr(args, "product", None) or None,
    )
    print(
        f"ingested people={stats.people} projects={stats.projects} "
        f"documents={stats.documents} chunks={stats.chunks} facts={stats.facts} "
        f"rels={stats.relationships}"
    )
    _close_graph(graph, memory_path)
    catalog.close()
    allocator.close()
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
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
    llm = make_llm(getattr(args, "model", None))
    rows = run_eval(
        questions_path=Path(args.questions),
        out_path=Path(args.out),
        graph=graph,
        catalog=catalog,
        llm=llm,
        embedder=HashEmbedder(),
        limit=args.limit,
        prefer_bge=args.bge,
        mode=getattr(args, "mode", "ans"),
        product=getattr(args, "product", None) or None,
        herb_out=Path(args.herb_out) if getattr(args, "herb_out", "") else None,
        workers=getattr(args, "workers", None),
        ablation=AblationConfig(args.ablation),
        sample_per_category=args.sample_per_category,
    )
    abstained = sum(1 for row in rows if row.abstained)
    print(f"wrote {len(rows)} answers to {args.out} (abstained={abstained})")
    _close_graph(graph, memory_path)
    catalog.close()
    allocator.close()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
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
    row = answer_question(
        question=args.question,
        graph=graph,
        catalog=catalog,
        llm=make_llm(getattr(args, "model", None)),
        embedder=HashEmbedder(),
        question_id="adhoc",
    )
    print(row.answer)
    if row.document_ids:
        print("citations:", ", ".join(row.document_ids))
    _close_graph(graph, memory_path)
    catalog.close()
    allocator.close()
    return 0


def _common_flags() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default=".data")
    common.add_argument("--uri", default=os.environ.get("HYDRA_BOLT_URI", "bolt://127.0.0.1:7687"))
    common.add_argument("--token", default=os.environ.get("HYDRA_AUTH_TOKEN", ""))
    common.add_argument("--database", default="default")
    common.add_argument(
        "--consistency",
        choices=("causal", "strong"),
        default=os.environ.get("HYDRA_CONSISTENCY", "causal"),
        help="HydraDB read mode: causal waits on bookmarks; strong refreshes from object storage",
    )
    common.add_argument(
        "--routed",
        action="store_true",
        help="Use neo4j:// so NotCellWriter can refresh routing (not fencing)",
    )
    common.add_argument(
        "--memory",
        action="store_true",
        help="Use in-memory graph instead of HydraDB",
    )
    common.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", "qwen2.5:3b"),
        help="Local Ollama model tag (default: qwen2.5:3b). Pass extractive for the offline baseline.",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _common_flags()
    parser = argparse.ArgumentParser(prog="enterpriserag")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser(
        "ingest",
        parents=[common],
        help="Ingest EnterpriseRAG-Bench or Salesforce HERB into HydraDB + local indexes",
    )
    ingest.add_argument("--corpus", required=True)
    ingest.add_argument("--full", action="store_true")
    ingest.add_argument("--resolve-llm", action="store_true")
    ingest.add_argument("--authority", default="")
    ingest.add_argument(
        "--product",
        default="",
        help="HERB only: ingest a single product JSON stem (e.g. ActionGenie)",
    )
    ingest.set_defaults(func=cmd_ingest)

    fixture = sub.add_parser(
        "ingest-fixture",
        parents=[common],
        help="Ingest the tiny bundled EnterpriseRAG-Bench fixture corpus",
    )
    fixture.set_defaults(func=cmd_ingest, corpus=str(FIXTURE_CORPUS), full=True, resolve_llm=False, authority="", product="")

    herb_fixture = sub.add_parser(
        "ingest-herb-fixture",
        parents=[common],
        help="Ingest the tiny bundled HERB fixture corpus",
    )
    herb_fixture.set_defaults(
        func=cmd_ingest,
        corpus=str(FIXTURE_HERB),
        full=True,
        resolve_llm=False,
        authority="",
        product="",
    )

    evaluate = sub.add_parser(
        "eval",
        parents=[common],
        help="Answer questions.jsonl or a HERB data directory",
    )
    evaluate.add_argument("--questions", required=True)
    evaluate.add_argument("--out", default="answers.jsonl")
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--sample-per-category", type=int, default=None)
    evaluate.add_argument("--workers", type=int, default=None)
    evaluate.add_argument("--bge", action="store_true")
    evaluate.add_argument(
        "--ablation",
        choices=ABLATION_CHOICES,
        default=os.environ.get("ENTERPRISERAG_ABLATION", AblationMode.COMBINED.value),
    )
    evaluate.add_argument(
        "--mode",
        choices=("ans", "unans"),
        default="ans",
        help="HERB only: answerable vs unanswerable split",
    )
    evaluate.add_argument(
        "--product",
        default="",
        help="HERB only: evaluate questions for one product stem",
    )
    evaluate.add_argument(
        "--herb-out",
        default="",
        help="Write Salesforce HERB evaluate.py JSON (question/answer/ground_truth lists)",
    )
    evaluate.set_defaults(func=cmd_eval)

    register_bench(sub, common)

    ask = sub.add_parser("ask", parents=[common], help="Answer a single question")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CloudLlmError as exc:
        print(f"cloud LLM error: {exc}", file=sys.stderr)
        return 1
