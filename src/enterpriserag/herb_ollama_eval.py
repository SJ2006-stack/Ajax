"""Run Salesforce HERB evaluate.py against local Ollama instead of gpt-4o."""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


def _patch_herb_utils(code_dir: Path, model: str, base_url: str) -> None:
    sys.path.insert(0, str(code_dir))
    os.environ.setdefault("OPENAI_API_KEY", "ollama")
    os.environ["OPENAI_BASE_URL"] = base_url
    import openai
    import utils

    openai.api_key = "ollama"
    if hasattr(openai, "base_url"):
        openai.base_url = base_url

    original = utils.get_gpt4_response

    def get_gpt4_response(messages, model_name=model, temperature=0.00001, response_format="text"):
        del model_name
        return original(
            messages,
            model_name=model,
            temperature=temperature,
            response_format=response_format,
        )

    utils.get_gpt4_response = get_gpt4_response


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enterpriserag.herb_ollama_eval")
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "qwen2.5:3b"))
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
    )
    args = parser.parse_args(argv)
    code_dir = Path(args.code_dir).expanduser().resolve()
    evaluate = code_dir / "evaluate.py"
    if not evaluate.exists():
        print(f"missing {evaluate}", file=sys.stderr)
        return 1
    _patch_herb_utils(code_dir, args.model, args.base_url)
    sys.argv = [str(evaluate), "--output_file", str(Path(args.output_file).expanduser().resolve())]
    runpy.run_path(str(evaluate), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
