"""CLI tool for long-chapter Chinese webnovel de-AI rewriting via llama.cpp / vLLM / SGLang.

Examples:
    # 1. Dry-run Clean-Chunk splitting only (no model server required):
    python scripts/deai_novel.py --input examples/sample_ai_draft.txt --dry-run

    # 2. Rewrite via local llama-server (6GB VRAM, 129.9MB F16 GGUF LoRA):
    python scripts/deai_novel.py \
      --input examples/sample_ai_draft.txt \
      --output outputs/rewritten.txt \
      --base-url http://127.0.0.1:8080/v1 \
      --model qwen3.5-4b-novel-deai

    # 3. Rewrite via vLLM:
    python scripts/deai_novel.py \
      --input chapter01.txt \
      --output chapter01_deai.txt \
      --base-url http://127.0.0.1:8000/v1 \
      --model soiyu/Qwen3.5-4B-Novel-DeAI-v7.3 \
      --backend vllm
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean_chunk import count_non_ws, join_chunks, split_clean_chunks


DEFAULT_PROMPT_PATH = ROOT / "prompts" / "system_prompt_v73.txt"


def rewrite_chunk(
    client,
    model: str,
    system_prompt: str,
    chunk_text: str,
    backend: str,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> str:
    extra_body: dict = {
        "min_p": 0.0,
        "repetition_penalty": repetition_penalty,
    }
    if backend == "vllm":
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    elif backend == "llamacpp":
        # llama-server should also be launched with: --reasoning off --reasoning-budget 0
        extra_body["repeat_penalty"] = repetition_penalty
        extra_body.pop("repetition_penalty", None)

    max_tokens = max(512, int(len(chunk_text) * 1.9))
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chunk_text},
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )
    return (resp.choices[0].message.content or "").strip()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean-Chunk Chinese webnovel de-AI CLI for Qwen3.5-4B-Novel-DeAI-v7.3"
    )
    parser.add_argument("--input", "-i", required=True, help="Input .txt/.md chapter path")
    parser.add_argument("--output", "-o", help="Output path (prints to stdout if omitted)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible server URL")
    parser.add_argument("--api-key", default="EMPTY", help="API key (default: EMPTY)")
    parser.add_argument("--model", default="soiyu/Qwen3.5-4B-Novel-DeAI-v7.3", help="Model name")
    parser.add_argument(
        "--backend",
        choices=("llamacpp", "vllm", "openai"),
        default="llamacpp",
        help="Inference backend parameter profile (default: llamacpp)",
    )
    parser.add_argument("--prompt-file", default=str(DEFAULT_PROMPT_PATH), help="System prompt text file")
    parser.add_argument("--target-chars", type=int, default=320, help="Target non-WS chars per chunk")
    parser.add_argument("--max-chars", type=int, default=380, help="Hard max non-WS chars per chunk")
    parser.add_argument("--temperature", type=float, default=0.62, help="Recommended: 0.62 - 0.72")
    parser.add_argument("--top-p", type=float, default=0.90, help="Recommended: 0.90")
    parser.add_argument("--repetition-penalty", type=float, default=1.08, help="Recommended: 1.08")
    parser.add_argument("--dry-run", action="store_true", help="Only preview Clean-Chunk segmentation")
    args = parser.parse_args()

    in_path = pathlib.Path(args.input)
    raw = in_path.read_text(encoding="utf-8")
    chunks = split_clean_chunks(raw, target_chars=args.target_chars, max_chars=args.max_chars)
    if not chunks:
        print("Input file is empty.", file=sys.stderr)
        return 1

    print(
        f"[Clean-Chunk] {in_path.name}: {count_non_ws(raw)} chars -> {len(chunks)} chunks "
        f"(target={args.target_chars}, max={args.max_chars})",
        file=sys.stderr,
    )
    if args.dry_run:
        for c in chunks:
            preview = c.text.replace("\n", " / ")[:60]
            print(f"  Chunk #{c.index:02d} ({c.char_count:3d} chars): {preview}...")
        return 0

    try:
        from openai import OpenAI
    except ImportError:
        print("Please install dependencies first: pip install -r requirements.txt", file=sys.stderr)
        return 1

    system_prompt = pathlib.Path(args.prompt_file).read_text(encoding="utf-8").strip()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    rewritten: list[str] = []
    t0 = time.perf_counter()
    for c in chunks:
        ct0 = time.perf_counter()
        out = rewrite_chunk(
            client=client,
            model=args.model,
            system_prompt=system_prompt,
            chunk_text=c.text,
            backend=args.backend,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        ratio = count_non_ws(out) / max(1, c.char_count)
        dt = time.perf_counter() - ct0
        print(
            f"  [{c.index}/{len(chunks)}] {c.char_count} -> {count_non_ws(out)} chars "
            f"(ratio={ratio:.2f}, {dt:.2f}s)",
            file=sys.stderr,
        )
        rewritten.append(out)

    final_text = join_chunks(chunks, rewritten)
    total_dt = time.perf_counter() - t0
    print(f"[Done] {len(chunks)} chunks rewritten in {total_dt:.2f}s.", file=sys.stderr)

    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(final_text, encoding="utf-8")
        print(f"[Saved] {out_path}", file=sys.stderr)
    else:
        print(final_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
