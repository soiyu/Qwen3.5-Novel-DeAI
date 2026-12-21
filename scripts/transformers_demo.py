"""Hugging Face Transformers inference demo for Qwen3.5-4B-Novel-DeAI-v7.3.

Important Qwen3.5 pitfall:
Always use `Qwen3_5ForConditionalGeneration` (NOT `AutoModelForCausalLM`) when loading
standalone PEFT LoRA weights onto `Qwen/Qwen3.5-4B`, otherwise LoRA module keys will be
silently skipped and output will degrade back to the un-tuned base model.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean_chunk import join_chunks, split_clean_chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Transformers inference demo for Qwen3.5-4B-Novel-DeAI-v7.3")
    parser.add_argument("--model-id", default="soiyu/Qwen3.5-4B-Novel-DeAI-v7.3")
    parser.add_argument("--lora-subfolder", default="", help="Set to 'lora' if loading PEFT adapter onto base Qwen/Qwen3.5-4B")
    parser.add_argument("--input", "-i", default=str(ROOT / "examples" / "sample_ai_draft.txt"))
    parser.add_argument("--temperature", type=float, default=0.62)
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    system_prompt = (ROOT / "prompts" / "system_prompt_v73.txt").read_text(encoding="utf-8").strip()
    draft = pathlib.Path(args.input).read_text(encoding="utf-8")
    chunks = split_clean_chunks(draft)

    if args.lora_subfolder:
        from peft import PeftModel

        base_id = "Qwen/Qwen3.5-4B"
        tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
        base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base_model, args.model_id, subfolder=args.lora_subfolder).eval()
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        ).eval()

    rewritten: list[str] = []
    for chunk in chunks:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chunk.text},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=640,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.90,
                repetition_penalty=1.08,
            )
        gen = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        rewritten.append(gen)

    print(join_chunks(chunks, rewritten))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
