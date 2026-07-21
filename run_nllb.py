"""Run BekaBratan/nllb200-SmartInit-v5 locally on Chagatai → English pairs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from synthetic_pipeline import load_dotenv, read_jsonl, write_checkpoint


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="test.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="BekaBratan/nllb200-SmartInit-v5")
    parser.add_argument("--source-lang", default="chg_Arab")
    parser.add_argument("--target-lang", default="eng_Latn")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--include-words", action="store_true", help="Also evaluate single-word rows; off by default")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="cpu", help="CPU is the stable default on macOS; use mps only after a smoke test")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError(f"{output} already exists; use --resume to continue it")
    rows = [
        row for row in read_jsonl(Path(args.input))
        if row.get("src_lang") == args.source_lang and row.get("tgt_lang") == args.target_lang
        and (args.include_words or row.get("source_type") in {"sentence_literary", "sentence_didactic", "synthetic_generated"})
    ][:args.limit]
    if not rows:
        raise ValueError("No rows match --source-lang and --target-lang")
    token = os.environ.get("HF_TOKEN")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    print(f"Loading {args.model} on {device} …")
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=token, src_lang=args.source_lang, tgt_lang=args.target_lang)
    source_id = tokenizer.convert_tokens_to_ids(args.source_lang)
    target_id = tokenizer.convert_tokens_to_ids(args.target_lang)
    if source_id == tokenizer.unk_token_id or target_id == tokenizer.unk_token_id:
        raise ValueError(f"Model tokenizer does not support {args.source_lang} → {args.target_lang}")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, token=token).to(device).eval()
    forced_bos_token_id = target_id

    def record_id(row: dict) -> str | None:
        return row.get("context_id") or row.get("seed_id")
    previous = {row.get("record_id"): row for row in read_jsonl(output)} if args.resume and output.exists() else {}
    completed = [previous[record_id(row)] for row in rows if previous.get(record_id(row), {}).get("generated_tgt_text")]
    output.parent.mkdir(parents=True, exist_ok=True)
    bar = tqdm(total=len(rows), initial=len(completed), unit="sentence", desc="nllb")
    try:
        for row in rows:
            if previous.get(record_id(row), {}).get("generated_tgt_text"):
                continue
            inputs = tokenizer(row["src_text"], return_tensors="pt", truncation=True).to(device)
            with torch.inference_mode():
                generated_ids = model.generate(**inputs, forced_bos_token_id=forced_bos_token_id, max_new_tokens=args.max_new_tokens)
            prediction = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            artifact = {
                "record_id": record_id(row), "context_id": row.get("context_id"), "src_text": row["src_text"], "gold_tgt_text": row["tgt_text"],
                "generated_tgt_text": prediction, "model": args.model,
                "source_lang": args.source_lang, "target_lang": args.target_lang,
            }
            completed = [item for item in completed if item.get("record_id") != record_id(row)] + [artifact]
            write_checkpoint(output, completed)
            bar.update(1)
    except KeyboardInterrupt:
        bar.write(f"Paused. Checkpoint saved to {output}; continue with --resume.")
        raise
    finally:
        bar.close()
    print(f"Saved {len(completed)} NLLB predictions to {output}")


if __name__ == "__main__":
    main()
