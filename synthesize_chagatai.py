"""Create novel English–Chagatai pairs with BM25-retrieved translation examples."""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi
from tqdm import tqdm
from synthetic_pipeline import call_groq, load_dotenv, read_jsonl, write_checkpoint

def english_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.casefold())

def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()

def build_prompt(english: str, examples: list[dict[str, Any]]) -> str:
    lines = [
        "Translate the English sentence into classical Chagatai written in Arabic script.",
        "Return only Chagatai in Arabic script. Do not output English, transliteration, explanation, labels, or Markdown.",
        "Preserve meaning, tense, sentence count, and named entities. Use the examples for orthography and style; never copy them.",
        "", "Retrieved Chagatai–English examples:",
    ]
    for example in examples:
        lines.append(f"English: {example['tgt_text']}\nChagatai: {example['src_text']}")
    return "\n".join(lines + [
        "", "Now translate the following provided source; do not ask for another sentence.",
        f"<english_source>{english}</english_source>",
        "Output the Chagatai translation immediately, using Arabic script only.",
    ])

def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="synthetic_english_seeds.jsonl")
    parser.add_argument("--train", default="train.jsonl")
    parser.add_argument("--test", default="test.jsonl", help="Held-out split used only for duplicate prevention")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--base-url", default="https://api.groq.com")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--show-prompts", action="store_true")
    parser.add_argument("--show-responses", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError(f"{output} already exists; use --resume to continue it")
    seeds, train, test = read_jsonl(Path(args.seeds))[:args.limit], read_jsonl(Path(args.train)), read_jsonl(Path(args.test))
    pairs = [row for row in train if row.get("src_lang") == "chg_Arab" and row.get("tgt_lang") == "eng_Latn" and row.get("source_type") in {"sentence_literary", "sentence_didactic"}]
    bm25 = BM25Okapi([english_tokens(row["tgt_text"]) for row in pairs])
    known_english = {normalized(row["tgt_text"]) for row in train + test if row.get("tgt_lang") == "eng_Latn"}
    known_chagatai = {normalized(row["src_text"]) for row in train + test if row.get("src_lang") == "chg_Arab"}
    duplicated = [row["seed_id"] for row in seeds if normalized(row["english"]) in known_english]
    if duplicated:
        raise ValueError(f"English seeds duplicate train exactly: {', '.join(duplicated)}")
    previous = {row.get("seed_id"): row for row in read_jsonl(output)} if args.resume and output.exists() else {}
    completed = [previous[row["seed_id"]] for row in seeds if previous.get(row["seed_id"], {}).get("src_text")]
    output.parent.mkdir(parents=True, exist_ok=True)
    bar = tqdm(total=len(seeds), initial=len(completed), unit="pair", desc="synthesize")
    try:
        for seed in seeds:
            if previous.get(seed["seed_id"], {}).get("src_text"):
                continue
            examples = bm25.get_top_n(english_tokens(seed["english"]), pairs, n=min(args.k, len(pairs)))
            prompt = build_prompt(seed["english"], examples)
            if args.show_prompts: print(f"\n--- {seed['seed_id']} PROMPT ---\n{prompt}\n--- END PROMPT ---", file=sys.stderr)
            artifact: dict[str, Any] = {"seed_id": seed["seed_id"], "src_text": "", "tgt_text": seed["english"], "src_lang": "chg_Arab", "tgt_lang": "eng_Latn", "source_type": "synthetic_generated", "prompt": prompt, "retrieved_context_ids": [row.get("context_id") for row in examples], "retrieval": {"method": "BM25Okapi", "index": args.train, "k": args.k}, "model": args.model}
            try:
                last_error: Exception | None = None
                for validation_attempt in range(1, 3):
                    text, meta = call_groq(prompt, args.model, args.base_url, args.temperature, args.reasoning_effort, args.max_retries, args.retry_delay)
                    artifact["raw_model_output"] = text
                    text = re.sub(r"^\s*(?:Chagatai|Translation)\s*:\s*", "", text, flags=re.I).strip()
                    try:
                        if not re.search(r"[\u0600-\u06ff]", text): raise ValueError("response contains no Arabic-script Chagatai")
                        if normalized(text) in known_chagatai: raise ValueError("response duplicates a Chagatai train/test sentence exactly")
                    except ValueError as error:
                        last_error = error
                        continue
                    meta["validation_attempt"] = validation_attempt
                    artifact.update({"src_text": text, "generation": meta})
                    artifact.pop("raw_model_output", None)
                    break
                else:
                    raise last_error or RuntimeError("response validation failed")
                if args.show_responses: print(f"\n--- {seed['seed_id']} RESPONSE ---\n{text}\n--- END RESPONSE ---", file=sys.stderr)
            except Exception as error:
                artifact["generation_error"] = str(error); bar.write(f"FAILED {seed['seed_id']}: {error}")
            completed = [row for row in completed if row.get("seed_id") != seed["seed_id"]] + [artifact]
            write_checkpoint(output, completed); bar.update(1)
    except KeyboardInterrupt:
        bar.write(f"Paused. Checkpoint saved to {output}; continue with --resume."); raise
    finally: bar.close()
    print(f"Saved {sum(bool(row.get('src_text')) for row in completed)}/{len(completed)} novel synthetic Chagatai–English pairs to {output}")

if __name__ == "__main__":
    main()
