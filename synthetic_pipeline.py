"""BM25-ICL pipeline for Chagatai (Arabic) to Kazakh (Cyrillic) translation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from groq import Groq
from rank_bm25 import BM25Okapi
from tqdm import tqdm


VARIANT_MAP = {"\u06cc": "\u064a", "\u06a9": "\u0643", "\u0629": "\u0647", "\u06d5": "\u0647"}
PUNCTUATION = ".,!?«»\"()';:،؛"
AMBIGUOUS_LETTERS = {
    "ا": "a/e/ä at word-start; often unwritten mid/end-word",
    "آ": "a/ā, word-initial, usually Arabic/Persian loanwords",
    "ب": "b or p", "ح": "h (Arabic loanword)", "خ": "kh (Arabic/Persian loanword)",
    "ذ": "z (Arabic loanword)", "ض": "z (Arabic loanword)", "ظ": "z (Arabic loanword)",
    "ج": "j (loanword) or ch (Turkic word)", "چ": "ch", "ة": "t (word-final loanword)",
    "ع": "ayn, often silent/vowel-coloring", "غ": "gh", "ك": "k, g, or ng depending on position",
    "ڭ": "ng", "و": "o/ö/u/ü/w", "ه": "final a or h in loanwords", "ى": "ı/i or y", "ي": "ı/i or y",
}


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE settings without overriding exported environment variables."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def canonicalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for source, replacement in VARIANT_MAP.items():
        text = text.replace(source, replacement)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [canonicalize(token.strip(PUNCTUATION)) for token in text.split() if token.strip(PUNCTUATION)]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_dictionary(path: Path) -> dict[str, str]:
    dictionary: dict[str, str] = {}
    for row in read_jsonl(path):
        if row.get("source_type") == "word" and row.get("tgt_lang") == "kaz_Cyrl" and row.get("src_text"):
            dictionary.setdefault(canonicalize(row["src_text"]), row["tgt_text"])
    return dictionary


def load_grammar(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8") as stream:
        return {canonicalize(row["chg_Arab"]): row for row in csv.DictReader(stream)}


@dataclass
class Retriever:
    examples: list[dict[str, Any]]
    bm25: BM25Okapi
    document_frequency: Counter[str]

    @classmethod
    def from_train(cls, path: Path, target_language: str) -> "Retriever":
        examples = [
            row for row in read_jsonl(path)
            if row.get("src_lang") == "chg_Arab" and row.get("tgt_lang") == target_language
            and row.get("source_type") in {"sentence_literary", "sentence_didactic"}
            and len(tokenize(row["src_text"])) >= 3
        ]
        if not examples:
            raise ValueError(f"No usable {target_language} sentence examples in {path}")
        tokenized = [tokenize(row["src_text"]) for row in examples]
        return cls(examples=examples, bm25=BM25Okapi(tokenized), document_frequency=Counter(token for row in tokenized for token in set(row)))

    def search(self, query: str, k: int) -> list[dict[str, Any]]:
        # BM25's stable order is deterministic for an unchanged training file.
        ranked = self.bm25.get_top_n(tokenize(query), self.examples, n=min(k, len(self.examples)))
        return ranked

    def protected_tokens(self, source_text: str, grammar: dict[str, dict[str, str]], dictionary: dict[str, str]) -> set[str]:
        """Repeated long non-grammar tokens are likely names/titles, not dictionary lemmas."""
        tokens = tokenize(source_text)
        base_protected = {
            token for token in tokenize(source_text)
            if len(token) >= 4 and token not in grammar and self.document_frequency[token] >= 2
        }
        protected = set(base_protected)
        # A title/name immediately adjoining a repeated proper name is also unsafe
        # to replace with a generic one-word dictionary gloss.
        for index, token in enumerate(tokens):
            neighbours = tokens[max(0, index - 1): index + 2]
            if token in dictionary and token not in grammar and any(item in base_protected for item in neighbours):
                protected.add(token)
        return protected


def build_prompt(
    source_text: str,
    examples: Iterable[dict[str, Any]],
    dictionary: dict[str, str],
    grammar: dict[str, dict[str, str]],
    variant: str = "B",
    protected_tokens: set[str] | None = None,
) -> str:
    lines = [
        "Translate Chagatai written in Arabic script into natural Kazakh in Cyrillic.",
        "Return only the Kazakh translation. Use Kazakh Cyrillic and punctuation only: never leave Arabic-script tokens in the output. Do not add notes, labels, or Markdown.",
    ]
    protected_tokens = protected_tokens or set()
    if variant == "B2":
        lines.append("Preserve proper names, titles, ethnonyms, and place names; do not translate them as ordinary words. If uncertain, use a consistent Kazakh Cyrillic transliteration. Do not invent a meaning.")
    # A is the BM25-only baseline. B and B2 change only the extra dynamic knowledge.
    if variant == "B":
        rules = [(char, reading) for char, reading in AMBIGUOUS_LETTERS.items() if char in source_text]
        if rules:
            lines.extend(["", "Relevant letter readings:", *[f"{char}: {reading}" for char, reading in rules]])

        words = tokenize(source_text)
        hits = [(word, dictionary[word]) for word in dict.fromkeys(words) if word in dictionary]
        if hits:
            lines.extend(["", "Known word translations:", *[f"{word} = {meaning}" for word, meaning in hits]])

        grammar_hits = [grammar[word] for word in dict.fromkeys(words) if word in grammar]
        if grammar_hits:
            lines.append("\nRelevant grammar particles and suffixes:")
            lines.extend(f"{row['chg_Arab']} = {row['gloss_en']} -> {row['kaz_equivalent']}" for row in grammar_hits)

    if variant == "B2":
        words = tokenize(source_text)
        # Unlike B, B2 does not turn likely names/titles into a literal dictionary translation.
        hits = [(word, dictionary[word]) for word in dict.fromkeys(words) if word in dictionary and word not in protected_tokens]
        if hits:
            lines.extend(["", "Possible lexical hints (use only when the token is not a name or title):", *[f"{word} ≈ {meaning}" for word, meaning in hits]])
        if protected_tokens:
            lines.extend(["", "Tokens to preserve or transliterate rather than translate literally:", ", ".join(sorted(protected_tokens))])
        grammar_hits = [grammar[word] for word in dict.fromkeys(words) if word in grammar]
        if grammar_hits:
            lines.append("\nRelevant grammar particles and suffixes:")
            lines.extend(f"{row['chg_Arab']} = {row['gloss_en']} -> {row['kaz_equivalent']}" for row in grammar_hits)

    lines.extend(["", "Retrieved translation examples:"])
    for example in examples:
        lines.append(f"Chagatai: {example['src_text']}\nKazakh: {example['tgt_text']}")
    lines.extend(["", f"Chagatai: {source_text}", "Kazakh:"])
    return "\n".join(lines)


def call_groq(prompt: str, model: str, base_url: str, temperature: float, reasoning_effort: str, max_retries: int, retry_delay: float) -> tuple[str, dict[str, Any]]:
    api_key = os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY (or OPENAI_API_KEY) is required for generate mode")
    client = Groq(api_key=api_key, base_url=base_url)
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 2):
        try:
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            choice = response.choices[0]
            content = choice.message.content
            if not content or not content.strip():
                raise RuntimeError(f"empty completion (finish_reason={choice.finish_reason!r})")
            usage = response.usage
            return content.strip(), {"finish_reason": choice.finish_reason, "attempt": attempt, "usage": usage.model_dump() if usage else None}
        except Exception as error:
            last_error = error
            if attempt <= max_retries:
                time.sleep(retry_delay * (2 ** (attempt - 1)))
    raise RuntimeError(f"Groq request failed after {max_retries + 1} attempts: {last_error}")


def write_checkpoint(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def is_complete(artifact: dict[str, Any], variants: tuple[str, ...]) -> bool:
    if "variants" in artifact:
        return all(artifact["variants"].get(variant, {}).get("generated_tgt_text", "").strip() for variant in variants)
    return bool(artifact.get("generated_tgt_text", "").strip())


def run(args: argparse.Namespace) -> None:
    output = Path(args.output)
    if output.exists() and not (args.overwrite or args.resume):
        raise FileExistsError(f"{output} already exists; choose another path or pass --overwrite")
    if args.overwrite and args.resume:
        raise ValueError("Choose either --overwrite or --resume, not both")
    target_rows = [
        row for row in read_jsonl(Path(args.input))
        if row.get("src_lang") == "chg_Arab" and row.get("tgt_lang") == "kaz_Cyrl"
        and row.get("source_type") in {"sentence_literary", "sentence_didactic"}
    ][:args.limit]
    if not target_rows:
        raise ValueError("No Chagatai-to-Kazakh sentence rows matched the input")
    retriever = Retriever.from_train(Path(args.train), "kaz_Cyrl")
    dictionary, grammar = load_dictionary(Path(args.dictionary)), load_grammar(Path(args.grammar))
    output.parent.mkdir(parents=True, exist_ok=True)
    variants = ("A", "B", "B2") if args.command.startswith("abc-") else (("A", "B") if args.command.startswith("ab-") else (args.variant,))
    prior = {row.get("context_id"): row for row in read_jsonl(output)} if args.resume and output.exists() else {}
    completed: list[dict[str, Any]] = []
    for row in target_rows:
        saved = prior.get(row.get("context_id"))
        if saved and is_complete(saved, variants):
            completed.append(saved)
    progress = tqdm(total=len(target_rows), initial=len(completed), unit="sentence", desc=args.command)
    try:
        for row in target_rows:
            existing = prior.get(row.get("context_id"))
            if existing and is_complete(existing, variants):
                continue
            examples = retriever.search(row["src_text"], args.k)
            protected_tokens = retriever.protected_tokens(row["src_text"], grammar, dictionary)
            artifact = existing or {
                "context_id": row.get("context_id"), "src_text": row["src_text"], "gold_tgt_text": row.get("tgt_text"),
                "retrieved_context_ids": [item.get("context_id") for item in examples],
                "retrieval": {"method": "BM25Okapi", "index": str(args.train), "k": args.k},
            }
            if len(variants) == 1:
                variant = variants[0]
                prompt = build_prompt(row["src_text"], examples, dictionary, grammar, variant, protected_tokens)
                artifact.update({"variant": variant, "prompt": prompt})
                targets = [(variant, artifact, prompt)]
            else:
                artifact["variants"] = artifact.get("variants", {})
                targets = []
                for variant in variants:
                    prompt = build_prompt(row["src_text"], examples, dictionary, grammar, variant, protected_tokens)
                    result = artifact["variants"].get(variant, {"prompt": prompt})
                    result["prompt"] = prompt
                    artifact["variants"][variant] = result
                    targets.append((variant, result, prompt))
            for variant, result, prompt in targets:
                if args.command not in {"generate", "ab-generate", "abc-generate"} or result.get("generated_tgt_text", "").strip():
                    continue
                if args.show_prompts:
                    print(f"\n--- {row.get('context_id')} / {variant} PROMPT ---\n{prompt}\n--- END PROMPT ---", file=sys.stderr)
                try:
                    generated, metadata = call_groq(prompt, args.model, args.base_url, args.temperature, args.reasoning_effort, args.max_retries, args.retry_delay)
                    result.update({"model": args.model, "generated_tgt_text": generated, "generation": metadata})
                    result.pop("generation_error", None)
                    if args.show_responses:
                        print(f"\n--- {row.get('context_id')} / {variant} RESPONSE ---\n{generated}\n--- END RESPONSE ---", file=sys.stderr)
                except RuntimeError as error:
                    result["generation_error"] = str(error)
                    progress.write(f"FAILED {row.get('context_id')} / {variant}: {error}")
            completed = [item for item in completed if item.get("context_id") != row.get("context_id")] + [artifact]
            write_checkpoint(output, completed)
            progress.update(1)
    except KeyboardInterrupt:
        progress.write(f"Paused. Checkpoint saved to {output}. Resume with --resume.")
        raise
    finally:
        progress.close()
    failures = sum(not is_complete(item, variants) for item in completed) if args.command in {"generate", "ab-generate", "abc-generate"} else 0
    print(f"Saved {len(completed)} {args.command} artifacts to {output}; incomplete rows: {failures}")


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("prompts", "generate", "ab-prompts", "ab-generate", "abc-prompts", "abc-generate"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--input", default="test.jsonl")
        subparser.add_argument("--train", default="train.jsonl")
        subparser.add_argument("--dictionary", default="consolidated.jsonl")
        subparser.add_argument("--grammar", default="suffix_particle_table.csv")
        subparser.add_argument("--output", required=True)
        subparser.add_argument("--k", type=int, default=5)
        subparser.add_argument("--limit", type=int, default=20)
        subparser.add_argument("--overwrite", action="store_true")
        subparser.add_argument("--resume", action="store_true", help="Continue an interrupted run from --output")
        if command in {"prompts", "generate"}:
            subparser.add_argument("--variant", choices=("A", "B", "B2"), default="B2")
        if command in {"generate", "ab-generate", "abc-generate"}:
            subparser.add_argument("--model", default=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"))
            subparser.add_argument("--base-url", default=os.environ.get("GROQ_BASE_URL", "https://api.groq.com"))
            subparser.add_argument("--temperature", type=float, default=0.2)
            subparser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="low")
            subparser.add_argument("--max-retries", type=int, default=3)
            subparser.add_argument("--retry-delay", type=float, default=1.0)
            subparser.add_argument("--show-prompts", action="store_true")
            subparser.add_argument("--show-responses", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
