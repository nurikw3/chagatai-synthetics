"""Evaluate generated Chagatai-to-Kazakh translations with BLEU, chrF++, and BERTScore."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from bert_score import score as bertscore
from sacrebleu import corpus_bleu, corpus_chrf

from experiment_store import connect, save_metrics, save_pair, save_prediction, start_run


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score_variant(rows: list[dict[str, Any]], variant: str | None, bertscore_model: str) -> dict[str, Any]:
    hypotheses: list[str] = []
    references: list[str] = []
    for row in rows:
        prediction = row.get("generated_tgt_text") if variant is None else row.get("variants", {}).get(variant, {}).get("generated_tgt_text")
        reference = row.get("gold_tgt_text")
        if isinstance(prediction, str) and prediction.strip() and isinstance(reference, str) and reference.strip():
            hypotheses.append(prediction.strip())
            references.append(reference.strip())
    if not hypotheses:
        label = f"variant {variant}" if variant else "input"
        raise ValueError(f"No generated_tgt_text values found for {label}")

    # chrF++ is chrF with word n-grams enabled (word_order=2).
    bleu = corpus_bleu(hypotheses, [references], tokenize="intl").score
    chrfpp = corpus_chrf(hypotheses, [references], word_order=2).score
    _, _, f1 = bertscore(hypotheses, references, model_type=bertscore_model, lang="en", rescale_with_baseline=False, verbose=True)
    return {
        "examples_scored": len(hypotheses),
        "examples_skipped": len(rows) - len(hypotheses),
        "bleu": round(bleu, 4),
        "chrfpp": round(chrfpp, 4),
        "bertscore_f1": round(float(f1.mean()) * 100, 4),
        "bertscore_model": bertscore_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL produced by generate or ab-generate")
    parser.add_argument("--output", required=True, help="Where to write the metric JSON")
    parser.add_argument("--bertscore-model", default="xlm-roberta-large", help="Multilingual encoder for Kazakh")
    parser.add_argument("--db", default="data/experiments.sqlite")
    parser.add_argument("--mlflow-experiment", default="synthetic-chagatai")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} already exists; choose another path or pass --overwrite")
    rows = read_jsonl(Path(args.input))
    variants = sorted({variant for row in rows for variant in row.get("variants", {})})
    metrics: dict[str, Any] = {
        "input": args.input,
        "metrics": {"BLEU": "sacreBLEU corpus BLEU, intl tokenizer", "chrF++": "sacreBLEU chrF word_order=2", "BERTScore": "F1 × 100"},
    }
    if variants:
        metrics["variants"] = {variant: score_variant(rows, variant, args.bertscore_model) for variant in variants}
    else:
        metrics["result"] = score_variant(rows, None, args.bertscore_model)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    run_id = uuid.uuid4().hex
    values = metrics.get("result") or {f"{variant}_{metric}": value for variant, result in metrics.get("variants", {}).items() for metric, value in result.items() if isinstance(value, (int, float))}
    numeric_values = {key: value for key, value in values.items() if isinstance(value, (int, float))}
    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=f"evaluate-{run_id[:8]}"):
        mlflow.log_params({"input": args.input, "bertscore_model": args.bertscore_model, "examples": len(rows)})
        mlflow.log_metrics(numeric_values)
        mlflow.log_dict(metrics, "metrics.json")
        translation_table = [
            {
                "record_id": row.get("record_id") or row.get("seed_id") or row.get("context_id") or f"row-{index}",
                "chagatai_synthetic": row.get("src_text", ""),
                "english_seed": row.get("gold_tgt_text") or row.get("tgt_text", ""),
                "english_nllb": row.get("generated_tgt_text", ""),
                "model": row.get("model", "unknown"),
            }
            for index, row in enumerate(rows)
        ]
        mlflow.log_table(pd.DataFrame(translation_table), "translations.json")
        with connect(args.db) as database:
            start_run(database, run_id, "evaluation", "nllb-or-groq", {"input": args.input, "bertscore_model": args.bertscore_model})
            save_metrics(database, run_id, numeric_values)
            for index, row in enumerate(rows):
                pair_id = row.get("record_id") or row.get("seed_id") or row.get("context_id") or f"row-{index}"
                reference = row.get("gold_tgt_text") or row.get("tgt_text", "")
                prediction = row.get("generated_tgt_text", "")
                save_pair(database, {"pair_id": pair_id, "run_id": run_id, "source_text": row.get("src_text", ""), "target_text": reference, "source_lang": row.get("src_lang", "chg_Arab"), "target_lang": row.get("tgt_lang", "eng_Latn"), "source_type": row.get("source_type", "evaluation"), "prompt": row.get("prompt"), "retrieval_json": json.dumps(row.get("retrieval"), ensure_ascii=False), "status": "evaluated", "error": None})
                if prediction:
                    save_prediction(database, run_id, pair_id, row.get("model", "unknown"), prediction, {})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
