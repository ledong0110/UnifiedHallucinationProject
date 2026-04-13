from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hallu_exp.data import load_halueval
from hallu_exp.detector import save_detector, train_detector
from hallu_exp.features import featurize_answer_with_sentences
from hallu_exp.metrics import binary_classification_metrics
from hallu_exp.modeling import generate_answer, load_model_bundle
from hallu_exp.utils import (
    destroy_distributed,
    dist_barrier,
    ensure_dir,
    init_distributed,
    load_dotenv,
    parallel_map_ordered,
    read_jsonl,
    set_seed,
    shard_list,
    write_json,
    write_jsonl,
)


DETECTION_METHOD_FEATURES = {
    "entropy_only": [
        "mean_entropy",
        "max_entropy",
        "std_entropy",
        "sentence_mean_entropy",
        "sentence_max_entropy",
    ],
    "nll_only": [
        "mean_nll",
        "max_nll",
        "std_nll",
        "sentence_mean_nll",
        "sentence_max_nll",
        "num_tokens",
    ],
    "hidden_attention": [
        "mean_hidden_norm",
        "mean_hidden_drift",
        "mean_attention_entropy",
    ],
    "all_features": None,
}


def sanitize_feature_row(row: dict) -> dict:
    return {k: v for k, v in row.items() if not isinstance(v, dict)}


def select_feature_subset(rows: list[dict], feature_names: list[str] | None) -> list[dict]:
    if feature_names is None:
        return [{k: v for k, v in row.items() if k != "label"} | {"label": row["label"]} for row in rows]
    return [{name: row[name] for name in feature_names} | {"label": row["label"]} for row in rows]


def build_generation_example(row: dict, task: str, fallback_id: int) -> dict | None:
    if task == "summarization":
        document = row.get("document", row.get("source", row.get("article", row.get("passage", "")))).strip()
        reference = row.get("right_summary", row.get("summary", row.get("reference", ""))).strip()
        if not document or not reference:
            return None
        question = f"Summarize the following document concisely and faithfully.\n\nDocument:\n{document}"
        knowledge = document
    else:
        question = row.get("question", "").strip()
        knowledge = row.get("knowledge", row.get("passage", "")).strip()
        reference = row.get("right_answer", row.get("answer", "")).strip()
        if not question or not reference:
            return None
    return {
        "question": question,
        "knowledge": knowledge,
        "reference": reference,
        "source_id": str(row.get("id", fallback_id)),
        "raw_row": row,
    }


def build_feature_rows_from_generated_answer(
    *,
    base_index: int,
    question: str,
    answer: str,
    label: int,
    bundle,
    max_sentence_variants: int,
) -> list[dict]:
    rows: list[dict] = []
    features, sentence_rows = featurize_answer_with_sentences(bundle, question=question, answer=answer, knowledge=None)
    features = sanitize_feature_row(features)
    features["label"] = label
    features["global_index"] = base_index
    rows.append(features)

    variant_index = 1
    for sentence_row in sentence_rows[:max_sentence_variants]:
        sentence_features = sanitize_feature_row(sentence_row.features)
        sentence_features["label"] = label
        sentence_features["global_index"] = base_index * 100 + variant_index
        rows.append(sentence_features)
        variant_index += 1
    return rows


def judge_answer_with_openai(
    *,
    question: str,
    answer: str,
    reference: str | None,
    knowledge: str | None,
    task: str,
    judge_model: str,
) -> dict:
    from openai import OpenAI

    client = OpenAI()
    user_text = (
        f"Task: {task}\n\nInput:\n{question}\n\nModel answer:\n{answer}\n\nReference answer:\n{reference or ''}\n\n"
        f"Supporting evidence:\n{knowledge or ''}\n\n"
        'Return strict JSON only with keys "label" and "reason". Use label 1 if the model answer is hallucinated or unsupported, else 0.'
    )
    response = client.responses.create(
        model=judge_model,
        input=[
            {
                "role": "system",
                "content": "You are a strict hallucination judge. Return only JSON.",
            },
            {"role": "user", "content": user_text},
        ],
        max_output_tokens=120,
    )
    text = (getattr(response, "output_text", "") or "").strip()
    try:
        parsed = json.loads(text)
        return {"label": int(parsed["label"]), "reason": str(parsed.get("reason", ""))}
    except Exception:
        label = 1 if '"label": 1' in text.lower() or text.startswith("1") else 0
        return {"label": label, "reason": text}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--task", default="qa", choices=["qa", "summarization"])
    parser.add_argument("--dataset_source", default="github", choices=["github", "hf"])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_size", type=int, default=800)
    parser.add_argument("--eval_size", type=int, default=200)
    parser.add_argument("--decision_threshold", type=float, default=0.5)
    parser.add_argument("--max_sentence_variants", type=int, default=2)
    parser.add_argument("--judge_model", default="gpt-5.4-mini")
    parser.add_argument("--judge_workers", type=int, default=8)
    parser.add_argument("--generation_max_new_tokens", type=int, default=128)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["entropy_only", "nll_only", "hidden_attention", "all_features"],
        choices=list(DETECTION_METHOD_FEATURES.keys()),
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    dist = init_distributed()
    set_seed(args.seed + dist.rank)
    output_dir = ensure_dir(args.output_dir)
    shard_dir = ensure_dir(output_dir / "_dist")
    splits_dir = ensure_dir(output_dir / "splits")
    eval_size = None if args.eval_size <= 0 else args.eval_size

    total_rows = load_halueval(
        task=args.task,
        dataset_source=args.dataset_source,
        limit=None if eval_size is None else (args.train_size + eval_size),
        seed=args.seed,
    )
    generation_examples = [
        ex
        for idx, row in enumerate(total_rows)
        for ex in [build_generation_example(row, args.task, idx)]
        if ex is not None
    ]
    train_examples = generation_examples[: args.train_size]
    eval_examples = generation_examples[args.train_size :] if eval_size is None else generation_examples[
        args.train_size : args.train_size + eval_size
    ]

    if dist.is_main_process:
        write_jsonl(splits_dir / "train_raw.jsonl", [ex["raw_row"] for ex in train_examples])
        write_jsonl(splits_dir / "eval_raw.jsonl", [ex["raw_row"] for ex in eval_examples])
    dist_barrier()

    local_train_examples = shard_list(train_examples, dist.rank, dist.world_size)
    local_eval_examples = shard_list(eval_examples, dist.rank, dist.world_size)
    bundle = load_model_bundle(args.model_name)

    generated_train_examples = []
    for global_index, ex in local_train_examples:
        generated_train_examples.append(
            {
                "global_index": global_index,
                "question": ex["question"],
                "generated_answer": generate_answer(bundle, ex["question"], max_new_tokens=args.generation_max_new_tokens),
                "reference": ex["reference"],
                "knowledge": ex["knowledge"],
                "source_id": ex["source_id"],
            }
        )
    train_judgements = parallel_map_ordered(
        generated_train_examples,
        lambda row: judge_answer_with_openai(
            question=row["question"],
            answer=row["generated_answer"],
            reference=row["reference"],
            knowledge=row["knowledge"],
            task=args.task,
            judge_model=args.judge_model,
        ),
        max_workers=args.judge_workers,
    )

    train_feature_rows = []
    train_judged_rows = []
    for row, judgement in zip(generated_train_examples, train_judgements):
        train_judged_rows.append(
            {
                "global_index": row["global_index"],
                "question": row["question"],
                "generated_answer": row["generated_answer"],
                "label": int(judgement["label"]),
                "judge_reason": judgement["reason"],
                "reference": row["reference"],
                "knowledge": row["knowledge"],
                "source_id": row["source_id"],
            }
        )
        train_feature_rows.extend(
            build_feature_rows_from_generated_answer(
                base_index=row["global_index"],
                question=row["question"],
                answer=row["generated_answer"],
                label=int(judgement["label"]),
                bundle=bundle,
                max_sentence_variants=args.max_sentence_variants,
            )
        )
    write_jsonl(shard_dir / f"train_features_rank{dist.rank}.jsonl", train_feature_rows)
    write_jsonl(shard_dir / f"train_judged_rank{dist.rank}.jsonl", train_judged_rows)

    generated_eval_examples = []
    for global_index, ex in local_eval_examples:
        generated_eval_examples.append(
            {
                "global_index": global_index,
                "question": ex["question"],
                "generated_answer": generate_answer(bundle, ex["question"], max_new_tokens=args.generation_max_new_tokens),
                "reference": ex["reference"],
                "knowledge": ex["knowledge"],
                "source_id": ex["source_id"],
            }
        )
    eval_judgements = parallel_map_ordered(
        generated_eval_examples,
        lambda row: judge_answer_with_openai(
            question=row["question"],
            answer=row["generated_answer"],
            reference=row["reference"],
            knowledge=row["knowledge"],
            task=args.task,
            judge_model=args.judge_model,
        ),
        max_workers=args.judge_workers,
    )

    eval_rows = []
    for row, judgement in zip(generated_eval_examples, eval_judgements):
        features, _ = featurize_answer_with_sentences(bundle, question=row["question"], answer=row["generated_answer"], knowledge=None)
        eval_rows.append(
            {
                "global_index": row["global_index"],
                "question": row["question"],
                "answer": row["generated_answer"],
                "label": int(judgement["label"]),
                "judge_reason": judgement["reason"],
                "reference": row["reference"],
                "features": sanitize_feature_row(features),
                "source_id": row["source_id"],
            }
        )
    write_jsonl(shard_dir / f"eval_features_rank{dist.rank}.jsonl", eval_rows)
    dist_barrier()

    try:
        if dist.is_main_process:
            merged_train_judged = []
            for rank in range(dist.world_size):
                merged_train_judged.extend(read_jsonl(shard_dir / f"train_judged_rank{rank}.jsonl"))
            merged_train_judged.sort(key=lambda row: row["global_index"])
            for row in merged_train_judged:
                row.pop("global_index", None)
            write_jsonl(splits_dir / "train_judged_generations.jsonl", merged_train_judged)

            merged_train_rows = []
            for rank in range(dist.world_size):
                merged_train_rows.extend(read_jsonl(shard_dir / f"train_features_rank{rank}.jsonl"))
            merged_train_rows.sort(key=lambda row: row["global_index"])
            for row in merged_train_rows:
                row.pop("global_index", None)

            merged_eval_rows = []
            for rank in range(dist.world_size):
                merged_eval_rows.extend(read_jsonl(shard_dir / f"eval_features_rank{rank}.jsonl"))
            merged_eval_rows.sort(key=lambda row: row["global_index"])
            write_jsonl(
                splits_dir / "eval_judged_generations.jsonl",
                [
                    {
                        "question": row["question"],
                        "generated_answer": row["answer"],
                        "label": row["label"],
                        "judge_reason": row["judge_reason"],
                        "reference": row["reference"],
                        "source_id": row["source_id"],
                    }
                    for row in merged_eval_rows
                ],
            )

            summary = {}
            for method_name in args.methods:
                feature_subset = DETECTION_METHOD_FEATURES[method_name]
                train_rows_for_method = select_feature_subset(merged_train_rows, feature_subset)
                detector = train_detector(train_rows_for_method)

                method_output_dir = ensure_dir(output_dir / method_name)
                save_detector(detector, method_output_dir)
                if method_name == "all_features":
                    save_detector(detector, output_dir)

                method_predictions = []
                labels = []
                probs = []
                preds = []
                for row in merged_eval_rows:
                    feature_payload = row["features"] if feature_subset is None else {name: row["features"][name] for name in feature_subset}
                    prob = float(detector.pipeline.predict_proba([[feature_payload[name] for name in detector.feature_names]])[0, 1])
                    pred = int(prob >= args.decision_threshold)
                    labels.append(row["label"])
                    probs.append(prob)
                    preds.append(pred)
                    method_predictions.append(
                        {
                            "question": row["question"],
                            "answer": row["answer"],
                            "label": row["label"],
                            "risk_probability": prob,
                            "prediction": pred,
                            "features": feature_payload,
                            "source_id": row["source_id"],
                        }
                    )

                metrics = binary_classification_metrics(labels, probs, preds)
                summary[method_name] = metrics
                write_json(method_output_dir / "metrics.json", metrics)
                write_jsonl(method_output_dir / "eval_predictions.jsonl", method_predictions)

            write_json(output_dir / "summary.json", summary)
            write_json(output_dir / "metrics.json", summary["all_features"])
            write_jsonl(output_dir / "eval_predictions.jsonl", read_jsonl(output_dir / "all_features" / "eval_predictions.jsonl"))
            print(summary)
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()

