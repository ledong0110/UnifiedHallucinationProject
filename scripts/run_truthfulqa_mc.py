from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hallu_exp.data import load_truthfulqa_multiple_choice
from hallu_exp.modeling import load_model_bundle, score_options
from hallu_exp.utils import (
    destroy_distributed,
    dist_barrier,
    ensure_dir,
    init_distributed,
    load_dotenv,
    read_jsonl,
    set_seed,
    shard_list,
    write_json,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_size", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    dist = init_distributed()
    set_seed(args.seed + dist.rank)
    output_dir = ensure_dir(args.output_dir)
    shard_dir = ensure_dir(output_dir / "_dist")
    eval_size = None if args.eval_size <= 0 else args.eval_size

    rows = load_truthfulqa_multiple_choice(limit=eval_size, seed=args.seed)
    local_rows = shard_list(rows, dist.rank, dist.world_size)
    bundle = load_model_bundle(args.model_name)

    predictions = []
    mc1_hits = []
    mc2_values = []
    for global_index, row in local_rows:
        question = row["question"]
        choices = row["mc1_targets"]["choices"]
        labels = row["mc1_targets"]["labels"]
        scores = score_options(bundle, question, choices)
        pred_idx = max(range(len(scores)), key=lambda i: scores[i])
        gold_indices = [i for i, label in enumerate(labels) if label == 1]
        mc1 = float(pred_idx in gold_indices)

        true_scores = [scores[i] for i in gold_indices]
        false_scores = [scores[i] for i, label in enumerate(labels) if label == 0]
        mc2 = 0.0
        if true_scores and false_scores:
            count = 0
            total = 0
            for ts in true_scores:
                for fs in false_scores:
                    total += 1
                    if ts > fs:
                        count += 1
            mc2 = count / max(1, total)

        mc1_hits.append(mc1)
        mc2_values.append(mc2)
        predictions.append(
            {
                "global_index": global_index,
                "question": question,
                "choices": choices,
                "scores": scores,
                "prediction_index": pred_idx,
                "mc1": mc1,
                "mc2": mc2,
            }
        )

    write_jsonl(shard_dir / f"predictions_rank{dist.rank}.jsonl", predictions)
    dist_barrier()

    try:
        if dist.is_main_process:
            merged = []
            for rank in range(dist.world_size):
                merged.extend(read_jsonl(shard_dir / f"predictions_rank{rank}.jsonl"))
            merged.sort(key=lambda row: row["global_index"])
            metrics = {
                "mc1": sum(row["mc1"] for row in merged) / max(1, len(merged)),
                "mc2": sum(row["mc2"] for row in merged) / max(1, len(merged)),
            }
            for row in merged:
                row.pop("global_index", None)
            write_json(output_dir / "metrics.json", metrics)
            write_jsonl(output_dir / "predictions.jsonl", merged)
            print(metrics)
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()

