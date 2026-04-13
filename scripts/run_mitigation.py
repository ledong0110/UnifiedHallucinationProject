from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hallu_exp.data import build_mitigation_dataset, load_halueval
from hallu_exp.detector import load_detector, predict_probability
from hallu_exp.features import featurize_answer_with_sentences
from hallu_exp.metrics import text_generation_metrics
from hallu_exp.mitigation import run_mitigation_method
from hallu_exp.modeling import load_model_bundle
from hallu_exp.retrieval import BGERetriever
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
    parser.add_argument("--detector_dir", required=True)
    parser.add_argument("--task", default="qa", choices=["qa", "summarization"])
    parser.add_argument("--dataset_source", default="github", choices=["github", "hf"])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_size", type=int, default=200)
    parser.add_argument("--retriever_name", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--rewrite_backend", choices=["llama", "openai"], default="llama")
    parser.add_argument("--openai_model", default="gpt-5-mini")
    parser.add_argument("--medium_risk_threshold", type=float, default=0.45)
    parser.add_argument("--high_risk_threshold", type=float, default=0.70)
    parser.add_argument("--share_computation", action="store_true", default=True)
    parser.add_argument("--no_share_computation", action="store_false", dest="share_computation")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["vanilla", "rag", "detect_retrieve_correct"],
        choices=["vanilla", "rag", "entropy_abstain", "unified", "detect_retrieve_correct"],
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    dist = init_distributed()
    set_seed(args.seed + dist.rank)
    output_dir = ensure_dir(args.output_dir)
    shard_dir = ensure_dir(output_dir / "_dist")
    eval_size = None if args.eval_size <= 0 else args.eval_size

    rows = load_halueval(task=args.task, dataset_source=args.dataset_source, limit=eval_size, seed=args.seed)
    examples = build_mitigation_dataset(rows, task=args.task)
    local_examples = shard_list(examples, dist.rank, dist.world_size)
    bundle = load_model_bundle(args.model_name)
    detector = load_detector(args.detector_dir)
    retriever = BGERetriever([{"id": ex.source_id or str(i), "text": ex.knowledge} for i, ex in enumerate(examples)], model_name=args.retriever_name)

    method_rows_map = {method: [] for method in args.methods}
    retrieval_methods = {"rag", "unified", "detect_retrieve_correct"}
    initial_state_methods = {"vanilla", "entropy_abstain", "unified", "detect_retrieve_correct"}

    for global_index, ex in local_examples:
        cached_initial_answer = None
        cached_initial_features = None
        cached_risk_probability = None
        cached_retrieved_context = None
        for method in args.methods:
            decision = run_mitigation_method(
                bundle=bundle,
                detector=detector,
                retriever=retriever if method in retrieval_methods else None,
                question=ex.question,
                medium_risk_threshold=args.medium_risk_threshold,
                high_risk_threshold=args.high_risk_threshold,
                method=method,
                rewrite_backend=args.rewrite_backend,
                openai_model=args.openai_model,
                initial_answer=cached_initial_answer if args.share_computation and method in initial_state_methods else None,
                initial_features=cached_initial_features if args.share_computation and method in initial_state_methods else None,
                risk_probability=cached_risk_probability if args.share_computation and method in initial_state_methods else None,
                retrieved_context=cached_retrieved_context if args.share_computation and method in retrieval_methods else None,
            )
            if args.share_computation:
                if method in initial_state_methods and decision.initial_answer and cached_initial_answer is None:
                    cached_initial_answer = decision.initial_answer
                    cached_initial_features, _ = featurize_answer_with_sentences(bundle, ex.question, cached_initial_answer)
                    cached_risk_probability = predict_probability(detector, cached_initial_features)
                if method in retrieval_methods and decision.retrieved_context and cached_retrieved_context is None:
                    cached_retrieved_context = decision.retrieved_context

            method_rows_map[method].append(
                {
                    "global_index": global_index,
                    "question": ex.question,
                    "reference": ex.reference,
                    "initial_answer": decision.initial_answer,
                    "final_answer": decision.final_answer,
                    "risk_probability": decision.risk_probability,
                    "corrected_risk_probability": decision.corrected_risk_probability,
                    "action": decision.action,
                    "retrieved_context": decision.retrieved_context,
                    "corrected_target": decision.corrected_target,
                    "source_id": ex.source_id,
                }
            )

    for method in args.methods:
        write_jsonl(shard_dir / f"{method}_rank{dist.rank}.jsonl", method_rows_map[method])
    dist_barrier()

    try:
        if dist.is_main_process:
            summary = {}
            for method in args.methods:
                method_rows = []
                for rank in range(dist.world_size):
                    method_rows.extend(read_jsonl(shard_dir / f"{method}_rank{rank}.jsonl"))
                method_rows.sort(key=lambda row: row["global_index"])
                predictions = [row["final_answer"] for row in method_rows]
                references = [row["reference"] for row in method_rows]
                hallucination_proxy = [float(row["risk_probability"] >= args.high_risk_threshold) for row in method_rows]
                metrics = text_generation_metrics(predictions, references)
                metrics["predicted_hallucination_rate"] = sum(hallucination_proxy) / max(1, len(hallucination_proxy))
                summary[method] = metrics
                for row in method_rows:
                    row.pop("global_index", None)
                write_json(output_dir / f"{method}_metrics.json", metrics)
                write_jsonl(output_dir / f"{method}_predictions.jsonl", method_rows)
            write_json(output_dir / "summary.json", summary)
            print(summary)
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()

