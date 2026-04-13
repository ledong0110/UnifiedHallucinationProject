from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hallu_exp.data import build_mitigation_dataset, load_halueval
from hallu_exp.detector import load_detector
from hallu_exp.mitigation import clean_generated_answer, run_mitigation_method
from hallu_exp.modeling import build_chat_prompt, load_model_bundle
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
    parser.add_argument("--eval_size", type=int, default=400)
    parser.add_argument("--retriever_name", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--rewrite_backend", choices=["llama", "openai"], default="llama")
    parser.add_argument("--openai_model", default="gpt-5-mini")
    parser.add_argument("--medium_risk_threshold", type=float, default=0.45)
    parser.add_argument("--high_risk_threshold", type=float, default=0.70)
    return parser.parse_args()


def format_prompt(bundle, question: str) -> str:
    return build_chat_prompt(question, instruction="Answer the question carefully and factually.", tokenizer=bundle.tokenizer)


def format_rewrite_prompt(bundle, question: str, draft_answer: str) -> str:
    return build_chat_prompt(
        question,
        instruction="You are a careful factual assistant. Correct factual mistakes in the draft answer.",
        draft_answer=draft_answer,
        tokenizer=bundle.tokenizer,
    )


def format_evidence_prompt(bundle, question: str, draft_answer: str, retrieved_context: str | None) -> str:
    return build_chat_prompt(
        question,
        instruction="You are a careful factual assistant. Use the evidence to correct the draft answer.",
        draft_answer=draft_answer,
        knowledge=retrieved_context or "No external evidence provided.",
        tokenizer=bundle.tokenizer,
    )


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

    train_rows = []
    audit_rows = []
    for global_index, ex in local_examples:
        decision = run_mitigation_method(
            bundle=bundle,
            detector=detector,
            retriever=retriever,
            question=ex.question,
            medium_risk_threshold=args.medium_risk_threshold,
            high_risk_threshold=args.high_risk_threshold,
            method="detect_retrieve_correct",
            rewrite_backend=args.rewrite_backend,
            openai_model=args.openai_model,
        )
        target_answer = clean_generated_answer(decision.final_answer if decision.action != "keep" else ex.reference)
        prompt_variants = [
            ("direct_answer", format_prompt(bundle, ex.question)),
            ("rewrite_draft", format_rewrite_prompt(bundle, ex.question, decision.initial_answer)),
            ("rewrite_with_evidence", format_evidence_prompt(bundle, ex.question, decision.initial_answer, decision.retrieved_context)),
        ]
        for variant_offset, (variant_name, prompt) in enumerate(prompt_variants):
            train_rows.append(
                {
                    "global_index": global_index * 10 + variant_offset,
                    "variant": variant_name,
                    "prompt": prompt,
                    "completion": " " + target_answer.strip(),
                    "question": ex.question,
                    "reference": ex.reference,
                    "teacher_answer": target_answer,
                    "source_id": ex.source_id,
                }
            )
        audit_rows.append(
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
                "source_id": ex.source_id,
            }
        )

    write_jsonl(shard_dir / f"autocorrect_sft_rank{dist.rank}.jsonl", train_rows)
    write_jsonl(shard_dir / f"autocorrect_audit_rank{dist.rank}.jsonl", audit_rows)
    dist_barrier()

    try:
        if dist.is_main_process:
            merged_train_rows = []
            merged_audit_rows = []
            for rank in range(dist.world_size):
                merged_train_rows.extend(read_jsonl(shard_dir / f"autocorrect_sft_rank{rank}.jsonl"))
                merged_audit_rows.extend(read_jsonl(shard_dir / f"autocorrect_audit_rank{rank}.jsonl"))
            merged_train_rows.sort(key=lambda row: row["global_index"])
            merged_audit_rows.sort(key=lambda row: row["global_index"])
            for row in merged_train_rows:
                row.pop("global_index", None)
            for row in merged_audit_rows:
                row.pop("global_index", None)
            write_jsonl(output_dir / "autocorrect_sft.jsonl", merged_train_rows)
            write_jsonl(output_dir / "autocorrect_audit.jsonl", merged_audit_rows)
            payload = {"num_examples": len(merged_train_rows), "output_file": str(output_dir / "autocorrect_sft.jsonl")}
            write_json(output_dir / "summary.json", payload)
            print(payload)
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()

