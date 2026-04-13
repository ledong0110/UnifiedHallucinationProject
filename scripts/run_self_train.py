from __future__ import annotations

import argparse
import sys
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hallu_exp.utils import destroy_distributed, init_distributed, load_dotenv, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_seq_length", type=int, default=768)
    parser.add_argument("--variant", default="direct_answer")
    return parser.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    dist = init_distributed()
    set_seed(42 + dist.rank)

    dataset = load_dataset("json", data_files=args.train_file, split="train")
    if "variant" in dataset.column_names:
        dataset = dataset.filter(lambda row: row["variant"] == args.variant)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = dataset.map(
        lambda row: {"text": f"{row['prompt']}{row['completion']}"},
        remove_columns=dataset.column_names,
        desc="Formatting SFT text",
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map=None,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
    )

    print(f"Loaded model: {args.model_name}")
    print(f"Training file: {args.train_file}")
    print(f"Selected variant: {args.variant}")
    print(f"Num training samples: {len(dataset)}")
    print(f"Distributed setup: world_size={dist.world_size}, rank={dist.rank}, local_rank={dist.local_rank}")

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["down_proj"],
    )

    training_args = SFTConfig(
        output_dir=args.output_dir,
        do_train=True,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_strategy="steps",
        logging_steps=1,
        save_strategy="epoch",
        bf16=True,
        fp16=False,
        disable_tqdm=False,
        report_to="none",
        max_length=args.max_seq_length,
        completion_only_loss=True,
        ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    try:
        print("Starting PEFT LoRA training...")
        trainer.train()
        print("Training complete. Saving adapter...")
        trainer.save_model(args.output_dir)
        if dist.is_main_process:
            tokenizer.save_pretrained(args.output_dir)
            print(f"Saved adapter and tokenizer to: {args.output_dir}")
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
