#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.2-1B-Instruct}"
BGE_NAME="${BGE_NAME:-BAAI/bge-small-en-v1.5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
LORA_OUTPUT_DIR="${LORA_OUTPUT_DIR:-${OUTPUT_ROOT}/lora_autocorrect}"
AUTOCORRECT_OPENAI_MODEL="${AUTOCORRECT_OPENAI_MODEL:-gpt-5.4-mini}"
DETECTION_JUDGE_MODEL="${DETECTION_JUDGE_MODEL:-gpt-5.4-mini}"
DETECTION_JUDGE_WORKERS="${DETECTION_JUDGE_WORKERS:-16}"
DETECTION_MAX_NEW_TOKENS="${DETECTION_MAX_NEW_TOKENS:-128}"
DETECTION_TRAIN_SIZE="${DETECTION_TRAIN_SIZE:-800}"
DETECTION_EVAL_SIZE="${DETECTION_EVAL_SIZE:-1000}"
SELF_TRAIN_BATCH_SIZE="${SELF_TRAIN_BATCH_SIZE:-32}"
SELF_TRAIN_GRAD_ACCUM="${SELF_TRAIN_GRAD_ACCUM:-1}"
SELF_TRAIN_EPOCHS="${SELF_TRAIN_EPOCHS:-3}"
SELF_TRAIN_LR="${SELF_TRAIN_LR:-1e-3}"
SELF_TRAIN_MAX_SEQ_LENGTH="${SELF_TRAIN_MAX_SEQ_LENGTH:-2048}"
MITIGATION_EVAL_SIZE="${MITIGATION_EVAL_SIZE:-1000}"
TRUTHFULQA_EVAL_SIZE="${TRUTHFULQA_EVAL_SIZE:-1000}"
AUTOCORRECT_EVAL_SIZE="${AUTOCORRECT_EVAL_SIZE:-1000}"

torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}" scripts/run_detection.py \
  --model_name "${MODEL_NAME}" \
  --dataset_source github \
  --output_dir "${OUTPUT_ROOT}/detection" \
  --train_size "${DETECTION_TRAIN_SIZE}" \
  --eval_size "${DETECTION_EVAL_SIZE}" \
  --judge_model "${DETECTION_JUDGE_MODEL}" \
  --judge_workers "${DETECTION_JUDGE_WORKERS}" \
  --generation_max_new_tokens "${DETECTION_MAX_NEW_TOKENS}"

torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}" scripts/run_mitigation.py \
  --model_name "${MODEL_NAME}" \
  --detector_dir "${OUTPUT_ROOT}/detection" \
  --dataset_source github \
  --output_dir "${OUTPUT_ROOT}/mitigation" \
  --eval_size "${MITIGATION_EVAL_SIZE}" \
  --retriever_name "${BGE_NAME}" \
  --methods vanilla rag detect_retrieve_correct

torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}" scripts/run_truthfulqa_mc.py \
  --model_name "${MODEL_NAME}" \
  --output_dir "${OUTPUT_ROOT}/truthfulqa" \
  --eval_size "${TRUTHFULQA_EVAL_SIZE}"

torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}" scripts/build_autocorrect_dataset.py \
  --model_name "${MODEL_NAME}" \
  --detector_dir "${OUTPUT_ROOT}/detection" \
  --dataset_source github \
  --output_dir "${OUTPUT_ROOT}/autocorrect_data" \
  --retriever_name "${BGE_NAME}" \
  --rewrite_backend openai \
  --openai_model "${AUTOCORRECT_OPENAI_MODEL}" \
  --eval_size "${AUTOCORRECT_EVAL_SIZE}"

torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}" scripts/run_self_train.py \
  --model_name "${MODEL_NAME}" \
  --train_file "${OUTPUT_ROOT}/autocorrect_data/autocorrect_sft.jsonl" \
  --output_dir "${LORA_OUTPUT_DIR}" \
  --batch_size "${SELF_TRAIN_BATCH_SIZE}" \
  --grad_accum "${SELF_TRAIN_GRAD_ACCUM}" \
  --epochs "${SELF_TRAIN_EPOCHS}" \
  --learning_rate "${SELF_TRAIN_LR}" \
  --max_seq_length "${SELF_TRAIN_MAX_SEQ_LENGTH}" \
  --variant direct_answer

torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}" scripts/run_mitigation.py \
  --model_name "${LORA_OUTPUT_DIR}" \
  --detector_dir "${OUTPUT_ROOT}/detection" \
  --dataset_source github \
  --output_dir "${OUTPUT_ROOT}/mitigation_lora" \
  --eval_size "${MITIGATION_EVAL_SIZE}" \
  --retriever_name "${BGE_NAME}" \
  --methods vanilla

torchrun --standalone --nproc_per_node "${NPROC_PER_NODE}" scripts/run_truthfulqa_mc.py \
  --model_name "${LORA_OUTPUT_DIR}" \
  --output_dir "${OUTPUT_ROOT}/truthfulqa_lora" \
  --eval_size "${TRUTHFULQA_EVAL_SIZE}"

