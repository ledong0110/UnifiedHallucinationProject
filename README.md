# Unified Internal-Signal Hallucination Framework

This repository provides a runnable experiment package for:

1. hallucination detection using internal LLM signals,
2. hallucination auto-correction using detector-triggered retrieval,
3. self-training on corrected answers with LoRA,
4. comparison against Vanilla and RAG baselines.

The implementation is centered on `meta-llama/Llama-3.2-1B-Instruct`.

## Main Components

- `src/hallu_exp/`
  - `data.py`: dataset loaders for HaluEval and TruthfulQA
  - `modeling.py`: model loading, prompting, generation, multiple-choice scoring
  - `features.py`: internal feature extraction
  - `detector.py`: logistic-regression detector
  - `retrieval.py`: BGE dense retriever
  - `mitigation.py`: Detect-Retrieve-Correct logic
  - `metrics.py`: detection and generation metrics
  - `utils.py`: IO, distributed helpers, `.env` loading
- `scripts/`
  - `run_detection.py`
  - `run_mitigation.py`
  - `build_autocorrect_dataset.py`
  - `run_truthfulqa_mc.py`
  - `run_self_train.py`
- `experiments/`
  - `run_all.sh`
  - `run_summarization.sh`

## Install

```bash
python -m pip install -r requirements.txt
```

Place secrets in `.env` if needed:

```env
HF_TOKEN=...
HUGGINGFACE_HUB_TOKEN=...
OPENAI_API_KEY=...
```

## Full QA Pipeline

```bash
bash experiments/run_all.sh
```

This runs:

1. detector training with Llama-generated answers judged by GPT-5.4 mini,
2. HaluEval QA mitigation (`vanilla`, `rag`, `detect_retrieve_correct`),
3. TruthfulQA for the base model,
4. autocorrect data generation,
5. LoRA self-training,
6. post-training QA mitigation (`vanilla`),
7. TruthfulQA for the LoRA model.

## Full Summarization Pipeline

```bash
bash experiments/run_summarization.sh
```

## Key Outputs

- `outputs/detection/detector.joblib`
- `outputs/detection/summary.json`
- `outputs/detection/splits/train_judged_generations.jsonl`
- `outputs/mitigation/summary.json`
- `outputs/autocorrect_data/autocorrect_sft.jsonl`
- `outputs/lora_autocorrect/`
- `outputs/truthfulqa/metrics.json`

## Notes

- `predicted_hallucination_rate` is a detector-based proxy:
  it is the fraction of outputs whose risk score exceeds the high-risk threshold.
- Autocorrect SFT prompts are formatted with the active model tokenizer chat template.
- LoRA training only updates `down_proj` modules.

