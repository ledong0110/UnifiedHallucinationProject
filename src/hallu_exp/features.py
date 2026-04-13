from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch

from hallu_exp.modeling import ModelBundle, build_chat_prompt


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class SentenceFeatureRow:
    text: str
    features: dict[str, float]


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts or [text]


def _entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1)


def _attention_entropy(attn: torch.Tensor) -> torch.Tensor:
    attn = attn.clamp_min(1e-12)
    return -(attn * attn.log()).sum(dim=-1)


@torch.inference_mode()
def featurize_answer(bundle: ModelBundle, question: str, answer: str, knowledge: str | None = None) -> dict[str, float]:
    prompt = build_chat_prompt(question, knowledge=knowledge, tokenizer=bundle.tokenizer)
    prompt_ids = bundle.tokenizer(prompt, return_tensors="pt").input_ids.to(bundle.device)
    answer_ids = bundle.tokenizer(
        " " + answer.strip(),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(bundle.device)
    input_ids = torch.cat([prompt_ids, answer_ids], dim=1)

    outputs = bundle.model(input_ids=input_ids, output_hidden_states=True, output_attentions=True)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]

    target_len = answer_ids.shape[1]
    start = labels.shape[1] - target_len

    target_logits = logits[:, start:, :]
    target_labels = labels[:, start:]
    log_probs = torch.log_softmax(target_logits, dim=-1)
    token_ll = log_probs.gather(-1, target_labels.unsqueeze(-1)).squeeze(-1)
    entropy = _entropy_from_logits(target_logits)
    top2 = torch.topk(target_logits, k=2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]

    last_hidden = outputs.hidden_states[-1][:, -target_len:, :]
    prev_hidden = outputs.hidden_states[-2][:, -target_len:, :]
    hidden_norm = torch.norm(last_hidden, dim=-1)
    hidden_drift = torch.norm(last_hidden - prev_hidden, dim=-1)

    if outputs.attentions:
        final_attention = outputs.attentions[-1][:, :, -target_len:, :]
        attn_entropy = _attention_entropy(final_attention).mean(dim=1).mean(dim=-1)
    else:
        attn_entropy = torch.zeros_like(entropy)

    return {
        "num_tokens": float(target_len),
        "mean_nll": float((-token_ll).mean().item()),
        "max_nll": float((-token_ll).max().item()),
        "std_nll": float(token_ll.neg().std().item()) if target_len > 1 else 0.0,
        "mean_entropy": float(entropy.mean().item()),
        "max_entropy": float(entropy.max().item()),
        "std_entropy": float(entropy.std().item()) if target_len > 1 else 0.0,
        "mean_margin": float(margin.mean().item()),
        "min_margin": float(margin.min().item()),
        "mean_hidden_norm": float(hidden_norm.mean().item()),
        "mean_hidden_drift": float(hidden_drift.mean().item()),
        "mean_attention_entropy": float(attn_entropy.mean().item()),
    }


def featurize_answer_with_sentences(
    bundle: ModelBundle,
    question: str,
    answer: str,
    knowledge: str | None = None,
) -> tuple[dict[str, float], list[SentenceFeatureRow]]:
    full_features = featurize_answer(bundle, question, answer, knowledge=knowledge)
    sentence_rows: list[SentenceFeatureRow] = []
    for sentence in split_sentences(answer):
        sentence_rows.append(
            SentenceFeatureRow(text=sentence, features=featurize_answer(bundle, question, sentence, knowledge=knowledge))
        )

    if sentence_rows:
        full_features["sentence_mean_entropy"] = float(np.mean([r.features["mean_entropy"] for r in sentence_rows]))
        full_features["sentence_max_entropy"] = float(np.max([r.features["max_entropy"] for r in sentence_rows]))
        full_features["sentence_mean_nll"] = float(np.mean([r.features["mean_nll"] for r in sentence_rows]))
        full_features["sentence_max_nll"] = float(np.max([r.features["max_nll"] for r in sentence_rows]))
    else:
        full_features["sentence_mean_entropy"] = full_features["mean_entropy"]
        full_features["sentence_max_entropy"] = full_features["max_entropy"]
        full_features["sentence_mean_nll"] = full_features["mean_nll"]
        full_features["sentence_max_nll"] = full_features["max_nll"]
    return full_features, sentence_rows

