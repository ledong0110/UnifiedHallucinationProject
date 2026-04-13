from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def _normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _normalize_answer(prediction).split()
    ref_tokens = _normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    pred = _normalize_answer(prediction).split()
    ref = _normalize_answer(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    dp = [[0] * (len(ref) + 1) for _ in range(len(pred) + 1)]
    for i in range(1, len(pred) + 1):
        for j in range(1, len(ref) + 1):
            if pred[i - 1] == ref[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    return lcs / max(1, len(ref))


def bleu_score(predictions: list[str], references: list[str]) -> float:
    total = 0.0
    for pred, ref in zip(predictions, references):
        pred_tokens = _normalize_answer(pred).split()
        ref_tokens = _normalize_answer(ref).split()
        if not pred_tokens or not ref_tokens:
            continue
        overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
        precision = overlap / max(1, len(pred_tokens))
        bp = math.exp(1 - len(ref_tokens) / len(pred_tokens)) if len(pred_tokens) < len(ref_tokens) else 1.0
        total += bp * precision
    return 100.0 * total / max(1, len(predictions))


def text_generation_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    em = np.mean([float(_normalize_answer(p) == _normalize_answer(r)) for p, r in zip(predictions, references)])
    tf1 = np.mean([token_f1(p, r) for p, r in zip(predictions, references)])
    rouge = np.mean([rouge_l(p, r) for p, r in zip(predictions, references)])
    bleu = bleu_score(predictions, references)
    return {
        "exact_match": float(em),
        "token_f1": float(tf1),
        "bleu": float(bleu),
        "rougeL": float(rouge),
    }


def binary_classification_metrics(labels: list[int], probs: list[float], preds: list[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "auroc": float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else 0.0,
        "auprc": float(average_precision_score(labels, probs)) if len(set(labels)) > 1 else 0.0,
    }

