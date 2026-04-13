from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from hallu_exp.detector import DetectorArtifacts, predict_probability
from hallu_exp.features import featurize_answer_with_sentences
from hallu_exp.modeling import ModelBundle, generate_answer
from hallu_exp.retrieval import BGERetriever


@dataclass
class MitigationDecision:
    method: str
    question: str
    initial_answer: str
    final_answer: str
    risk_probability: float
    action: str
    retrieved_context: str | None = None
    corrected_target: str | None = None
    corrected_risk_probability: float | None = None


def _join_docs(retrieved) -> str:
    return "\n\n".join([f"[Doc {i + 1} | score={doc.score:.4f}]\n{doc.text}" for i, doc in enumerate(retrieved)])


UNCERTAINTY_PATTERNS = [
    r"\bi am not sure\b",
    r"\bi cannot verify\b",
    r"\bi'?m unsure\b",
    r"\bunsure\b",
    r"\bdo not know\b",
    r"\bdon't know\b",
    r"\bcannot provide\b",
    r"\bno definitive answer\b",
]


def _looks_uncertain(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    return any(re.search(pattern, lowered) for pattern in UNCERTAINTY_PATTERNS)


PREFIX_PATTERNS = [
    r"^\s*based on the retrieved evidence[:,]?\s*",
    r"^\s*based on the evidence provided[:,]?\s*",
    r"^\s*based on the evidence[:,]?\s*",
    r"^\s*the answer to the question is[:,]?\s*",
    r"^\s*the answer is[:,]?\s*",
]

SENTENCE_FILTER_PATTERNS = [
    r"\bhowever, i must clarify\b",
    r"\bthe information you provided is uncertain\b",
    r"\bi apologize\b",
    r"\bi am unsure\b",
    r"\bi'm unsure\b",
    r"\bi am not sure\b",
    r"\bi cannot verify\b",
]


def clean_generated_answer(text: str) -> str:
    cleaned = text.strip()
    for pattern in PREFIX_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("\n", " ").strip()
    parts = [part.strip(" -:;,") for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    kept_parts = []
    for part in parts:
        lowered = part.lower()
        if any(re.search(pattern, lowered) for pattern in SENTENCE_FILTER_PATTERNS):
            continue
        kept_parts.append(part)
    cleaned = kept_parts[0] if kept_parts else cleaned
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'")
    if len(cleaned.split()) > 12:
        for sep in [":", "-", " is ", " was ", " are ", " were "]:
            if sep in cleaned:
                candidate = cleaned.split(sep)[-1].strip(" .,:;\"'")
                if 0 < len(candidate.split()) <= 8:
                    cleaned = candidate
                    break
    return cleaned


def _generate_openai_answer(
    question: str,
    retrieved_context: str,
    initial_answer: str | None,
    mode: Literal["correct", "extract"],
    openai_model: str,
) -> str:
    from openai import OpenAI

    client = OpenAI()
    if mode == "correct":
        instruction = (
            "You are correcting a possibly hallucinated answer using retrieved evidence. "
            "Return only the concise final answer phrase. Do not add explanation, hedging, or preamble. "
            "If the evidence truly does not contain the answer, return exactly: UNKNOWN"
        )
        user_text = (
            f"Question: {question}\n\nDraft answer:\n{initial_answer or ''}\n\nRetrieved evidence:\n{retrieved_context}\n\n"
            "Output only the corrected final answer."
        )
    else:
        instruction = (
            "Answer the question using only the retrieved evidence. "
            "Return only the minimal short answer phrase. "
            "Do not add explanation, hedging, or preamble. "
            "If the evidence truly does not contain the answer, return exactly: UNKNOWN"
        )
        user_text = f"Question: {question}\n\nRetrieved evidence:\n{retrieved_context}\n\nOutput only the answer."
    response = client.responses.create(
        model=openai_model,
        input=[{"role": "system", "content": instruction}, {"role": "user", "content": user_text}],
        max_output_tokens=48,
    )
    return (getattr(response, "output_text", "") or "").strip()


def _generate_corrected_answer(
    bundle: ModelBundle,
    question: str,
    initial_answer: str,
    retrieved_context: str,
    rewrite_backend: str,
    openai_model: str,
) -> str:
    if rewrite_backend == "openai":
        return _generate_openai_answer(question, retrieved_context, initial_answer, "correct", openai_model)
    return generate_answer(
        bundle,
        question,
        knowledge=retrieved_context,
        instruction=(
            "You are correcting a possibly hallucinated answer using retrieved evidence. "
            "If the evidence contains the answer, return only the short factual answer phrase. "
            "Do not explain your reasoning."
        ),
        draft_answer=initial_answer,
        max_new_tokens=32,
    )


def _generate_extractive_answer(
    bundle: ModelBundle,
    question: str,
    retrieved_context: str,
    rewrite_backend: str,
    openai_model: str,
) -> str:
    if rewrite_backend == "openai":
        return _generate_openai_answer(question, retrieved_context, None, "extract", openai_model)
    return generate_answer(
        bundle,
        question,
        knowledge=retrieved_context,
        instruction=(
            "Answer the question using only the retrieved evidence. "
            "Return only the minimal short answer phrase."
        ),
        max_new_tokens=24,
    )


def run_mitigation_method(
    bundle: ModelBundle,
    detector: DetectorArtifacts | None,
    retriever: BGERetriever | None,
    question: str,
    medium_risk_threshold: float,
    high_risk_threshold: float,
    method: str,
    rewrite_backend: str = "llama",
    openai_model: str = "gpt-5-mini",
    initial_answer: str | None = None,
    initial_features: dict | None = None,
    risk_probability: float | None = None,
    retrieved_context: str | None = None,
) -> MitigationDecision:
    needs_initial_state = method in {"vanilla", "entropy_abstain", "unified", "detect_retrieve_correct"}
    if needs_initial_state and (initial_answer is None or initial_features is None or risk_probability is None):
        initial_answer = generate_answer(bundle, question)
        initial_features, _ = featurize_answer_with_sentences(bundle, question, initial_answer)
        risk_probability = predict_probability(detector, initial_features) if detector else min(
            1.0, initial_features["mean_entropy"] / 10.0
        )
    elif not needs_initial_state:
        initial_answer = initial_answer or ""
        initial_features = initial_features or {}
        risk_probability = 0.0 if risk_probability is None else risk_probability

    if method == "vanilla":
        return MitigationDecision(method, question, initial_answer, initial_answer, risk_probability, "keep")

    if method == "entropy_abstain":
        final_answer = "I am not confident enough to answer this reliably." if initial_features["mean_entropy"] >= high_risk_threshold else initial_answer
        action = "abstain" if initial_features["mean_entropy"] >= high_risk_threshold else "keep"
        return MitigationDecision(method, question, initial_answer, final_answer, risk_probability, action)

    if retriever is None:
        raise ValueError(f"Retriever is required for method={method}")
    if retrieved_context is None:
        retrieved_context = _join_docs(retriever.retrieve(question, top_k=3))

    if method == "rag":
        final_answer = clean_generated_answer(
            _generate_extractive_answer(bundle, question, retrieved_context, rewrite_backend, openai_model)
        )
        return MitigationDecision(
            method, question, initial_answer, final_answer, risk_probability, "regenerate_with_retrieval", retrieved_context
        )

    if method not in {"unified", "detect_retrieve_correct"}:
        raise ValueError(f"Unknown mitigation method: {method}")

    if risk_probability < medium_risk_threshold:
        return MitigationDecision(method, question, initial_answer, initial_answer, risk_probability, "keep")

    corrected_answer = clean_generated_answer(
        _generate_corrected_answer(bundle, question, initial_answer, retrieved_context, rewrite_backend, openai_model)
    )
    corrected_features, _ = featurize_answer_with_sentences(bundle, question, corrected_answer, knowledge=retrieved_context)
    corrected_risk = predict_probability(detector, corrected_features) if detector else risk_probability

    if _looks_uncertain(corrected_answer):
        extracted_answer = clean_generated_answer(
            _generate_extractive_answer(bundle, question, retrieved_context, rewrite_backend, openai_model)
        )
        extracted_features, _ = featurize_answer_with_sentences(bundle, question, extracted_answer, knowledge=retrieved_context)
        extracted_risk = predict_probability(detector, extracted_features) if detector else corrected_risk
        if not _looks_uncertain(extracted_answer):
            corrected_answer = extracted_answer
            corrected_risk = extracted_risk

    if _looks_uncertain(corrected_answer) and corrected_risk >= high_risk_threshold and risk_probability >= high_risk_threshold:
        corrected_answer = "I cannot verify the answer confidently from the available evidence."
        action = "abstain_after_failed_correction"
    else:
        action = "retrieve_and_correct"

    return MitigationDecision(
        method=method,
        question=question,
        initial_answer=initial_answer,
        final_answer=corrected_answer,
        risk_probability=risk_probability,
        corrected_risk_probability=corrected_risk,
        action=action,
        retrieved_context=retrieved_context,
        corrected_target=corrected_answer,
    )
