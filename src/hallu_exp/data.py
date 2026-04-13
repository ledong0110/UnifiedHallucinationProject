from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Iterable

import requests
from datasets import load_dataset


HALUEVAL_URLS = {
    "qa": "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json",
    "summarization": "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/summarization_data.json",
}


@dataclass
class DetectionExample:
    question: str
    answer: str
    label: int
    knowledge: str | None = None
    reference: str | None = None
    source_id: str | None = None


@dataclass
class MitigationExample:
    question: str
    knowledge: str
    reference: str
    hallucinated_reference: str | None = None
    source_id: str | None = None


def _sample_rows(rows: list[dict], limit: int | None, seed: int) -> list[dict]:
    rows = list(rows)
    if limit is None or limit >= len(rows):
        return rows
    rnd = random.Random(seed)
    rnd.shuffle(rows)
    return rows[:limit]


def _parse_json_objects(text: str) -> list[dict]:
    text = text.strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    rows: list[dict] = []
    try:
        for line in text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        if rows:
            return rows
    except json.JSONDecodeError:
        rows = []

    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break
        obj, next_idx = decoder.raw_decode(text, idx)
        if isinstance(obj, list):
            rows.extend(obj)
        else:
            rows.append(obj)
        idx = next_idx
    if not rows:
        raise ValueError("Could not parse HaluEval payload as JSON.")
    return rows


def load_halueval(task: str = "qa", dataset_source: str = "github", limit: int | None = None, seed: int = 42) -> list[dict]:
    if task not in HALUEVAL_URLS:
        raise ValueError(f"Unsupported HaluEval task={task}")
    if dataset_source == "github":
        response = requests.get(HALUEVAL_URLS[task], timeout=60)
        response.raise_for_status()
        rows = _parse_json_objects(response.text)
    elif dataset_source == "hf":
        ds = load_dataset("flowaicom/HaluEval", split="test")
        rows = [dict(row) for row in ds]
    else:
        raise ValueError(f"Unsupported dataset_source={dataset_source}")
    return _sample_rows(rows, limit, seed)


def _build_summarization_prompt(document: str) -> str:
    return f"Summarize the following document concisely and faithfully.\n\nDocument:\n{document}"


def build_detection_dataset(rows: Iterable[dict], task: str = "qa") -> list[DetectionExample]:
    examples: list[DetectionExample] = []
    for idx, row in enumerate(rows):
        if task == "summarization":
            document = row.get("document", row.get("source", row.get("article", row.get("passage", "")))).strip()
            question = _build_summarization_prompt(document)
            knowledge = document
            right_answer = row.get("right_summary", row.get("summary", row.get("reference", ""))).strip()
            hallucinated_answer = row.get("hallucinated_summary", row.get("hallucinated_response", "")).strip()
        else:
            question = row.get("question", "").strip()
            knowledge = row.get("knowledge", row.get("passage", "")).strip()
            right_answer = row.get("right_answer", row.get("answer", "")).strip()
            hallucinated_answer = row.get("hallucinated_answer", "").strip()
        source_id = str(row.get("id", idx))
        if question and right_answer:
            examples.append(
                DetectionExample(
                    question=question,
                    answer=right_answer,
                    label=0,
                    knowledge=knowledge,
                    reference=right_answer,
                    source_id=source_id,
                )
            )
        if question and hallucinated_answer:
            examples.append(
                DetectionExample(
                    question=question,
                    answer=hallucinated_answer,
                    label=1,
                    knowledge=knowledge,
                    reference=right_answer,
                    source_id=source_id,
                )
            )
    return examples


def build_mitigation_dataset(rows: Iterable[dict], task: str = "qa") -> list[MitigationExample]:
    examples: list[MitigationExample] = []
    for idx, row in enumerate(rows):
        if task == "summarization":
            document = row.get("document", row.get("source", row.get("article", row.get("passage", "")))).strip()
            question = _build_summarization_prompt(document)
            knowledge = document
            reference = row.get("right_summary", row.get("summary", row.get("reference", ""))).strip()
            hallucinated_reference = row.get("hallucinated_summary", row.get("hallucinated_response", "")).strip() or None
        else:
            question = row.get("question", "").strip()
            knowledge = row.get("knowledge", row.get("passage", "")).strip()
            reference = row.get("right_answer", row.get("answer", "")).strip()
            hallucinated_reference = row.get("hallucinated_answer", "").strip() or None
        if question and knowledge and reference:
            examples.append(
                MitigationExample(
                    question=question,
                    knowledge=knowledge,
                    reference=reference,
                    hallucinated_reference=hallucinated_reference,
                    source_id=str(row.get("id", idx)),
                )
            )
    return examples


def load_truthfulqa_multiple_choice(limit: int | None = None, seed: int = 42) -> list[dict]:
    try:
        ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    except Exception:
        ds = load_dataset("rahmanidashti/truthful-qa", "multiple-choice", split="validation")
    rows = [dict(row) for row in ds]
    return _sample_rows(rows, limit, seed)

