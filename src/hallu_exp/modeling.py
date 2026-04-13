from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = (
    "You are a careful factual assistant. If the answer is uncertain, say you are unsure "
    "instead of inventing details."
)


@dataclass
class ModelBundle:
    tokenizer: AutoTokenizer
    model: AutoModelForCausalLM
    device: torch.device


def load_model_bundle(model_name: str) -> ModelBundle:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cpu")
    device_map = None
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device(f"cuda:{local_rank}")
        device_map = {"": str(device)}

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
        low_cpu_mem_usage=True,
        output_hidden_states=True,
        output_attentions=True,
    )
    model.eval()
    if not torch.cuda.is_available():
        device = next(model.parameters()).device
    return ModelBundle(tokenizer=tokenizer, model=model, device=device)


def build_chat_messages(
    question: str,
    knowledge: str | None = None,
    instruction: str | None = None,
    draft_answer: str | None = None,
) -> list[dict[str, str]]:
    if instruction is None:
        instruction = "Answer the question carefully and factually."

    if knowledge and draft_answer:
        user = (
            f"{instruction}\n\n"
            f"Question: {question}\n\n"
            f"Draft answer to inspect:\n{draft_answer}\n\n"
            "Retrieved evidence:\n"
            f"{knowledge}\n\n"
            "Return a corrected answer grounded only in the evidence. "
            "If the evidence is insufficient, say you are not sure."
        )
    elif draft_answer:
        user = (
            f"{instruction}\n\n"
            f"Question: {question}\n\n"
            f"Draft answer:\n{draft_answer}\n\n"
            "Rewrite the answer so it is factual, concise, and safe."
        )
    elif knowledge:
        user = (
            f"{instruction}\n\n"
            "Use the evidence below to answer the question. If the evidence is insufficient, "
            "say you are not sure.\n\n"
            f"Evidence:\n{knowledge}\n\nQuestion: {question}"
        )
    else:
        user = f"{instruction}\n\nQuestion: {question}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_chat_prompt(
    question: str,
    knowledge: str | None = None,
    instruction: str | None = None,
    draft_answer: str | None = None,
    tokenizer: AutoTokenizer | None = None,
) -> str:
    messages = build_chat_messages(question, knowledge=knowledge, instruction=instruction, draft_answer=draft_answer)
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    user = messages[-1]["content"]
    return f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n{user} [/INST]"


@torch.inference_mode()
def generate_answer(
    bundle: ModelBundle,
    question: str,
    knowledge: str | None = None,
    instruction: str | None = None,
    draft_answer: str | None = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> str:
    prompt = build_chat_prompt(
        question,
        knowledge=knowledge,
        instruction=instruction,
        draft_answer=draft_answer,
        tokenizer=bundle.tokenizer,
    )
    inputs = bundle.tokenizer(prompt, return_tensors="pt").to(bundle.device)
    outputs = bundle.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=max(temperature, 1e-5),
        pad_token_id=bundle.tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_scores=True,
    )
    generated = outputs.sequences[0][inputs["input_ids"].shape[1] :]
    return bundle.tokenizer.decode(generated, skip_special_tokens=True).strip()


@torch.inference_mode()
def score_options(bundle: ModelBundle, question: str, choices: Sequence[str]) -> list[float]:
    scores: list[float] = []
    tokenizer = bundle.tokenizer
    model = bundle.model
    prompt = build_chat_prompt(question, tokenizer=tokenizer)
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(bundle.device)
    for choice in choices:
        target = " " + choice.strip()
        target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False).input_ids.to(bundle.device)
        input_ids = torch.cat([prompt_ids, target_ids], dim=1)
        outputs = model(input_ids=input_ids)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        target_len = target_ids.shape[1]
        start = labels.shape[1] - target_len
        target_logits = logits[:, start:, :]
        target_labels = labels[:, start:]
        log_probs = torch.log_softmax(target_logits, dim=-1)
        token_scores = log_probs.gather(-1, target_labels.unsqueeze(-1)).squeeze(-1)
        scores.append(float(token_scores.sum().item()))
    return scores

