from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


@dataclass
class RetrievedDocument:
    text: str
    score: float
    doc_id: str


class BGERetriever:
    def __init__(
        self,
        docs: list[dict],
        model_name: str = "BAAI/bge-small-en-v1.5",
        normalize_embeddings: bool = True,
    ) -> None:
        self.docs = docs
        self.normalize_embeddings = normalize_embeddings
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.doc_texts = [doc["text"] for doc in docs]
        self.doc_matrix = self.model.encode(
            self.doc_texts,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        query_vec = self.model.encode(
            [query],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        scores = np.dot(self.doc_matrix, query_vec)
        ranked = scores.argsort()[::-1][:top_k]
        return [
            RetrievedDocument(
                text=self.docs[idx]["text"],
                score=float(scores[idx]),
                doc_id=str(self.docs[idx]["id"]),
            )
            for idx in ranked
        ]

