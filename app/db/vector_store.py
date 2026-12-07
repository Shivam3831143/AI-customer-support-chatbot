"""Vector Store for Support Knowledge Base semantic search and RAG retrieval."""

from __future__ import annotations

import pickle
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import USE_HF_EMBEDDINGS, VECTOR_INDEX_PATH
from app.security import utc_iso

DEFAULT_KB_SEEDS = [
    {
        "doc_id": "kb-seed-returns",
        "title": "Return & Refund Policy",
        "text": (
            "Customers may request a full refund within 30 days of delivery. "
            "Approved refunds are credited back to the original payment method within 3 to 5 business days. "
            "Duplicate billing charges are eligible for immediate automated refund verification."
        ),
        "source": "builtin_policy",
    },
    {
        "doc_id": "kb-seed-shipping",
        "title": "Shipping & Carrier Delay SLA",
        "text": (
            "Standard shipping delivers within 3 to 5 business days. Express orders arrive within 1 to 2 business days. "
            "If tracking shows no movement for 48 hours or an order is marked delayed, our logistics team opens a priority carrier trace."
        ),
        "source": "builtin_policy",
    },
    {
        "doc_id": "kb-seed-security",
        "title": "Account Security & MFA Recovery",
        "text": (
            "Accounts lock automatically after 5 failed sign-in attempts. Password reset and MFA recovery links remain active for 15 minutes. "
            "Inactive sessions expire automatically after 24 hours for security compliance."
        ),
        "source": "builtin_policy",
    },
    {
        "doc_id": "kb-seed-plans",
        "title": "Subscriptions, Tiers & Billing Cycles",
        "text": (
            "Available plans include Basic, Pro, and Enterprise tiers with monthly or annual billing. "
            "Upgrades take effect immediately with prorated billing, and cancellations remain active until the end of the current billing period."
        ),
        "source": "builtin_policy",
    },
]


class VectorStore:
    """Scikit-learn TF-IDF (or optional Hugging Face) semantic Vector Store."""

    def __init__(self, index_path: Path | str | None = VECTOR_INDEX_PATH) -> None:
        self.index_path = Path(index_path) if index_path else None
        self._lock = threading.RLock()
        self.chunks: list[dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix: Any = None
        self.hf_model: Any = None

        if USE_HF_EMBEDDINGS:
            self._try_load_hf_model()

        if not self._load_from_disk():
            self._seed_defaults()

    def _try_load_hf_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self.hf_model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            self.hf_model = None

    def _load_from_disk(self) -> bool:
        if not self.index_path or not self.index_path.exists():
            return False
        try:
            with self.index_path.open("rb") as f:
                data = pickle.load(f)
            self.chunks = data["chunks"]
            self._rebuild_index()
            return len(self.chunks) > 0
        except Exception:
            return False

    def _save_to_disk(self) -> None:
        if not self.index_path:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("wb") as f:
            pickle.dump({"chunks": self.chunks}, f)

    def _seed_defaults(self) -> None:
        for item in DEFAULT_KB_SEEDS:
            self.add_chunks(
                doc_id=item["doc_id"],
                title=item["title"],
                chunks=[item["text"]],
                source=item["source"],
                persist=False,
            )
        self._save_to_disk()

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self.matrix = None
            return
        texts = [f"{c['title']} {c['text']}" for c in self.chunks]
        if self.hf_model is not None:
            self.matrix = self.hf_model.encode(texts, normalize_embeddings=True)
        else:
            self.matrix = self.vectorizer.fit_transform(texts)

    def add_chunks(
        self,
        doc_id: str,
        title: str,
        chunks: list[str],
        source: str = "uploaded_doc",
        persist: bool = True,
    ) -> int:
        now = utc_iso()
        added = 0
        with self._lock:
            for idx, text in enumerate(chunks):
                cleaned = text.strip()
                if not cleaned:
                    continue
                self.chunks.append(
                    {
                        "chunk_id": f"chk-{uuid.uuid4().hex[:10]}",
                        "doc_id": doc_id,
                        "chunk_index": idx,
                        "title": title,
                        "text": cleaned,
                        "source": source,
                        "createdAt": now,
                    }
                )
                added += 1
            self._rebuild_index()
            if persist:
                self._save_to_disk()
        return added

    def search(self, query: str, top_k: int = 3, min_score: float = 0.08) -> list[dict[str, Any]]:
        with self._lock:
            if not self.chunks or self.matrix is None or not query.strip():
                return []

            if self.hf_model is not None:
                q_vec = self.hf_model.encode([query], normalize_embeddings=True)
                scores = np.dot(self.matrix, q_vec[0])
            else:
                q_vec = self.vectorizer.transform([query])
                scores = cosine_similarity(q_vec, self.matrix).flatten()

            ranked = np.argsort(scores)[::-1][:top_k]
            results: list[dict[str, Any]] = []
            for idx in ranked:
                score = float(scores[int(idx)])
                if score < min_score:
                    continue
                chunk = dict(self.chunks[int(idx)])
                chunk["score"] = round(score, 4)
                results.append(chunk)
            return results

    def stats(self) -> dict[str, Any]:
        with self._lock:
            doc_ids = {c["doc_id"] for c in self.chunks}
            return {
                "total_chunks": len(self.chunks),
                "total_documents": len(doc_ids),
                "encoder": "huggingface-minilm" if self.hf_model is not None else "sklearn-tfidf",
            }
