"""Scikit-learn TF-IDF Intent Classifier (with optional Hugging Face support)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.config import DEFAULT_CONFIDENCE_THRESHOLD, USE_HF_EMBEDDINGS
from app.security import mask_pii, sanitize_text

TRAINING_CORPUS: dict[str, list[str]] = {
    "order_status": [
        "where is my order",
        "track my order status",
        "check status of order ORD-1042",
        "what is the tracking number for my purchase",
        "has my package shipped yet",
        "when will my order arrive",
        "order lookup for ORD-1088",
        "can you check my recent order",
        "my shipment status shows processing",
        "is my parcel out for delivery",
        "track package ORD-2015",
        "provide delivery ETA for my order",
        "did my item dispatch from warehouse",
        "check order tracking details",
    ],
    "billing_refund": [
        "i want a refund for my order",
        "request refund for duplicate charge",
        "i was charged twice on my credit card",
        "please issue a refund for order ORD-1042",
        "why is my invoice amount higher",
        "unexpected charge on my billing statement",
        "refund my money back",
        "download my latest billing invoice",
        "dispute a billing charge",
        "overcharged on my monthly bill",
        "how long does a refund take",
        "cancel and refund purchase ORD-3091",
        "billing error on my account",
        "credit back my payment",
    ],
    "technical_issue": [
        "the app keeps crashing on startup",
        "getting 500 internal server error",
        "API integration returning 404 error",
        "software bug when exporting report",
        "dashboard fails to load properly",
        "screen freezes when clicking submit",
        "webhook is not firing events",
        "getting connection timeout error",
        "the mobile app won't sync data",
        "audio cuts out on my wireless headset",
        "device firmware update failed",
        "system throws ERR_502 bad gateway",
        "feature is broken after latest update",
        "troubleshoot error message in portal",
    ],
    "account_access": [
        "i forgot my password and cannot log in",
        "reset my account password",
        "my account is locked out",
        "two factor authentication code not working",
        "cannot sign into my profile",
        "change my login email address",
        "unlock my suspended user account",
        "did not receive verification email",
        "MFA token expired during login",
        "update my security credentials",
        "i am locked out after too many attempts",
        "send password reset link",
        "invalid credentials error when signing in",
        "recover access to my account",
    ],
    "subscription_change": [
        "upgrade my plan to enterprise",
        "downgrade my subscription tier",
        "cancel my recurring subscription",
        "switch from monthly to annual billing",
        "how do i pause my membership",
        "change subscription seats for my team",
        "stop auto renewal on my plan",
        "upgrade to pro plan",
        "cancel my membership before renewal",
        "add five more licenses to subscription",
        "modify my subscription package",
        "renew my expired subscription",
        "switch subscription tier",
        "terminate my paid plan",
    ],
    "shipping_delay": [
        "my package is delayed and past due",
        "delivery is late by three days",
        "shipment stuck in transit for a week",
        "carrier missed the delivery window",
        "why is shipping taking so long",
        "my order ORD-2015 has not arrived on time",
        "package lost in transit",
        "expedite my delayed shipment",
        "tracking has not updated for days",
        "delivery date keeps getting pushed back",
        "urgent shipping delay complaint",
        "where is my overdue parcel",
        "shipping carrier delayed my item",
        "package arrived damaged or missing",
    ],
    "human_escalation": [
        "let me speak to a human agent",
        "transfer me to a live representative",
        "i need to talk to a real person",
        "connect me with customer support manager",
        "escalate this ticket to a human",
        "stop bot and get a supervisor",
        "live agent please",
        "handover to support specialist",
        "i want human assistance right now",
        "can a human representative call me",
        "put me through to a support engineer",
        "talk to someone on the support team",
        "escalate my issue immediately",
        "connect me to live chat agent",
    ],
    "general_faq": [
        "what are your customer support hours",
        "where are you located",
        "what payment methods do you accept",
        "do you offer a free trial",
        "what is your return policy",
        "how do i contact support",
        "do you have a student or nonprofit discount",
        "tell me about your warranty coverage",
        "what currencies are supported",
        "how does your service work",
        "where can i read the documentation",
        "what is included in the pro tier",
        "do you ship internationally",
        "general information about your company",
    ],
}


class IntentClassifierService:
    """Scikit-learn TF-IDF + LogisticRegression classifier with optional Hugging Face pipeline."""

    def __init__(self) -> None:
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
                ("clf", LogisticRegression(C=4.5, max_iter=500)),
            ]
        )
        self.hf_classifier: Any = None
        self.model_name = "sklearn-tfidf-logreg-v2"
        self._fit()

        if USE_HF_EMBEDDINGS:
            self._try_init_hf()

    def _fit(self) -> None:
        texts: list[str] = []
        labels: list[str] = []
        for intent, samples in TRAINING_CORPUS.items():
            for sample in samples:
                texts.append(sample)
                labels.append(intent)
        self.pipeline.fit(texts, labels)
        self.classes: list[str] = list(self.pipeline.classes_)

    def _try_init_hf(self) -> None:
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore

            self.hf_classifier = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
            self.model_name = "sklearn+huggingface-hybrid"
        except Exception:
            self.hf_classifier = None

    def classify_intent(
        self,
        text: str,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        scrubbed, _ = mask_pii(sanitize_text(text, scrub_pii=False))

        tfidf = self.pipeline.named_steps["tfidf"]
        q_vec = tfidf.transform([scrubbed])
        if q_vec.nnz == 0:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return {
                "predicted_intent": "unknown",
                "confidence": 0.15,
                "threshold": threshold,
                "above_threshold": False,
                "alternatives": [],
                "model": self.model_name,
                "latency_ms": latency_ms,
            }

        probs = self.pipeline.predict_proba([scrubbed])[0]
        ranked_indices = np.argsort(probs)[::-1]
        top_idx = int(ranked_indices[0])
        top_intent = self.classes[top_idx]
        top_conf = round(float(probs[top_idx]), 4)

        alternatives = [
            {"intent": self.classes[int(i)], "confidence": round(float(probs[int(i)]), 4)}
            for i in ranked_indices[:3]
        ]

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return {
            "predicted_intent": top_intent,
            "confidence": top_conf,
            "threshold": threshold,
            "above_threshold": top_conf >= threshold,
            "alternatives": alternatives,
            "model": self.model_name,
            "latency_ms": latency_ms,
        }

    def evaluate_benchmark(self) -> dict[str, Any]:
        """Evaluate precision/accuracy and latency on a held-out customer support test suite."""
        held_out = [
            ("Could you check where my parcel ORD-1042 is right now?", "order_status"),
            ("Has my order shipped and what is the tracking code?", "order_status"),
            ("I noticed a duplicate charge on my card, need a refund", "billing_refund"),
            ("Please refund order ORD-1088 to my payment method", "billing_refund"),
            ("The dashboard throws a 500 error whenever I click export", "technical_issue"),
            ("My headset firmware update keeps crashing", "technical_issue"),
            ("Reset my password please, my account is locked out", "account_access"),
            ("I am not receiving my MFA code to log into my profile", "account_access"),
            ("Can I upgrade my subscription to the enterprise plan?", "subscription_change"),
            ("Please cancel my recurring monthly membership", "subscription_change"),
            ("My delivery is late by four days and stuck in transit", "shipping_delay"),
            ("Why has shipping on ORD-2015 been delayed for a week?", "shipping_delay"),
            ("Connect me with a human support agent right away", "human_escalation"),
            ("I want to speak to a real person or supervisor", "human_escalation"),
            ("What are your support hours and return policy?", "general_faq"),
            ("Do you accept international payment methods?", "general_faq"),
        ]
        correct = 0
        latencies: list[float] = []
        for query, expected in held_out:
            res = self.classify_intent(query)
            latencies.append(res["latency_ms"])
            if res["predicted_intent"] == expected:
                correct += 1

        accuracy = round(correct / len(held_out), 4)
        return {
            "samples": len(held_out),
            "correct": correct,
            "accuracy": accuracy,
            "avg_latency_ms": round(float(np.mean(latencies)), 3),
            "max_latency_ms": round(float(np.max(latencies)), 3),
            "model": self.model_name,
        }
