"""NLP Pipeline for PII scrubbing, keyword/entity extraction, and sentiment analysis."""

from __future__ import annotations

import re
import time
from typing import Any

from app.security import mask_pii, sanitize_text

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "hello", "hey",
        "hi", "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on",
        "or", "our", "please", "so", "that", "the", "their", "them", "there",
        "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
        "which", "who", "will", "with", "would", "you", "your",
    }
)

NEGATIVE_WORDS = frozenset(
    {
        "angry", "broken", "cancel", "charged", "complaint", "crash", "crashed",
        "damaged", "delay", "delayed", "disappointed", "double", "duplicate",
        "error", "failed", "failing", "frustrated", "late", "lost", "missing",
        "never", "problem", "refund", "terrible", "unable", "unacceptable",
        "unauthorized", "urgent", "worst", "wrong",
    }
)

POSITIVE_WORDS = frozenset(
    {
        "awesome", "excellent", "fast", "good", "great", "helpful", "love",
        "perfect", "resolved", "thank", "thanks", "wonderful", "working",
    }
)

URGENT_WORDS = frozenset(
    {
        "asap", "critical", "emergency", "immediately", "lockout", "outage",
        "production", "security", "unauthorized", "urgent",
    }
)


class NLPPipelineService:
    """Fast NLP preprocessor ensuring PII protection and <1.5s processing latency."""

    def analyze_text(self, raw_text: str) -> dict[str, Any]:
        start = time.perf_counter()
        sanitized = sanitize_text(raw_text, scrub_pii=False)
        scrubbed_text, pii_counts = mask_pii(sanitized)

        order_ids = sorted(
            {m.upper().lstrip("#") for m in re.findall(r"\bORD-\d{3,6}\b", sanitized, re.IGNORECASE)}
        )
        amounts = re.findall(r"\$\d+(?:\.\d{1,2})?", sanitized)
        error_codes = sorted(
            {
                m.upper()
                for m in re.findall(r"\b(?:ERR[_-]\d{3}|[45]\d{2})\b", sanitized, re.IGNORECASE)
            }
        )
        plans = sorted(
            {
                m.lower()
                for m in re.findall(r"\b(basic|pro|enterprise|annual|monthly)\b", sanitized, re.IGNORECASE)
            }
        )

        raw_words = re.findall(r"[a-z0-9_-]{2,}", scrubbed_text.lower())
        keywords: list[str] = []
        seen: set[str] = set()
        for word in raw_words:
            if word in STOPWORDS or word.startswith("[") or word in seen:
                continue
            seen.add(word)
            keywords.append(word)
            if len(keywords) >= 8:
                break

        word_set = set(raw_words)
        neg_hits = len(word_set & NEGATIVE_WORDS)
        pos_hits = len(word_set & POSITIVE_WORDS)
        urgent_hits = len(word_set & URGENT_WORDS)

        if urgent_hits > 0:
            sentiment = "urgent"
        elif neg_hits > pos_hits:
            sentiment = "negative"
        elif pos_hits > neg_hits:
            sentiment = "positive"
        else:
            sentiment = "neutral"

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return {
            "scrubbed_text": scrubbed_text,
            "pii_counts": pii_counts,
            "pii_redacted_total": sum(pii_counts.values()),
            "keywords": keywords,
            "entities": {
                "order_id": order_ids,
                "amount": amounts,
                "error_code": error_codes,
                "plan": plans,
            },
            "sentiment": sentiment,
            "token_count": len(raw_words),
            "latency_ms": latency_ms,
        }
