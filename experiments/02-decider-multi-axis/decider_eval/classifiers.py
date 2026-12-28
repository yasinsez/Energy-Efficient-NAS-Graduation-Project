"""Multi-axis classifier client for OpenRouter Decisions API (Perplexity Decider v1.3)."""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class ClassificationResult:
    predicted_category: str | None
    probabilities: dict[str, float]
    confidence: float | None
    semantic_features: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    resolved_model: str | None = None
    provider: str | None = None
    error: str | None = None


class OpenRouterMultiAxisDecisionsClassifier:
    """Thread-safe multi-question client for OpenRouter /api/alpha/decisions."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")
        self.endpoint = cfg.get("endpoint", "https://openrouter.ai/api/alpha/decisions")
        self.model = cfg["model"]
        self.questions = cfg["questions"]
        self.timeout_s = float(cfg.get("timeout_s", 60.0))
        self.max_retries = int(cfg.get("max_retries", 5))
        self.min_interval_s = float(cfg.get("min_request_interval_s", 0.25))

        self._rate_lock = threading.Lock()
        self._last_req_ts = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(self.timeout_s, connect=15.0),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def _pace(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait = self.min_interval_s - (now - self._last_req_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_req_ts = time.monotonic()

    def classify(self, state_text: str) -> ClassificationResult:
        payload = {
            "model": self.model,
            "state": state_text,
            "questions": self.questions,
        }

        last_err = ""
        for attempt in range(self.max_retries + 1):
            self._pace()
            t0 = time.perf_counter()
            try:
                resp = self._client.post(self.endpoint, json=payload)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    answers = data.get("answers", {})
                    cat_ans = answers.get("category", {})
                    probs = {k: float(v) for k, v in (cat_ans.get("probabilities") or {}).items()}
                    choice = cat_ans.get("choice")
                    if not choice and probs:
                        choice = max(probs.items(), key=lambda kv: kv[1])[0]
                    conf = cat_ans.get("confidence")

                    # Extract continuous multi-axis semantic features normalized to [0, 1]
                    sem: dict[str, float] = {}
                    for q_name, q_spec in self.questions.items():
                        if q_name == "category":
                            continue
                        ans = answers.get(q_name, {})
                        q_type = q_spec["type"]
                        if q_type == "score" and ans.get("score") is not None:
                            denom = max(1, len(q_spec["criteria"]) - 1)
                            sem[q_name] = float(ans["score"]) / float(denom)
                        elif q_type == "noul" and ans.get("noul") is not None:
                            sem[q_name] = float(ans["noul"])

                    usage = data.get("usage") or {}
                    return ClassificationResult(
                        predicted_category=choice,
                        probabilities=probs,
                        confidence=float(conf) if conf is not None else None,
                        semantic_features=sem,
                        latency_ms=dt_ms,
                        input_tokens=int(usage.get("input_tokens") or 0),
                        output_tokens=int(usage.get("output_tokens") or 0),
                        cost_usd=float(usage.get("cost") or 0.0),
                        resolved_model=data.get("model"),
                        provider=data.get("provider"),
                        error=None,
                    )

                body_preview = resp.text[:300]
                last_err = f"HTTP {resp.status_code}: {body_preview}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after:
                        try:
                            backoff = float(retry_after)
                        except ValueError:
                            backoff = 2.0 * (2**attempt)
                    else:
                        backoff = min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5)
                    time.sleep(backoff)
                    continue
                return ClassificationResult(
                    predicted_category=None,
                    probabilities={},
                    confidence=None,
                    latency_ms=dt_ms,
                    error=last_err,
                )
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    backoff = min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5)
                    time.sleep(backoff)
                    continue
                return ClassificationResult(
                    predicted_category=None,
                    probabilities={},
                    confidence=None,
                    latency_ms=dt_ms,
                    error=last_err,
                )

        return ClassificationResult(
            predicted_category=None,
            probabilities={},
            confidence=None,
            error=last_err or "unknown error",
        )


def build_classifier(cfg: dict[str, Any]) -> OpenRouterMultiAxisDecisionsClassifier:
    backend = cfg.get("backend", "openrouter_decisions_multiaxis")
    if backend == "openrouter_decisions_multiaxis":
        return OpenRouterMultiAxisDecisionsClassifier(cfg)
    raise ValueError(f"Unsupported classifier backend: {backend}")
