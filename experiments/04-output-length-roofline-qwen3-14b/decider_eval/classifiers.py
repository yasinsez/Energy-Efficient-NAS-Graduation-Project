"""OpenRouter clients for Qwen3-14B ground-truth generation and Decider v1.3 9-bin length prediction."""

from __future__ import annotations

import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class GenerationResult:
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    finish_reason: str | None
    latency_ms: float
    cost_usd: float
    resolved_model: str | None
    output_preview: str = ""
    error: str | None = None


@dataclass
class DeciderResult:
    predicted_category: str | None
    category_probs: dict[str, float]
    length_bin_probs: list[float]
    length_score_raw: float | None
    pred_out_tokens_geo: float | None
    pred_out_tokens_arith: float | None
    semantic_features: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    input_tokens: int = 0
    cost_usd: float = 0.0
    resolved_model: str | None = None
    error: str | None = None


class OpenRouterQwenGenerator:
    """Thread-safe OpenRouter chat client to measure real qwen/qwen3-14b completion_tokens."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")
        self.endpoint = cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions")
        self.model = cfg["model"]
        self.temperature = float(cfg.get("temperature", 0.0))
        self.max_tokens = int(cfg.get("max_tokens", 2048))
        self.reasoning_enabled = bool(cfg.get("reasoning_enabled", False))
        self.timeout_s = float(cfg.get("timeout_s", 90.0))
        self.max_retries = int(cfg.get("max_retries", 5))
        self.min_interval_s = float(cfg.get("min_request_interval_s", 0.10))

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

    def generate(self, prompt_text: str) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning": {"enabled": self.reasoning_enabled},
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
                    if "error" in data and "choices" not in data:
                        last_err = f"API error: {str(data['error'])[:200]}"
                        if attempt < self.max_retries:
                            time.sleep(min(20.0, 1.5 * (2**attempt)))
                            continue
                        return GenerationResult(0, 0, 0, None, dt_ms, 0.0, None, "", last_err)
                    choice = data["choices"][0]
                    msg = choice.get("message") or {}
                    content = (msg.get("content") or "").replace("\n", " ")[:160]
                    usage = data.get("usage") or {}
                    comp_details = usage.get("completion_tokens_details") or {}
                    return GenerationResult(
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                        reasoning_tokens=int(comp_details.get("reasoning_tokens") or 0),
                        finish_reason=choice.get("finish_reason"),
                        latency_ms=dt_ms,
                        cost_usd=float(usage.get("cost") or 0.0),
                        resolved_model=data.get("model"),
                        output_preview=content,
                        error=None,
                    )
                last_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                    continue
                return GenerationResult(0, 0, 0, None, dt_ms, 0.0, None, "", last_err)
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                    continue
                return GenerationResult(0, 0, 0, None, dt_ms, 0.0, None, "", last_err)
        return GenerationResult(0, 0, 0, None, 0.0, 0.0, None, "", last_err or "unknown error")


class OpenRouterMultiAxisDecisionsClassifier:
    """Thread-safe multi-question client for OpenRouter /api/alpha/decisions with 9-bin length head."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")
        self.endpoint = cfg.get("endpoint", "https://openrouter.ai/api/alpha/decisions")
        self.model = cfg["model"]
        self.questions = cfg["questions"]
        self.bin_midpoints = [float(x) for x in cfg["length_bin_midpoints"]]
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

    def classify(self, state_text: str) -> DeciderResult:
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
                    cat_probs = {k: float(v) for k, v in (cat_ans.get("probabilities") or {}).items()}
                    choice = cat_ans.get("choice") or (max(cat_probs.items(), key=lambda kv: kv[1])[0] if cat_probs else None)

                    len_ans = answers.get("expected_output_length_bins", {})
                    raw_bin_probs = len_ans.get("probabilities") or {}
                    n_bins = len(self.bin_midpoints)
                    bin_probs = [float(raw_bin_probs.get(str(i), 0.0)) for i in range(n_bins)]
                    s_p = sum(bin_probs)
                    if s_p > 0:
                        bin_probs = [p / s_p for p in bin_probs]
                        pred_arith = sum(p * m for p, m in zip(bin_probs, self.bin_midpoints))
                        pred_geo = math.exp(sum(p * math.log(m) for p, m in zip(bin_probs, self.bin_midpoints)))
                    else:
                        pred_arith = None
                        pred_geo = None
                    len_score = float(len_ans["score"]) if len_ans.get("score") is not None else None

                    sem: dict[str, float] = {}
                    for q_name, q_spec in self.questions.items():
                        if q_name in ("category", "expected_output_length_bins"):
                            continue
                        ans = answers.get(q_name, {})
                        if q_spec["type"] == "score" and ans.get("score") is not None:
                            sem[q_name] = float(ans["score"]) / float(max(1, len(q_spec["criteria"]) - 1))
                        elif q_spec["type"] == "noul" and ans.get("noul") is not None:
                            sem[q_name] = float(ans["noul"])

                    usage = data.get("usage") or {}
                    return DeciderResult(
                        predicted_category=choice,
                        category_probs=cat_probs,
                        length_bin_probs=bin_probs,
                        length_score_raw=len_score,
                        pred_out_tokens_geo=pred_geo,
                        pred_out_tokens_arith=pred_arith,
                        semantic_features=sem,
                        latency_ms=dt_ms,
                        input_tokens=int(usage.get("input_tokens") or 0),
                        cost_usd=float(usage.get("cost") or 0.0),
                        resolved_model=data.get("model"),
                        error=None,
                    )
                last_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                    continue
                return DeciderResult(None, {}, [], None, None, None, {}, dt_ms, 0, 0.0, None, last_err)
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                    continue
                return DeciderResult(None, {}, [], None, None, None, {}, dt_ms, 0, 0.0, None, last_err)
        return DeciderResult(None, {}, [], None, None, None, {}, 0.0, 0, 0.0, None, last_err or "unknown error")
