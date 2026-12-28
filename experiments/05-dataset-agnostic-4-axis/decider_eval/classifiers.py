"""OpenRouter client for dataset-agnostic 4-axis Decider v1.3 scoring (NO 5-class category question)."""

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
class DeciderResult:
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


class OpenRouter4AxisDecisionsClassifier:
    """Thread-safe 4-axis client for OpenRouter /api/alpha/decisions (zero category/task labels)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")
        self.endpoint = cfg.get("endpoint", "https://openrouter.ai/api/alpha/decisions")
        self.model = cfg["model"]
        self.questions = cfg["questions"]
        assert "category" not in self.questions, "5-class category question must be removed!"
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

    def score(self, state_text: str) -> DeciderResult:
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
                        if q_name == "expected_output_length_bins":
                            continue
                        ans = answers.get(q_name, {})
                        if q_spec["type"] == "score" and ans.get("score") is not None:
                            sem[q_name] = float(ans["score"]) / float(max(1, len(q_spec["criteria"]) - 1))
                        elif q_spec["type"] == "noul" and ans.get("noul") is not None:
                            sem[q_name] = float(ans["noul"])

                    usage = data.get("usage") or {}
                    return DeciderResult(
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
                return DeciderResult([], None, None, None, {}, dt_ms, 0, 0.0, None, last_err)
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                    continue
                return DeciderResult([], None, None, None, {}, dt_ms, 0, 0.0, None, last_err)
        return DeciderResult([], None, None, None, {}, 0.0, 0, 0.0, None, last_err or "unknown error")
