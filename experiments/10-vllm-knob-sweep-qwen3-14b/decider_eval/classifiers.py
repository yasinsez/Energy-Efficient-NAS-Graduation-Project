"""Model- and dataset-agnostic classifiers & feature extractors for 12-dataset OOD profiling.

Contains:
1. OpenRouter8AxisDecisionsClassifier: scores 8 strictly dataset-/model-agnostic continuous axes
   in a single forward pass of perplexity/pplx-decider-v1.3:free (NO 5-class category question, NO regexes).
2. NvidiaLocalClassifier: runs nvidia/prompt-task-and-complexity-classifier locally on MPS/CUDA/CPU.
3. Strictly zero-shot (0-training-label, 0-regex) classification rules for Local NVIDIA, Pure Decider 8-Axis,
   and Fused (Model-Free + Local NVIDIA + Decider 8-Axis).
"""

from __future__ import annotations

import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from transformers import AutoConfig, AutoModel, AutoTokenizer

CATEGORIES = [
    "short_factual_qa",
    "math_reasoning",
    "code_generation",
    "long_context",
    "general_chat_summarization",
]

DECIDER_8AXIS_KEYS = [
    "exactness_sensitivity",
    "reasoning_complexity",
    "long_context_dependency",
    "executable_formal_output",
    "quantitative_calculation",
    "context_grounded_synthesis",
    "open_ended_creativity",
    "expected_output_length_log10",
]

DECIDER_LEGACY_4AXIS_KEYS = [
    "exactness_sensitivity",
    "reasoning_complexity",
    "long_context_dependency",
    "expected_output_length_log10",
]

NVIDIA_COMPLEXITY_KEYS = [
    "creativity_scope",
    "reasoning",
    "contextual_knowledge",
    "number_of_few_shots",
    "domain_knowledge",
    "no_label_reason",
    "constraint_ct",
]

NVIDIA_TASK_KEYS = [
    "Brainstorming",
    "Chatbot",
    "Classification",
    "Closed QA",
    "Code Generation",
    "Extraction",
    "Open QA",
    "Other",
    "Rewrite",
    "Summarization",
    "Text Generation",
    "Unknown",
]


@dataclass
class Decider8AxisResult:
    axes_8d: dict[str, float] = field(default_factory=dict)
    length_bin_probs: list[float] = field(default_factory=list)
    pred_out_tokens_arith: float | None = None
    pred_out_tokens_geo: float | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    cost_usd: float = 0.0
    resolved_model: str | None = None
    error: str | None = None


class OpenRouter8AxisDecisionsClassifier:
    """Thread-safe multi-question client for OpenRouter /api/alpha/decisions (8 continuous axes)."""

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
        self.min_interval_s = float(cfg.get("min_request_interval_s", 0.15))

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

    def score(self, state_text: str) -> Decider8AxisResult:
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
                        pred_arith = 64.0
                        pred_geo = 64.0

                    axes: dict[str, float] = {}
                    for q_name, q_spec in self.questions.items():
                        if q_name == "expected_output_length_bins":
                            continue
                        ans = answers.get(q_name, {})
                        if q_spec["type"] == "score" and ans.get("score") is not None:
                            axes[q_name] = round(
                                float(ans["score"]) / float(max(1, len(q_spec["criteria"]) - 1)), 5
                            )
                        elif q_spec["type"] == "noul" and ans.get("noul") is not None:
                            axes[q_name] = round(float(ans["noul"]), 5)
                        else:
                            axes[q_name] = 0.0

                    axes["expected_output_length_log10"] = round(math.log10(max(1.0, pred_arith)), 5)

                    usage = data.get("usage") or {}
                    return Decider8AxisResult(
                        axes_8d=axes,
                        length_bin_probs=[round(p, 5) for p in bin_probs],
                        pred_out_tokens_arith=round(pred_arith, 2),
                        pred_out_tokens_geo=round(pred_geo, 2),
                        latency_ms=round(dt_ms, 2),
                        input_tokens=int(usage.get("input_tokens") or 0),
                        cost_usd=float(usage.get("cost") or 0.0),
                        resolved_model=data.get("model"),
                        error=None,
                    )
                last_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                    continue
                return Decider8AxisResult({}, [], None, None, round(dt_ms, 2), 0, 0.0, None, last_err)
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                    continue
                return Decider8AxisResult({}, [], None, None, round(dt_ms, 2), 0, 0.0, None, last_err)
        return Decider8AxisResult({}, [], None, None, 0.0, 0, 0.0, None, last_err or "unknown error")


class MeanPooling(nn.Module):
    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask


class MulticlassHead(nn.Module):
    def __init__(self, input_size: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(input_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class NvidiaCustomModel(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        target_sizes: dict[str, int],
        task_type_map: dict[str, str],
        weights_map: dict[str, list[float]],
        divisor_map: dict[str, float],
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained("microsoft/DeBERTa-v3-base")
        self.target_sizes = list(target_sizes.values())
        self.task_type_map = task_type_map
        self.weights_map = weights_map
        self.divisor_map = divisor_map
        self.heads = [MulticlassHead(self.backbone.config.hidden_size, sz) for sz in self.target_sizes]
        for i, head in enumerate(self.heads):
            self.add_module(f"head_{i}", head)
        self.pool = MeanPooling()

    def forward_raw(self, batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        outputs = self.backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        pooled = self.pool(outputs.last_hidden_state, batch["attention_mask"])
        return [self.heads[k](pooled) for k in range(len(self.target_sizes))]


@dataclass
class NvidiaRawResult:
    nvidia_task_probs: dict[str, float] = field(default_factory=dict)
    complexity_features: dict[str, float] = field(default_factory=dict)
    nvidia_task_top1: str = ""
    nvidia_task_top2: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    device: str = "cpu"
    error: str | None = None


class NvidiaLocalClassifier:
    """Runs nvidia/prompt-task-and-complexity-classifier locally with accurate per-item timing."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.model_id = cfg.get("model", "nvidia/prompt-task-and-complexity-classifier")
        self.max_length = int(cfg.get("max_length", 512))

        req_dev = cfg.get("device", "auto")
        if req_dev == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(req_dev)

        self.config = AutoConfig.from_pretrained(self.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = NvidiaCustomModel.from_pretrained(
            self.model_id,
            target_sizes=self.config.target_sizes,
            task_type_map=self.config.task_type_map,
            weights_map=self.config.weights_map,
            divisor_map=self.config.divisor_map,
        )
        self.model.to(self.device)
        self.model.eval()

        # Warmup pass to exclude JIT/MPS init from item 1 latency
        with torch.no_grad():
            dummy = self.tokenizer(
                ["Prompt: Warmup sentence."],
                return_tensors="pt",
                add_special_tokens=True,
                max_length=self.max_length,
                padding=True,
                truncation=True,
            )
            dummy = {k: v.to(self.device) for k, v in dummy.items()}
            _ = self.model.forward_raw(dummy)
            self._sync()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def score(self, state_text: str) -> NvidiaRawResult:
        formatted = f"Prompt: {state_text}"
        self._sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            enc = self.tokenizer(
                [formatted],
                return_tensors="pt",
                add_special_tokens=True,
                max_length=self.max_length,
                padding=True,
                truncation=True,
            )
            n_toks = int(enc["input_ids"].shape[1])
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model.forward_raw(enc)
            self._sync()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        task_sm = torch.softmax(logits[0], dim=1)[0].detach().cpu().numpy()
        task_probs: dict[str, float] = {
            self.config.task_type_map[str(i)]: float(task_sm[i]) for i in range(len(task_sm))
        }
        ranked = sorted(task_probs.items(), key=lambda kv: -kv[1])
        top1_name = ranked[0][0]
        top2_name = ranked[1][0] if len(ranked) > 1 and ranked[1][1] >= 0.1 else "NA"

        comp: dict[str, float] = {}
        for idx, target in enumerate(NVIDIA_COMPLEXITY_KEYS, start=1):
            sm = torch.softmax(logits[idx], dim=1)[0].detach().cpu().numpy()
            weights = np.asarray(self.config.weights_map[target], dtype=np.float64)
            score = float(np.sum(sm * weights) / float(self.config.divisor_map[target]))
            if target == "number_of_few_shots" and score < 0.05:
                score = 0.0
            comp[target] = round(score, 5)

        return NvidiaRawResult(
            nvidia_task_probs=task_probs,
            complexity_features=comp,
            nvidia_task_top1=top1_name,
            nvidia_task_top2=top2_name,
            latency_ms=round(dt_ms, 2),
            input_tokens=n_toks,
            device=str(self.device),
            error=None,
        )


def zero_shot_nvidia_classify(
    nvidia_task_probs: dict[str, float],
    nvidia_complexity: dict[str, float],
    full_prompt_chars: float,
    reasoning_center: float = 0.22,
) -> tuple[str, dict[str, float]]:
    """Untrained, model-agnostic zero-shot 5-class classifier from local NVIDIA DeBERTa-v3 + n_chars."""
    if full_prompt_chars >= 8000.0:
        return "long_context", {c: (1.0 if c == "long_context" else 0.0) for c in CATEGORIES}

    p_code = float(nvidia_task_probs.get("Code Generation", 0.0))
    p_qa_raw = float(
        nvidia_task_probs.get("Open QA", 0.0)
        + nvidia_task_probs.get("Closed QA", 0.0)
        + nvidia_task_probs.get("Classification", 0.0)
        + nvidia_task_probs.get("Extraction", 0.0)
    )
    p_chat_sum = float(
        nvidia_task_probs.get("Summarization", 0.0)
        + nvidia_task_probs.get("Chatbot", 0.0)
        + nvidia_task_probs.get("Text Generation", 0.0)
        + nvidia_task_probs.get("Rewrite", 0.0)
        + nvidia_task_probs.get("Brainstorming", 0.0)
        + nvidia_task_probs.get("Other", 0.0)
        + nvidia_task_probs.get("Unknown", 0.0)
    )

    r = float(nvidia_complexity.get("reasoning", 0.0))
    w_math = 1.0 / (1.0 + math.exp(-(r - reasoning_center) / 0.05))
    p_math = p_qa_raw * w_math
    p_qa = p_qa_raw * (1.0 - w_math)

    probs = {
        "short_factual_qa": p_qa,
        "math_reasoning": p_math,
        "code_generation": p_code,
        "long_context": 0.0,
        "general_chat_summarization": p_chat_sum,
    }
    s = sum(probs.values()) or 1.0
    probs = {k: v / s for k, v in probs.items()}
    pred = max(probs.items(), key=lambda kv: kv[1])[0]
    return pred, probs


def zero_shot_decider_8axis_classify(
    axes_8d: dict[str, float],
    full_prompt_chars: float,
) -> tuple[str, dict[str, float]]:
    """
    Strictly zero-shot (0 training labels, 0 5-class Decider prompt) classifier from the 8 continuous
    Decider axes + physical model-free length boundary (>= 8,000 chars).
    """
    if full_prompt_chars >= 8000.0:
        return "long_context", {c: (1.0 if c == "long_context" else 0.0) for c in CATEGORIES}

    d_code = float(axes_8d.get("executable_formal_output", 0.0))
    d_math = float(axes_8d.get("quantitative_calculation", 0.0))
    exact = float(axes_8d.get("exactness_sensitivity", 0.0))
    creat = float(axes_8d.get("open_ended_creativity", 0.0))

    d_chat = max(creat, 1.0 - exact)
    d_qa = exact * (1.0 - max(d_code, d_math))

    raw = {
        "short_factual_qa": max(0.0, d_qa),
        "math_reasoning": max(0.0, d_math),
        "code_generation": max(0.0, d_code),
        "long_context": 0.0,
        "general_chat_summarization": max(0.0, d_chat),
    }
    s = sum(raw.values()) or 1.0
    probs = {k: v / s for k, v in raw.items()}
    pred = max(probs.items(), key=lambda kv: kv[1])[0]
    return pred, probs


def zero_shot_decider_8axis_nolen_classify(axes_8d: dict[str, float]) -> tuple[str, dict[str, float]]:
    """
    Length-free variant (no n_chars rule, and the Decider input carries NO length header).
    Frozen in git BEFORE Set C is scored; never edited afterwards.
    """
    code = float(axes_8d.get("executable_formal_output", 0.0))
    math_ = float(axes_8d.get("quantitative_calculation", 0.0))
    lctx = float(axes_8d.get("long_context_dependency", 0.0))
    exact = float(axes_8d.get("exactness_sensitivity", 0.0))
    creat = float(axes_8d.get("open_ended_creativity", 0.0))
    raw = {
        "code_generation": code,
        "math_reasoning": math_,
        "long_context": lctx * (1.0 - max(code, math_)) * exact,
        "general_chat_summarization": max(creat, 1.0 - exact),
        "short_factual_qa": exact * (1.0 - max(code, math_, lctx)),
    }
    s = sum(raw.values()) or 1.0
    probs = {k: v / s for k, v in raw.items()}
    return max(probs.items(), key=lambda kv: kv[1])[0], probs


def zero_shot_decider_8axis_nolen_v2_classify(axes_8d: dict[str, float]) -> tuple[str, dict[str, float]]:
    """
    Alternative length-free variant (v2, revised after seeing Set B's QMSum result and frozen BEFORE Set C):
    does not multiply long_context by exactness_sensitivity so long summarization is retained.
    """
    code = float(axes_8d.get("executable_formal_output", 0.0))
    math_ = float(axes_8d.get("quantitative_calculation", 0.0))
    lctx = float(axes_8d.get("long_context_dependency", 0.0))
    exact = float(axes_8d.get("exactness_sensitivity", 0.0))
    creat = float(axes_8d.get("open_ended_creativity", 0.0))
    raw = {
        "code_generation": code,
        "math_reasoning": math_,
        "long_context": lctx,
        "general_chat_summarization": max(creat, 1.0 - exact) * (1.0 - lctx),
        "short_factual_qa": exact * (1.0 - max(code, math_, lctx)),
    }
    s = sum(raw.values()) or 1.0
    probs = {k: v / s for k, v in raw.items()}
    return max(probs.items(), key=lambda kv: kv[1])[0], probs


def zero_shot_fused_classify(
    axes_8d: dict[str, float],
    nvidia_task_probs: dict[str, float],
    nvidia_complexity: dict[str, float],
    full_prompt_chars: float,
) -> tuple[str, dict[str, float]]:
    """Untrained 50/50 probability fusion of Pure Decider 8-Axis and Local NVIDIA DeBERTa-v3."""
    if full_prompt_chars >= 8000.0:
        return "long_context", {c: (1.0 if c == "long_context" else 0.0) for c in CATEGORIES}

    _, p_dec = zero_shot_decider_8axis_classify(axes_8d, full_prompt_chars)
    _, p_nv = zero_shot_nvidia_classify(nvidia_task_probs, nvidia_complexity, full_prompt_chars)
    probs = {c: 0.5 * p_dec[c] + 0.5 * p_nv[c] for c in CATEGORIES}
    pred = max(probs.items(), key=lambda kv: kv[1])[0]
    return pred, probs
