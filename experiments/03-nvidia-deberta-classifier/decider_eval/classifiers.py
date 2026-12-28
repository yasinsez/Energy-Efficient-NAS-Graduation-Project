"""Local inference wrapper for nvidia/prompt-task-and-complexity-classifier (DeBERTa-v3-base)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from transformers import AutoConfig, AutoModel, AutoTokenizer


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
class NvidiaClassificationResult:
    predicted_category: str
    probabilities: dict[str, float]
    confidence: float
    nvidia_task_probs: dict[str, float] = field(default_factory=dict)
    nvidia_task_top1: str = ""
    nvidia_task_top2: str = ""
    complexity_features: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    input_tokens: int = 0
    device: str = "cpu"
    error: str | None = None


class NvidiaLocalClassifier:
    """Runs nvidia/prompt-task-and-complexity-classifier locally with accurate per-item timing."""

    COMPLEXITY_ORDER = [
        "creativity_scope",
        "reasoning",
        "contextual_knowledge",
        "number_of_few_shots",
        "domain_knowledge",
        "no_label_reason",
        "constraint_ct",
    ]

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.model_id = cfg.get("model", "nvidia/prompt-task-and-complexity-classifier")
        self.max_length = int(cfg.get("max_length", 512))
        self.long_tok_thresh = float(cfg.get("long_context_token_threshold", 2000))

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

        # Warmup forward pass so first real item timing excludes MPS/JIT initialization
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

    def close(self) -> None:
        pass

    def _zero_shot_map_5class(
        self,
        task_probs: dict[str, float],
        comp: dict[str, float],
        est_input_tokens: float,
    ) -> tuple[str, dict[str, float]]:
        """Transparent, untrained heuristic mapping from NVIDIA 12-class + reasoning + O(1) length to 5 classes."""
        if est_input_tokens >= self.long_tok_thresh:
            return "long_context", {
                "short_factual_qa": 0.0,
                "math_reasoning": 0.0,
                "code_generation": 0.0,
                "long_context": 1.0,
                "general_chat_summarization": 0.0,
            }

        p_code = task_probs.get("Code Generation", 0.0)
        p_qa_raw = (
            task_probs.get("Open QA", 0.0)
            + task_probs.get("Closed QA", 0.0)
            + task_probs.get("Classification", 0.0)
            + task_probs.get("Extraction", 0.0)
        )
        p_chat_sum = (
            task_probs.get("Summarization", 0.0)
            + task_probs.get("Chatbot", 0.0)
            + task_probs.get("Text Generation", 0.0)
            + task_probs.get("Rewrite", 0.0)
            + task_probs.get("Brainstorming", 0.0)
            + task_probs.get("Other", 0.0)
            + task_probs.get("Unknown", 0.0)
        )
        r = float(np.clip(comp["reasoning"], 0.0, 1.0))
        # Split QA+reasoning mass by NVIDIA's continuous reasoning head
        p_math = p_qa_raw * r
        p_qa = p_qa_raw * (1.0 - r)
        probs_5 = {
            "short_factual_qa": p_qa,
            "math_reasoning": p_math,
            "code_generation": p_code,
            "long_context": 0.0,
            "general_chat_summarization": p_chat_sum,
        }
        s = sum(probs_5.values()) or 1.0
        probs_5 = {k: v / s for k, v in probs_5.items()}
        pred = max(probs_5.items(), key=lambda kv: kv[1])[0]
        return pred, probs_5

    def classify(self, state_text: str, est_input_tokens: float) -> NvidiaClassificationResult:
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

        # Task type full probability distribution
        task_sm = torch.softmax(logits[0], dim=1)[0].detach().cpu().numpy()
        task_probs: dict[str, float] = {
            self.config.task_type_map[str(i)]: float(task_sm[i]) for i in range(len(task_sm))
        }
        ranked = sorted(task_probs.items(), key=lambda kv: -kv[1])
        top1_name, top1_p = ranked[0]
        top2_name = ranked[1][0] if len(ranked) > 1 and ranked[1][1] >= 0.1 else "NA"

        # 6 complexity dimensions + overall score
        comp: dict[str, float] = {}
        for idx, target in enumerate(self.COMPLEXITY_ORDER, start=1):
            sm = torch.softmax(logits[idx], dim=1)[0].detach().cpu().numpy()
            weights = np.asarray(self.config.weights_map[target], dtype=np.float64)
            score = float(np.sum(sm * weights) / float(self.config.divisor_map[target]))
            if target == "number_of_few_shots" and score < 0.05:
                score = 0.0
            comp[target] = round(score, 5)

        comp["prompt_complexity_score"] = round(
            0.35 * comp["creativity_scope"]
            + 0.25 * comp["reasoning"]
            + 0.15 * comp["constraint_ct"]
            + 0.15 * comp["domain_knowledge"]
            + 0.05 * comp["contextual_knowledge"]
            + 0.05 * comp["number_of_few_shots"],
            5,
        )

        pred_5, probs_5 = self._zero_shot_map_5class(task_probs, comp, est_input_tokens)
        return NvidiaClassificationResult(
            predicted_category=pred_5,
            probabilities=probs_5,
            confidence=float(probs_5[pred_5]),
            nvidia_task_probs=task_probs,
            nvidia_task_top1=top1_name,
            nvidia_task_top2=top2_name,
            complexity_features=comp,
            latency_ms=dt_ms,
            input_tokens=n_toks,
            device=str(self.device),
            error=None,
        )


def build_classifier(cfg: dict[str, Any]) -> NvidiaLocalClassifier:
    backend = cfg.get("backend", "nvidia_deberta_local")
    if backend == "nvidia_deberta_local":
        return NvidiaLocalClassifier(cfg)
    raise ValueError(f"Unsupported classifier backend: {backend}")
