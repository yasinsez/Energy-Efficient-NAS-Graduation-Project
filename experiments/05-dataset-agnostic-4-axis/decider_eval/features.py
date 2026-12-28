"""Dataset-agnostic exact tokenizer system-geometry features & head+tail windowing."""

from __future__ import annotations

import math
import time

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


class ExactTokenizerFeatureExtractor:
    """Compute strictly dataset-agnostic system features using the target LLM's exact fast Rust tokenizer."""

    def __init__(self, model_id: str = "Qwen/Qwen3-14B") -> None:
        self.model_id = model_id
        tok_path = hf_hub_download(model_id, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_path)

    def _chat_template_non_thinking(self, prompt_text: str) -> str:
        # Official Qwen3 non-thinking chat template matching OpenRouter/vLLM prompt_tokens exactly
        return f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def count_exact_tokens(self, prompt_text: str) -> tuple[int, float]:
        t0 = time.perf_counter()
        enc = self.tokenizer.encode(self._chat_template_non_thinking(prompt_text), add_special_tokens=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return len(enc.ids), dt_ms

    def extract(self, prompt_text: str) -> tuple[dict[str, float], float]:
        """Extract strictly dataset-agnostic, physics-grounded tokenizer geometry features."""
        t0 = time.perf_counter()
        orig_chars = len(prompt_text)

        # Exact templated prompt tokens (matches Qwen3-14B prefill L_in exactly)
        templ_enc = self.tokenizer.encode(self._chat_template_non_thinking(prompt_text), add_special_tokens=False)
        exact_input_tokens = max(1, len(templ_enc.ids))

        # Raw content token IDs for pure BPE compression & lexical repetition ratios (zero task keywords)
        content_enc = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        content_ids = content_enc.ids
        exact_content_tokens = max(1, len(content_ids))

        log_input_tokens = math.log10(float(exact_input_tokens))
        is_prefill_heavy_2k = 1.0 if exact_input_tokens >= 2000 else 0.0
        chars_per_token = float(orig_chars) / float(exact_content_tokens)
        unique_token_ratio = float(len(set(content_ids))) / float(exact_content_tokens) if content_ids else 1.0

        dt_ms = (time.perf_counter() - t0) * 1000.0
        feats = {
            "orig_chars": float(orig_chars),
            "exact_input_tokens": float(exact_input_tokens),
            "exact_content_tokens": float(exact_content_tokens),
            "log_input_tokens": float(round(log_input_tokens, 5)),
            "is_prefill_heavy_2k": float(is_prefill_heavy_2k),
            "chars_per_token": float(round(chars_per_token, 5)),
            "unique_token_ratio": float(round(unique_token_ratio, 5)),
        }
        return feats, dt_ms


def make_head_tail_window(text: str, max_chars: int, head_ratio: float = 0.65) -> str:
    """Keep both head and tail (where trailing questions/choices live) within max_chars."""
    if len(text) <= max_chars:
        return text
    sep = "\n\n[...]\n\n"
    budget = max(200, max_chars - len(sep))
    head_len = int(budget * head_ratio)
    tail_len = budget - head_len
    return text[:head_len] + sep + text[-tail_len:]
