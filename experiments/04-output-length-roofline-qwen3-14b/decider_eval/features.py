"""Deterministic O(1) system-geometry & structural feature extraction (<0.1 ms/prompt)."""

from __future__ import annotations

import math
import re
import time

_CODE_PATTERNS = re.compile(
    r"\b(def |class |return |import |from |for |while |if __name__|try:|except |lambda )\b|>>>|```|->"
)
_MCQ_RE = re.compile(r"(?:^|\n)A\.\s.+\nB\.\s.+\nC\.\s", re.DOTALL)
_JSON_CSV_RE = re.compile(r'":\s*[\[{"0-9]|{\s*"|\[\s*"')


def extract_o1_features(full_prompt: str) -> tuple[dict[str, float], float]:
    """Compute O(1) deterministic geometry & structural features on the full prompt."""
    t0 = time.perf_counter()
    orig_chars = len(full_prompt)
    est_input_tokens = max(1.0, orig_chars / 4.0)
    log_input_tokens = math.log10(est_input_tokens)
    is_prefill_heavy_2k = 1.0 if est_input_tokens >= 2000.0 else 0.0

    # Inspect bounded sample (head 4k + tail 2k) for O(1) structural cues even on multi-MB contexts
    sample = full_prompt if orig_chars <= 6000 else (full_prompt[:4000] + "\n" + full_prompt[-2000:])
    s_len = max(1, len(sample))
    lines = sample.count("\n") + 1
    line_count_log = math.log10(max(1.0, full_prompt.count("\n") + 1.0))

    code_hits = len(_CODE_PATTERNS.findall(sample))
    code_syntax_score = min(1.0, code_hits / 6.0)

    math_chars = sum(1 for ch in sample if ch.isdigit() or ch in "+-*/=%$")
    math_digit_ratio = math_chars / s_len

    has_mcq_options = 1.0 if _MCQ_RE.search(sample) else 0.0

    json_hits = len(_JSON_CSV_RE.findall(sample))
    comma_per_line = sample.count(",") / max(1, lines)
    structured_data_score = min(1.0, (json_hits / 8.0) + (0.5 if comma_per_line >= 5.0 else 0.0))

    dt_ms = (time.perf_counter() - t0) * 1000.0
    feats = {
        "orig_chars": float(orig_chars),
        "est_input_tokens": float(round(est_input_tokens, 1)),
        "log_input_tokens": float(round(log_input_tokens, 4)),
        "is_prefill_heavy_2k": float(is_prefill_heavy_2k),
        "line_count_log": float(round(line_count_log, 4)),
        "code_syntax_score": float(round(code_syntax_score, 4)),
        "math_digit_ratio": float(round(math_digit_ratio, 4)),
        "has_mcq_options": float(has_mcq_options),
        "structured_data_score": float(round(structured_data_score, 4)),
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
