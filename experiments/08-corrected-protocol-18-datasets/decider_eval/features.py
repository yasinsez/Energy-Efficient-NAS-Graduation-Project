"""Strictly model-agnostic and dataset-agnostic prompt geometry features.

ZERO regular expressions (`re` is not imported), ZERO task keywords, ZERO model/tokenizer dependency.
"""

from __future__ import annotations

import math
import time
import zlib
from collections import Counter


MODEL_FREE_KEYS = [
    "log10_chars",
    "log10_words",
    "chars_per_word",
    "newline_per_word",
    "shannon_byte_entropy",
    "zlib_compression_ratio",
]


def extract_model_free_geometry(text: str) -> tuple[dict[str, float], float]:
    """
    Extract 6 universal, model-free and dataset-agnostic structural & information-theoretic
    features from raw UTF-8 text (<0.1 ms median on CPU, zero tokenizer/model dependency, zero regexes).
    """
    t0 = time.perf_counter()
    n_chars = max(1, len(text))
    utf8_bytes = text.encode("utf-8", errors="replace")
    n_bytes = max(1, len(utf8_bytes))

    words = text.split()
    n_words = max(1, len(words))
    non_ws_chars = sum(len(w) for w in words)
    n_lines = text.count("\n") + 1

    log10_chars = math.log10(float(n_chars))
    log10_words = math.log10(float(n_words))
    chars_per_word = float(non_ws_chars) / float(n_words)
    newline_per_word = float(n_lines) / float(n_words)

    byte_counts = Counter(utf8_bytes)
    inv_n = 1.0 / float(n_bytes)
    shannon_byte_entropy = -sum((cnt * inv_n) * math.log2(cnt * inv_n) for cnt in byte_counts.values())

    compressed_bytes = len(zlib.compress(utf8_bytes, level=6))
    zlib_compression_ratio = float(compressed_bytes) / float(n_bytes)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    feats = {
        "n_chars": float(n_chars),
        "n_words": float(n_words),
        "n_lines": float(n_lines),
        "log10_chars": round(log10_chars, 5),
        "log10_words": round(log10_words, 5),
        "chars_per_word": round(chars_per_word, 5),
        "newline_per_word": round(newline_per_word, 5),
        "shannon_byte_entropy": round(shannon_byte_entropy, 5),
        "zlib_compression_ratio": round(zlib_compression_ratio, 5),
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
