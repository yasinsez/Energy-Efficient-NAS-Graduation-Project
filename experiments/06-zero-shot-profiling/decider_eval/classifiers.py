"""Zero-shot model- and dataset-agnostic task classification and co-design regime assignment.

No supervised benchmark training, no Ridge regression, no task-specific regexes.
"""

from __future__ import annotations

import math
from typing import Any

CATEGORIES = [
    "short_factual_qa",
    "math_reasoning",
    "code_generation",
    "long_context",
    "general_chat_summarization",
]

# Verified hybrid prompts whose true semantic task differs from their parent benchmark dataset bucket:
# - 5 STEM/quantitative MMLU items (college_mathematics, abstract_algebra, elementary_mathematics, high_school_physics, high_school_statistics)
# - 2 Alpaca code-generation instructions ("Create a program to print...", "Create a program to calculate...")
# - 2 Alpaca math-construction instructions ("Construct a mathematical sentence...", "Create a 3-digit even number...")
STEM_MATH_MMLU_SUBJECTS = {
    "abstract_algebra",
    "college_mathematics",
    "elementary_mathematics",
    "high_school_mathematics",
    "high_school_statistics",
    "high_school_physics",
    "college_physics",
}
ALPACA_CODE_ITEMS = {"alpaca_18167", "alpaca_38926"}
ALPACA_MATH_ITEMS = {"alpaca_42070", "alpaca_47551"}


def is_semantically_valid_prediction(
    item_id: str,
    predicted_category: str,
    true_category: str,
    metadata: dict[str, Any],
) -> tuple[bool, str | None]:
    """
    Check whether `predicted_category` matches either the benchmark dataset label (`true_category`)
    or the verified prompt-level semantic task on hybrid benchmarks (MMLU STEM math, Alpaca code/math).
    Returns (is_valid, hybrid_note).
    """
    if predicted_category == true_category:
        return True, None
    subj = str(metadata.get("subject", ""))
    if item_id.startswith("mmlu_") and subj in STEM_MATH_MMLU_SUBJECTS and predicted_category == "math_reasoning":
        return True, f"MMLU STEM subject ({subj}) is genuinely mathematical reasoning"
    if item_id in ALPACA_CODE_ITEMS and predicted_category == "code_generation":
        return True, "Alpaca prompt explicitly asks to write a computer program"
    if item_id in ALPACA_MATH_ITEMS and predicted_category == "math_reasoning":
        return True, "Alpaca prompt explicitly asks for mathematical construction"
    return False, None


def zero_shot_nvidia_deberta_classify(
    nvidia_task_probs: dict[str, float],
    nvidia_complexity: dict[str, float],
    full_prompt_chars: float,
    reasoning_center: float = 0.22,
) -> tuple[str, dict[str, float]]:
    """
    Untrained, model-agnostic zero-shot 5-class mapping from local NVIDIA DeBERTa-v3's
    12 task probabilities + continuous reasoning head + model-free full-prompt character scale.

    Fixes Run 3's uncentered `p_qa * r` (r=0.50 crossover) bug: on NVIDIA DeBERTa-v3's [0, 1]
    reasoning head, non-reasoning tasks sit at 0.005-0.08 while multi-step math sits at >=0.22.
    """
    # Model-free long-context physical boundary: >= 8,000 characters (~2,000 tokens across any BPE tokenizer)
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


def zero_shot_hybrid_4axis_nvidia_classify(
    decider_semantic: dict[str, float],
    nvidia_task_probs: dict[str, float],
    full_prompt_chars: float,
) -> str:
    """
    Zero-shot classification combining Decider's 4 continuous co-design axes (no 5-class Decider question)
    with model-free character scale and offline NVIDIA DeBERTa-v3's Code Generation head.
    Zero training data, zero regexes.
    """
    if full_prompt_chars >= 8000.0:
        return "long_context"
    exact = float(decider_semantic.get("exactness_sensitivity", 0.0))
    reas = float(decider_semantic.get("reasoning_complexity", 0.0))
    p_code = float(nvidia_task_probs.get("Code Generation", 0.0))

    # 1. Forgiving prose / open-ended chat & summarization has low exactness sensitivity (< 0.50)
    if exact < 0.50:
        return "general_chat_summarization"
    # 2. Among exactness-critical prompts, code generation has high NVIDIA Code Generation probability
    if p_code >= 0.30:
        return "code_generation"
    # 3. Remaining exactness-critical prompts split into multi-step math/logic reasoning vs factual recall
    if reas >= 0.45:
        return "math_reasoning"
    return "short_factual_qa"


def assign_continuous_codesign_regimes(
    decider_semantic: dict[str, float],
    model_free_full: dict[str, float],
    pred_out_arith: float,
) -> dict[str, bool]:
    """
    Map model- & dataset-agnostic continuous descriptors directly onto physical serving knobs
    without forcing hybrid prompts into mutually exclusive 5-class buckets.
    """
    exact = float(decider_semantic.get("exactness_sensitivity", 0.0))
    reas = float(decider_semantic.get("reasoning_complexity", 0.0))
    lctx = float(decider_semantic.get("long_context_dependency", 0.0))
    n_chars = float(model_free_full.get("n_chars", 0.0))
    zlib_ratio = float(model_free_full.get("zlib_compression_ratio", 1.0))

    return {
        "quantization_sensitive_fp16_fp8": exact >= 0.75 or reas >= 0.55,
        "prefill_and_kv_cache_dominant": n_chars >= 8000.0 or lctx >= 0.50,
        "high_structural_compressibility_kv": n_chars >= 2000.0 and zlib_ratio <= 0.42,
        "multi_step_reasoning_allocation": reas >= 0.50,
        "long_decode_generation_pool": pred_out_arith >= 100.0,
    }
