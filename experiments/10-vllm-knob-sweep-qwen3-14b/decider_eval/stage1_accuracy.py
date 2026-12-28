#!/usr/bin/env python3
"""100% offline deterministic CPU accuracy & BF16-drift scorer for Stage 1 Qwen3-14B sweeps.

Uses only Python stdlib (no extra locked dependencies) and implements:
  Layer 1 — Dataset-native task accuracy (q14_task_accuracy in [0, 1]):
    - MCQ Exact Match: mmlu, longbench_v2, arc_challenge, quality
    - Math Equivalence: gsm8k, hendrycks_math, svamp
    - Executable Code pass@1 (isolated subprocess, 5s timeout): humaneval, bigcodebench
    - Short Factual QA Relaxed EM (+ Token F1): nq_open
    - Summarization / Chat ROUGE-L F1: cnn_dailymail, qmsum_shared_prefix, alpaca, dialogsum
  Layer 2 — Cross-dataset fidelity vs BF16 baseline (s1_cfg_001):
    - q14_acc_delta_vs_bf16
    - q14_output_match_vs_bf16_pct
    - q14_rougeL_vs_bf16
"""

from __future__ import annotations

import collections
import fractions
import gzip
import json
import math
import os
import re
import string
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


# ==================== Text normalization & ROUGE-L F1 ====================

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize_rouge(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def rouge_l_f1(pred: str, ref: str, max_tokens: int = 400) -> float:
    """Exact token-level ROUGE-L F1 (DP LCS, capped at max_tokens for O(N*M) speed)."""
    p_toks = _tokenize_rouge(pred)[:max_tokens]
    r_toks = _tokenize_rouge(ref)[:max_tokens]
    if not p_toks or not r_toks:
        return 0.0
    # Space-efficient LCS DP (two rows)
    n, m = len(p_toks), len(r_toks)
    prev = [0] * (m + 1)
    for i in range(n):
        pi = p_toks[i]
        curr = [0] * (m + 1)
        for j in range(m):
            if pi == r_toks[j]:
                curr[j + 1] = prev[j] + 1
            else:
                a = prev[j + 1]
                b = curr[j]
                curr[j + 1] = a if a >= b else b
        prev = curr
    lcs = prev[m]
    if lcs == 0:
        return 0.0
    prec = lcs / float(n)
    rec = lcs / float(m)
    return 2.0 * prec * rec / (prec + rec)


def _normalize_squad(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def score_nq_relaxed_em(pred: str, gold_answers: list[str]) -> tuple[float, float]:
    norm_pred = _normalize_squad(pred)
    pred_toks = norm_pred.split()
    em = 0.0
    best_f1 = 0.0
    for g in gold_answers:
        ng = _normalize_squad(str(g))
        if not ng:
            continue
        if re.search(rf"(?:^|\s){re.escape(ng)}(?:$|\s)", norm_pred):
            em = 1.0
        g_toks = ng.split()
        common = collections.Counter(pred_toks) & collections.Counter(g_toks)
        num_same = sum(common.values())
        if num_same > 0:
            p = num_same / max(1, len(pred_toks))
            r = num_same / max(1, len(g_toks))
            best_f1 = max(best_f1, 2.0 * p * r / (p + r))
    return em, best_f1


# ==================== Multiple-Choice Exact Match ====================

_MCQ_PATTERNS = [
    re.compile(r"\\boxed\{\s*\(?([A-H1-4])\)?[^}]*\}", re.I),
    re.compile(r"(?:final|correct|best)\s+answer(?:\s+is)?\s*[:\-]?\s*\**\(?([A-H1-4])\)?\**", re.I),
    re.compile(r"(?:^|\n)\s*answer\s*[:\-]\s*\**\(?([A-H1-4])\)?\**", re.I),
    re.compile(r"(?:option|choice)\s+\**\(?([A-H1-4])\)?\**\s+is\s+(?:the\s+)?correct", re.I),
    re.compile(r"\*\*([A-H1-4])[\.\)]", re.I),
    re.compile(r"(?:^|\s)\(?([A-H1-4])\)?[\.\)]?\s*$", re.I),
]


def _extract_mcq_choice(text: str, valid_labels: list[str]) -> str | None:
    txt = (text or "").strip()
    if not txt:
        return None
    valid_set = {v.upper() for v in valid_labels}
    # Check structured patterns from the tail backwards where multiple matches occur
    for pat in _MCQ_PATTERNS:
        matches = list(pat.finditer(txt))
        for m in reversed(matches):
            cand = m.group(1).upper()
            if cand in valid_set:
                return cand
            # Map 1-4 <-> A-D if dataset uses numeric/letter labels
            num_to_let = {"1": "A", "2": "B", "3": "C", "4": "D"}
            let_to_num = {"A": "1", "B": "2", "C": "3", "D": "4"}
            if cand in num_to_let and num_to_let[cand] in valid_set:
                return num_to_let[cand]
            if cand in let_to_num and let_to_num[cand] in valid_set:
                return let_to_num[cand]
    # Fallback: first or last standalone valid option token like "A." or "(B)"
    standalone = re.findall(r"(?:^|\s|\()([A-D])(?:\)|\.|\s|$)", txt[-300:])
    for cand in reversed(standalone):
        if cand.upper() in valid_set:
            return cand.upper()
    return None


def score_mcq_em(pred: str, gt: dict[str, Any]) -> float:
    gold = str(gt["answer_letter"]).strip().upper()
    valid = [str(x).upper() for x in gt.get("choice_labels") or ["A", "B", "C", "D"][: len(gt.get("choices") or [1, 2, 3, 4])]]
    extracted = _extract_mcq_choice(pred, valid)
    if extracted is not None:
        return 1.0 if extracted == gold else 0.0
    # Secondary fallback: check if exact gold choice text appears verbatim in last 200 chars
    choices = gt.get("choices") or []
    if gold in valid:
        idx = valid.index(gold)
        if 0 <= idx < len(choices):
            gold_txt = _normalize_squad(str(choices[idx]))
            if len(gold_txt) >= 4 and gold_txt in _normalize_squad(pred[-250:]):
                return 1.0
    return 0.0


# ==================== Math Symbolic / Numeric Equivalence ====================

def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _clean_math_expr(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\:|\\quad|\\qquad|\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("−", "-")
    s = s.strip().rstrip(".")
    # Strip leading variable assignment like "x = 5"
    if "=" in s:
        s = s.split("=")[-1].strip()
    return s


def _parse_number(s: str) -> float | None:
    c = _clean_math_expr(s)
    if not c:
        return None
    c_no_pct = c[:-1].strip() if c.endswith("%") else c
    try:
        return float(fractions.Fraction(c_no_pct))
    except Exception:
        pass
    # Safe simple arithmetic fraction like "(23)/(7)" or "-3/4"
    if re.fullmatch(r"[\d\.\+\-\*\/\(\)\s]+", c_no_pct):
        try:
            val = eval(c_no_pct, {"__builtins__": {}}, {})  # noqa: S307
            if isinstance(val, (int, float)) and math.isfinite(val):
                return float(val)
        except Exception:
            pass
    return None


def _extract_pred_math(pred: str) -> str:
    txt = (pred or "").strip()
    boxed = _extract_last_boxed(txt)
    if boxed is not None:
        return boxed
    if "####" in txt:
        return txt.split("####")[-1].strip().splitlines()[0].strip()
    m = re.findall(r"(?:answer(?:\s+is)?|therefore|thus|so)\s*[:=]?\s*\$?([^\n\.]+)", txt, re.I)
    if m:
        nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?(?:/\d+)?", m[-1])
        if nums:
            return nums[-1]
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?(?:/\d+)?", txt[-400:])
    return nums[-1] if nums else txt[-80:]


def score_math_em(pred: str, gt: dict[str, Any]) -> float:
    if "gold_solution" in gt:
        gold_raw = _extract_last_boxed(gt["gold_solution"]) or gt["gold_solution"]
    else:
        gold_raw = str(gt["gold_answer"])
    pred_raw = _extract_pred_math(pred)

    cg = _clean_math_expr(gold_raw)
    cp = _clean_math_expr(pred_raw)
    if cg and cp and cg.replace(" ", "").lower() == cp.replace(" ", "").lower():
        return 1.0
    vg = _parse_number(cg)
    vp = _parse_number(cp)
    if vg is not None and vp is not None:
        if abs(vg - vp) <= 1e-4 * max(1.0, abs(vg)):
            return 1.0
    return 0.0


# ==================== Executable Python Code pass@1 ====================

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def _extract_python_code(pred: str, prompt: str, entry_point: str) -> str:
    blocks = _FENCE_RE.findall(pred or "")
    code = blocks[0] if blocks else (pred or "")
    # If the model only returned an indented function body (HumanEval style), prepend prompt
    if entry_point and f"def {entry_point}" not in code and prompt and f"def {entry_point}" in prompt:
        if not code.startswith((" ", "\t")):
            indented = "\n".join("    " + ln if ln.strip() else ln for ln in code.splitlines())
        else:
            indented = code
        return prompt.rstrip() + "\n" + indented + "\n"
    # Prepend imports from prompt if missing
    if prompt:
        import_lines = [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))]
        prefix = "\n".join(ln for ln in import_lines if ln not in code)
        if prefix:
            code = prefix + "\n\n" + code
    return code


def score_code_pass1(pred: str, gt: dict[str, Any], timeout_s: float = 5.0) -> float:
    prompt = str(gt.get("prompt") or "")
    test_code = str(gt.get("test") or "")
    entry_point = str(gt.get("entry_point") or "")
    solution = _extract_python_code(pred, prompt, entry_point)

    if gt["dataset"] == "humaneval":
        script = f"{solution}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        # BigCodeBench uses unittest.TestCase in `test`
        script = (
            f"{solution}\n\n{test_code}\n\n"
            "if __name__ == '__main__':\n"
            "    import unittest\n"
            "    res = unittest.main(exit=False, verbosity=0).result\n"
            "    raise SystemExit(0 if res.wasSuccessful() else 1)\n"
        )

    with tempfile.TemporaryDirectory(prefix="s1_code_") as td:
        prog = Path(td) / "eval_prog.py"
        prog.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(prog)],
                cwd=td,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                env={**os.environ, "MPLBACKEND": "Agg"},
            )
            return 1.0 if proc.returncode == 0 else 0.0
        except Exception:
            return 0.0


# ==================== Dataset-Level Evaluation + BF16 Drift ====================

def load_ground_truth_map(gt_jsonl: Path) -> dict[str, dict[str, Any]]:
    gt_map: dict[str, dict[str, Any]] = {}
    with open(gt_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                gt_map[r["item_id"]] = r
    return gt_map


def load_prompt_outputs(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["item_id"]] = str(r.get("output_text") or "")
    return out


def score_dataset_outputs(
    outputs_by_id: dict[str, str],
    gt_map: dict[str, dict[str, Any]],
    bf16_outputs_by_id: dict[str, str] | None = None,
    bf16_accuracy: float | None = None,
    code_timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Compute Layer 1 task accuracy + Layer 2 BF16 fidelity metrics for one (config, dataset)."""
    scores: list[float] = []
    metric_name = "unknown"
    exact_matches_bf16 = 0
    rouge_vs_bf16: list[float] = []

    for item_id, pred_text in outputs_by_id.items():
        gt = gt_map.get(item_id)
        if gt is None:
            continue
        mtype = gt["metric_type"]
        metric_name = mtype
        if mtype == "mcq_em":
            s = score_mcq_em(pred_text, gt)
        elif mtype == "math_em":
            s = score_math_em(pred_text, gt)
        elif mtype == "code_pass1":
            s = score_code_pass1(pred_text, gt, timeout_s=code_timeout_s)
        elif mtype == "nq_relaxed_em":
            s, _ = score_nq_relaxed_em(pred_text, gt["answers"])
        elif mtype == "rougeL_f1":
            s = rouge_l_f1(pred_text, gt["reference"])
        else:
            s = 0.0
        scores.append(s)

        if bf16_outputs_by_id is not None and item_id in bf16_outputs_by_id:
            ref_txt = bf16_outputs_by_id[item_id]
            if pred_text.strip() == ref_txt.strip():
                exact_matches_bf16 += 1
            rouge_vs_bf16.append(rouge_l_f1(pred_text, ref_txt))

    n_scored = len(scores)
    acc = round(sum(scores) / float(n_scored), 5) if n_scored else None
    acc_delta = round(acc - bf16_accuracy, 5) if (acc is not None and bf16_accuracy is not None) else None
    n_cmp = len(rouge_vs_bf16)
    match_pct = round(100.0 * exact_matches_bf16 / float(n_cmp), 2) if n_cmp else None
    rl_bf16 = round(sum(rouge_vs_bf16) / float(n_cmp), 5) if n_cmp else None

    return {
        "q14_task_metric_name": metric_name,
        "q14_n_scored": n_scored,
        "q14_task_accuracy": acc,
        "q14_acc_delta_vs_bf16": acc_delta,
        "q14_output_match_vs_bf16_pct": match_pct,
        "q14_rougeL_vs_bf16": rl_bf16,
    }


if __name__ == "__main__":
    # Quick deterministic self-test across all 5 evaluators
    assert score_mcq_em("Let's analyze... Therefore, the correct answer is **C**.", {"answer_letter": "C", "choices": ["x", "y", "z", "w"]}) == 1.0
    assert score_math_em("Step 1... Thus x = \\boxed{\\frac{23}{14}}.", {"gold_solution": "So \\boxed{\\dfrac{23}{14}}"}) == 1.0
    assert score_math_em("Answer is 42.0", {"gold_answer": "42"}) == 1.0
    assert score_nq_relaxed_em("A camel with 2 humps is called a Bactrian camel.", ["Bactrian camel"])[0] == 1.0
    assert rouge_l_f1("the quick brown fox jumps", "the quick fox jumps") > 0.85
    assert score_code_pass1("```python\ndef add(a, b):\n    return a + b\n```", {"dataset": "humaneval", "prompt": "def add(a, b):\n", "test": "def check(fn):\n    assert fn(2, 3) == 5\n", "entry_point": "add"}) == 1.0
    print("stage1_accuracy self-test PASSED")
