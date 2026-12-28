"""12-dataset public benchmark loader (7 original Set A + 5 unseen OOD Set B) with model-free geometry."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from datasets import load_dataset

from decider_eval.features import extract_model_free_geometry, make_head_tail_window


@dataclass
class EvalItem:
    item_id: str
    split_group: str  # "set_a" (original 7 datasets) or "set_b_ood" (5 unseen OOD datasets)
    true_category: str
    subsource: str
    decider_window: str
    nvidia_window: str
    original_chars: int
    model_free_full: dict[str, float] = field(default_factory=dict)
    model_free_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _stratified_indices(strata_keys: list[str], count: int, rng: random.Random) -> list[int]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, key in enumerate(strata_keys):
        buckets[key].append(idx)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)

    selected: list[int] = []
    pos = {k: 0 for k in keys}
    while len(selected) < count:
        progressed = False
        for k in keys:
            if pos[k] < len(buckets[k]):
                selected.append(buckets[k][pos[k]])
                pos[k] += 1
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break
    return selected


def _make_item(
    item_id: str,
    split_group: str,
    true_category: str,
    subsource: str,
    full_text: str,
    decider_max_chars: int,
    nvidia_max_chars: int,
    metadata: dict[str, Any],
) -> EvalItem:
    mf_full, mf_ms = extract_model_free_geometry(full_text)
    dec_win = make_head_tail_window(full_text, max_chars=decider_max_chars, head_ratio=0.65)
    nv_win = make_head_tail_window(full_text, max_chars=nvidia_max_chars, head_ratio=0.55)
    return EvalItem(
        item_id=item_id,
        split_group=split_group,
        true_category=true_category,
        subsource=subsource,
        decider_window=dec_win,
        nvidia_window=nv_win,
        original_chars=len(full_text),
        model_free_full=mf_full,
        model_free_latency_ms=mf_ms,
        metadata=metadata,
    )


# ==================== SET A: Original 7 Datasets (Exact same seed=42 items as Runs 1-6) ====================

def _load_mmlu(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed + 101)
    indices = _stratified_indices([str(row["subject"]) for row in ds], count, rng)
    letters = ["A", "B", "C", "D"]
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        choices_txt = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
        full = f"{row['question'].strip()}\n\n{choices_txt}"
        out.append(_make_item(f"mmlu_{idx}", "set_a", "short_factual_qa", "mmlu", full, dmax, nmax, {"subject": row["subject"]}))
    return out


def _load_nq_open(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("google-research-datasets/nq_open", "nq_open", split="validation")
    rng = random.Random(seed + 102)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    return [
        _make_item(f"nq_open_{idx}", "set_a", "short_factual_qa", "nq_open", ds[int(idx)]["question"].strip(), dmax, nmax, {})
        for idx in indices
    ]


def _load_gsm8k(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed + 201)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    return [
        _make_item(f"gsm8k_{idx}", "set_a", "math_reasoning", "gsm8k", ds[int(idx)]["question"].strip(), dmax, nmax, {})
        for idx in indices
    ]


def _load_humaneval(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("openai/openai_humaneval", "openai_humaneval", split="test")
    rng = random.Random(seed + 301)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        out.append(
            _make_item(
                f"humaneval_{row['task_id'].replace('/', '_')}",
                "set_a",
                "code_generation",
                "humaneval",
                row["prompt"].strip(),
                dmax,
                nmax,
                {"task_id": row["task_id"]},
            )
        )
    return out


def _load_longbench_v2(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("zai-org/LongBench-v2", split="train")
    rng = random.Random(seed + 401)
    strata = [f"{row['length']}|{row['domain']}" for row in ds]
    indices = _stratified_indices(strata, count, rng)
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        q_block = (
            f"\n\nQuestion: {row['question'].strip()}\n"
            f"A. {row['choice_A'].strip()}\n"
            f"B. {row['choice_B'].strip()}\n"
            f"C. {row['choice_C'].strip()}\n"
            f"D. {row['choice_D'].strip()}"
        )
        full = f"{row['context']}{q_block}"
        out.append(_make_item(f"longbench_v2_{idx}", "set_a", "long_context", "longbench_v2", full, dmax, nmax, {"domain": row["domain"]}))
    return out


def _load_alpaca(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    rng = random.Random(seed + 501)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        inst = row["instruction"].strip()
        inp = (row.get("input") or "").strip()
        full = f"{inst}\n\n{inp}" if inp else inst
        out.append(_make_item(f"alpaca_{idx}", "set_a", "general_chat_summarization", "alpaca", full, dmax, nmax, {}))
    return out


def _load_cnn_dailymail(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    rng = random.Random(seed + 502)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = f"Summarize the following article:\n\n{row['article'].strip()}"
        out.append(_make_item(f"cnn_dm_{idx}", "set_a", "general_chat_summarization", "cnn_dailymail", full, dmax, nmax, {}))
    return out


# ==================== SET B: 5 Brand-New Unseen OOD Datasets (Contrasting Formats!) ====================

def _load_trivia_qa(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation", streaming=True)
    pool = []
    for i, row in enumerate(ds):
        q = (row.get("question") or "").strip()
        if q:
            pool.append((i, q))
        if len(pool) >= 250:
            break
    rng = random.Random(seed + 601)
    chosen = rng.sample(pool, k=min(count, len(pool)))
    return [
        _make_item(f"trivia_qa_{idx}", "set_b_ood", "short_factual_qa", "trivia_qa", q, dmax, nmax, {})
        for idx, q in chosen
    ]


def _load_hendrycks_math(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("EleutherAI/hendrycks_math", "algebra", split="test")
    rng = random.Random(seed + 602)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = str(row["problem"]).strip()
        out.append(_make_item(f"math_{idx}", "set_b_ood", "math_reasoning", "hendrycks_math", full, dmax, nmax, {"level": row.get("level", "")}))
    return out


def _load_mbpp(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    rng = random.Random(seed + 603)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = str(row["prompt"]).strip()
        out.append(_make_item(f"mbpp_{row['task_id']}", "set_b_ood", "code_generation", "mbpp", full, dmax, nmax, {"task_id": row["task_id"]}))
    return out


def _load_qmsum(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("pszemraj/qmsum-cleaned", split="test", streaming=True)
    pool = []
    for i, row in enumerate(ds):
        txt = (row.get("input") or "").strip()
        # Ensure genuinely long-context (>8,000 chars) meeting transcripts
        if len(txt) >= 8000:
            pool.append((i, txt))
        if len(pool) >= 120:
            break
    rng = random.Random(seed + 604)
    chosen = rng.sample(pool, k=min(count, len(pool)))
    return [
        _make_item(f"qmsum_{idx}", "set_b_ood", "long_context", "qmsum", txt, dmax, nmax, {})
        for idx, txt in chosen
    ]


def _load_dolly_15k(count: int, seed: int, dmax: int, nmax: int) -> list[EvalItem]:
    ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
    allowed = {"creative_writing", "brainstorming", "summarization"}
    pool = []
    for i, row in enumerate(ds):
        cat = str(row.get("category") or "")
        if cat not in allowed:
            continue
        inst = (row.get("instruction") or "").strip()
        ctx = (row.get("context") or "").strip()
        full = f"{inst}\n\n{ctx}" if ctx else inst
        if full and len(full) < 6000:
            pool.append((i, full, cat))
        if len(pool) >= 300:
            break
    rng = random.Random(seed + 605)
    chosen = rng.sample(pool, k=min(count, len(pool)))
    return [
        _make_item(f"dolly_{idx}", "set_b_ood", "general_chat_summarization", "dolly_15k", full, dmax, nmax, {"dolly_cat": cat})
        for idx, full, cat in chosen
    ]


LOADERS: dict[str, Callable[[int, int, int, int], list[EvalItem]]] = {
    "mmlu": _load_mmlu,
    "nq_open": _load_nq_open,
    "gsm8k": _load_gsm8k,
    "humaneval": _load_humaneval,
    "longbench_v2": _load_longbench_v2,
    "alpaca": _load_alpaca,
    "cnn_dailymail": _load_cnn_dailymail,
    "trivia_qa": _load_trivia_qa,
    "hendrycks_math": _load_hendrycks_math,
    "mbpp": _load_mbpp,
    "qmsum": _load_qmsum,
    "dolly_15k": _load_dolly_15k,
}


def build_12dataset_benchmark(
    config: dict[str, Any],
    on_source_loaded: Callable[[int, str, int], None] | None = None,
) -> list[EvalItem]:
    seed = int(config["seed"])
    ds_cfg = config["dataset"]
    dmax = int(ds_cfg.get("decider_max_chars", 4000))
    nmax = int(ds_cfg.get("nvidia_max_chars", 1800))

    all_items: list[EvalItem] = []
    done = 0
    for group_key in ("set_a_sources", "set_b_ood_sources"):
        sources_cfg = ds_cfg[group_key]
        for expected_cat, source_list in sources_cfg.items():
            for spec in source_list:
                name = spec["name"]
                count = int(spec["count"])
                loaded = LOADERS[name](count, seed, dmax, nmax)
                for item in loaded:
                    item.true_category = expected_cat
                all_items.extend(loaded)
                done += 1
                if on_source_loaded is not None:
                    on_source_loaded(done, name, len(loaded))

    rng = random.Random(seed)
    rng.shuffle(all_items)
    return all_items
