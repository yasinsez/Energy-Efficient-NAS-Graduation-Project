"""Public benchmark dataset loading, deterministic sampling, and O(1) feature extraction."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from datasets import load_dataset

from features import extract_o1_features, make_head_tail_window


@dataclass
class EvalItem:
    item_id: str
    true_category: str
    subsource: str
    prompt: str
    original_chars: int
    o1_features: dict[str, float] = field(default_factory=dict)
    o1_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _stratified_indices(
    strata_keys: list[str],
    count: int,
    rng: random.Random,
) -> list[int]:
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


def _finalize_prompt(full_text: str, max_chars: int, window_mode: str) -> str:
    if window_mode == "head_tail":
        return make_head_tail_window(full_text, max_chars=max_chars)
    return full_text[:max_chars]


def _make_item(
    item_id: str,
    true_category: str,
    subsource: str,
    full_text: str,
    max_chars: int,
    window_mode: str,
    metadata: dict[str, Any],
) -> EvalItem:
    o1_feats, o1_ms = extract_o1_features(full_text)
    windowed = _finalize_prompt(full_text, max_chars=max_chars, window_mode=window_mode)
    return EvalItem(
        item_id=item_id,
        true_category=true_category,
        subsource=subsource,
        prompt=windowed,
        original_chars=len(full_text),
        o1_features=o1_feats,
        o1_latency_ms=o1_ms,
        metadata=metadata,
    )


def _load_mmlu(count: int, seed: int, max_chars: int, window_mode: str) -> list[EvalItem]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed + 101)
    subjects = [str(row["subject"]) for row in ds]
    indices = _stratified_indices(subjects, count, rng)
    items: list[EvalItem] = []
    letters = ["A", "B", "C", "D"]
    for idx in indices:
        row = ds[int(idx)]
        choices = row["choices"]
        choices_txt = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
        full = f"{row['question'].strip()}\n\n{choices_txt}"
        items.append(
            _make_item(
                f"mmlu_{idx}",
                "short_factual_qa",
                "mmlu",
                full,
                max_chars,
                window_mode,
                {"subject": row["subject"]},
            )
        )
    return items


def _load_nq_open(count: int, seed: int, max_chars: int, window_mode: str) -> list[EvalItem]:
    ds = load_dataset("google-research-datasets/nq_open", "nq_open", split="validation")
    rng = random.Random(seed + 102)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = row["question"].strip()
        items.append(
            _make_item(f"nq_open_{idx}", "short_factual_qa", "nq_open", full, max_chars, window_mode, {})
        )
    return items


def _load_gsm8k(count: int, seed: int, max_chars: int, window_mode: str) -> list[EvalItem]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed + 201)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = row["question"].strip()
        items.append(
            _make_item(f"gsm8k_{idx}", "math_reasoning", "gsm8k", full, max_chars, window_mode, {})
        )
    return items


def _load_humaneval(count: int, seed: int, max_chars: int, window_mode: str) -> list[EvalItem]:
    ds = load_dataset("openai/openai_humaneval", "openai_humaneval", split="test")
    rng = random.Random(seed + 301)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = row["prompt"].strip()
        items.append(
            _make_item(
                f"humaneval_{row['task_id'].replace('/', '_')}",
                "code_generation",
                "humaneval",
                full,
                max_chars,
                window_mode,
                {"task_id": row["task_id"], "entry_point": row["entry_point"]},
            )
        )
    return items


def _load_longbench_v2(count: int, seed: int, max_chars: int, window_mode: str) -> list[EvalItem]:
    ds = load_dataset("zai-org/LongBench-v2", split="train")
    rng = random.Random(seed + 401)
    strata = [f"{row['length']}|{row['domain']}" for row in ds]
    indices = _stratified_indices(strata, count, rng)
    items: list[EvalItem] = []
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
        items.append(
            _make_item(
                f"longbench_v2_{idx}",
                "long_context",
                "longbench_v2",
                full,
                max_chars,
                window_mode,
                {
                    "domain": row["domain"],
                    "sub_domain": row["sub_domain"],
                    "length_bucket": row["length"],
                    "difficulty": row["difficulty"],
                    "truncated": len(full) > max_chars,
                },
            )
        )
    return items


def _load_alpaca(count: int, seed: int, max_chars: int, window_mode: str) -> list[EvalItem]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    rng = random.Random(seed + 501)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        inst = row["instruction"].strip()
        inp = (row.get("input") or "").strip()
        full = f"{inst}\n\n{inp}" if inp else inst
        items.append(
            _make_item(
                f"alpaca_{idx}",
                "general_chat_summarization",
                "alpaca",
                full,
                max_chars,
                window_mode,
                {"has_input": bool(inp)},
            )
        )
    return items


def _load_cnn_dailymail(count: int, seed: int, max_chars: int, window_mode: str) -> list[EvalItem]:
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    rng = random.Random(seed + 502)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = f"Summarize the following article:\n\n{row['article'].strip()}"
        items.append(
            _make_item(
                f"cnn_dm_{idx}",
                "general_chat_summarization",
                "cnn_dailymail",
                full,
                max_chars,
                window_mode,
                {},
            )
        )
    return items


LOADERS: dict[str, Callable[[int, int, int, str], list[EvalItem]]] = {
    "mmlu": _load_mmlu,
    "nq_open": _load_nq_open,
    "gsm8k": _load_gsm8k,
    "humaneval": _load_humaneval,
    "longbench_v2": _load_longbench_v2,
    "alpaca": _load_alpaca,
    "cnn_dailymail": _load_cnn_dailymail,
}


def build_benchmark(
    config: dict[str, Any],
    on_source_loaded: Callable[[int, str, int], None] | None = None,
) -> list[EvalItem]:
    """Load and deterministically sample all configured public datasets (identical seed/items to baseline)."""
    seed = int(config["seed"])
    ds_cfg = config["dataset"]
    max_chars = int(ds_cfg.get("max_state_chars", 4000))
    window_mode = str(ds_cfg.get("window_mode", "head_tail"))
    include_len_header = bool(ds_cfg.get("include_length_header", True))
    sources_cfg = ds_cfg["sources"]

    all_items: list[EvalItem] = []
    done = 0
    for expected_cat, source_list in sources_cfg.items():
        for spec in source_list:
            name = spec["name"]
            count = int(spec["count"])
            if name not in LOADERS:
                raise ValueError(f"Unknown dataset source: {name}")
            loaded = LOADERS[name](count, seed, max_chars, window_mode)
            for item in loaded:
                item.true_category = expected_cat
                if include_len_header:
                    est_toks = int(round(item.o1_features["est_input_tokens"]))
                    item.prompt = (
                        f"[System metadata: input_length=~{est_toks} tokens ({item.original_chars} characters)]\n\n"
                        f"{item.prompt}"
                    )
            all_items.extend(loaded)
            done += 1
            if on_source_loaded is not None:
                on_source_loaded(done, name, len(loaded))

    rng = random.Random(seed)
    rng.shuffle(all_items)
    return all_items
