"""Public benchmark dataset loading and deterministic stratified sampling."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from datasets import load_dataset


@dataclass
class EvalItem:
    item_id: str
    true_category: str
    subsource: str
    prompt: str
    original_chars: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _stratified_indices(
    strata_keys: list[str],
    count: int,
    rng: random.Random,
) -> list[int]:
    """Deterministic round-robin stratified sampling across strata."""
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


def _load_mmlu(count: int, seed: int, max_chars: int) -> list[EvalItem]:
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
        prompt = f"{row['question'].strip()}\n\n{choices_txt}"
        orig = len(prompt)
        items.append(
            EvalItem(
                item_id=f"mmlu_{idx}",
                true_category="short_factual_qa",
                subsource="mmlu",
                prompt=prompt[:max_chars],
                original_chars=orig,
                metadata={"subject": row["subject"]},
            )
        )
    return items


def _load_nq_open(count: int, seed: int, max_chars: int) -> list[EvalItem]:
    ds = load_dataset("google-research-datasets/nq_open", "nq_open", split="validation")
    rng = random.Random(seed + 102)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        prompt = row["question"].strip()
        orig = len(prompt)
        items.append(
            EvalItem(
                item_id=f"nq_open_{idx}",
                true_category="short_factual_qa",
                subsource="nq_open",
                prompt=prompt[:max_chars],
                original_chars=orig,
                metadata={},
            )
        )
    return items


def _load_gsm8k(count: int, seed: int, max_chars: int) -> list[EvalItem]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed + 201)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        prompt = row["question"].strip()
        orig = len(prompt)
        items.append(
            EvalItem(
                item_id=f"gsm8k_{idx}",
                true_category="math_reasoning",
                subsource="gsm8k",
                prompt=prompt[:max_chars],
                original_chars=orig,
                metadata={},
            )
        )
    return items


def _load_humaneval(count: int, seed: int, max_chars: int) -> list[EvalItem]:
    ds = load_dataset("openai/openai_humaneval", "openai_humaneval", split="test")
    rng = random.Random(seed + 301)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        prompt = row["prompt"].strip()
        orig = len(prompt)
        items.append(
            EvalItem(
                item_id=f"humaneval_{row['task_id'].replace('/', '_')}",
                true_category="code_generation",
                subsource="humaneval",
                prompt=prompt[:max_chars],
                original_chars=orig,
                metadata={"task_id": row["task_id"], "entry_point": row["entry_point"]},
            )
        )
    return items


def _load_longbench_v2(count: int, seed: int, max_chars: int) -> list[EvalItem]:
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
        ctx = row["context"]
        orig = len(ctx) + len(q_block)
        budget = max(1000, max_chars - len(q_block))
        prompt = f"{ctx[:budget]}{q_block}"
        items.append(
            EvalItem(
                item_id=f"longbench_v2_{idx}",
                true_category="long_context",
                subsource="longbench_v2",
                prompt=prompt,
                original_chars=orig,
                metadata={
                    "domain": row["domain"],
                    "sub_domain": row["sub_domain"],
                    "length_bucket": row["length"],
                    "difficulty": row["difficulty"],
                    "truncated": len(ctx) > budget,
                },
            )
        )
    return items


def _load_alpaca(count: int, seed: int, max_chars: int) -> list[EvalItem]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    rng = random.Random(seed + 501)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        inst = row["instruction"].strip()
        inp = (row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}" if inp else inst
        orig = len(prompt)
        items.append(
            EvalItem(
                item_id=f"alpaca_{idx}",
                true_category="general_chat_summarization",
                subsource="alpaca",
                prompt=prompt[:max_chars],
                original_chars=orig,
                metadata={"has_input": bool(inp)},
            )
        )
    return items


def _load_cnn_dailymail(count: int, seed: int, max_chars: int) -> list[EvalItem]:
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    rng = random.Random(seed + 502)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    items: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        prompt = f"Summarize the following article:\n\n{row['article'].strip()}"
        orig = len(prompt)
        items.append(
            EvalItem(
                item_id=f"cnn_dm_{idx}",
                true_category="general_chat_summarization",
                subsource="cnn_dailymail",
                prompt=prompt[:max_chars],
                original_chars=orig,
                metadata={},
            )
        )
    return items


LOADERS: dict[str, Callable[[int, int, int], list[EvalItem]]] = {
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
    """Load and deterministically sample all configured public datasets."""
    seed = int(config["seed"])
    ds_cfg = config["dataset"]
    max_chars = int(ds_cfg.get("max_state_chars", 40000))
    include_len_header = bool(ds_cfg.get("include_length_header", False))
    sources_cfg = ds_cfg["sources"]

    all_items: list[EvalItem] = []
    done = 0
    for expected_cat, source_list in sources_cfg.items():
        for spec in source_list:
            name = spec["name"]
            count = int(spec["count"])
            if name not in LOADERS:
                raise ValueError(f"Unknown dataset source: {name}")
            loaded = LOADERS[name](count, seed, max_chars)
            for item in loaded:
                item.true_category = expected_cat
                if include_len_header:
                    est_tokens = max(1, item.original_chars // 4)
                    item.prompt = (
                        f"[Prompt metadata: ~{est_tokens} tokens, {item.original_chars} characters]\n\n"
                        f"{item.prompt}"
                    )
            all_items.extend(loaded)
            done += 1
            if on_source_loaded is not None:
                on_source_loaded(done, name, len(loaded))

    rng = random.Random(seed)
    rng.shuffle(all_items)
    return all_items
