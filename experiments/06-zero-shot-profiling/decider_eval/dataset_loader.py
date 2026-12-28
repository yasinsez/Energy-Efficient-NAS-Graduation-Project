"""Public benchmark dataset loading, deterministic sampling, and model-/dataset-agnostic feature extraction."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

from datasets import load_dataset

from features import MultiFamilyTokenizerExtractor, extract_model_free_geometry, make_head_tail_window


@dataclass
class EvalItem:
    item_id: str
    true_category: str
    subsource: str
    qwen_prompt: str
    decider_window: str
    original_chars: int
    model_free_full: dict[str, float] = field(default_factory=dict)
    model_free_window: dict[str, float] = field(default_factory=dict)
    model_free_latency_ms: float = 0.0
    sys_features: dict[str, float] = field(default_factory=dict)
    multi_tokenizer: dict[str, dict[str, float]] = field(default_factory=dict)
    tok_latency_ms: float = 0.0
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
    true_category: str,
    subsource: str,
    full_text: str,
    qwen_max_chars: int,
    decider_max_chars: int,
    extractor: MultiFamilyTokenizerExtractor,
    metadata: dict[str, Any],
) -> EvalItem:
    # 1. Extract model-free geometry on the TRUE unmodified prompt (no 16k truncation bias)
    mf_full, mf_ms = extract_model_free_geometry(full_text)

    # 2. Construct target-LLM window (16k cap used in Run 4 Qwen3 generation) & 4k profiler window
    qwen_prompt = make_head_tail_window(full_text, max_chars=qwen_max_chars, head_ratio=0.75)
    mf_win, _ = extract_model_free_geometry(qwen_prompt)
    tok_bundle, _ = extractor.extract_all(qwen_prompt)
    decider_window = make_head_tail_window(qwen_prompt, max_chars=decider_max_chars, head_ratio=0.65)

    return EvalItem(
        item_id=item_id,
        true_category=true_category,
        subsource=subsource,
        qwen_prompt=qwen_prompt,
        decider_window=decider_window,
        original_chars=len(full_text),
        model_free_full=mf_full,
        model_free_window=mf_win,
        model_free_latency_ms=mf_ms,
        sys_features=tok_bundle["qwen3_sys"],
        multi_tokenizer=tok_bundle["multi_family"],
        tok_latency_ms=float(tok_bundle["qwen3_tok_latency_ms"]),
        metadata=metadata,
    )


def _load_mmlu(count: int, seed: int, qmax: int, dmax: int, ext: MultiFamilyTokenizerExtractor) -> list[EvalItem]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed + 101)
    indices = _stratified_indices([str(row["subject"]) for row in ds], count, rng)
    letters = ["A", "B", "C", "D"]
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        choices_txt = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
        full = f"{row['question'].strip()}\n\n{choices_txt}"
        out.append(_make_item(f"mmlu_{idx}", "short_factual_qa", "mmlu", full, qmax, dmax, ext, {"subject": row["subject"]}))
    return out


def _load_nq_open(count: int, seed: int, qmax: int, dmax: int, ext: MultiFamilyTokenizerExtractor) -> list[EvalItem]:
    ds = load_dataset("google-research-datasets/nq_open", "nq_open", split="validation")
    rng = random.Random(seed + 102)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    return [
        _make_item(f"nq_open_{idx}", "short_factual_qa", "nq_open", ds[int(idx)]["question"].strip(), qmax, dmax, ext, {})
        for idx in indices
    ]


def _load_gsm8k(count: int, seed: int, qmax: int, dmax: int, ext: MultiFamilyTokenizerExtractor) -> list[EvalItem]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed + 201)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    return [
        _make_item(f"gsm8k_{idx}", "math_reasoning", "gsm8k", ds[int(idx)]["question"].strip(), qmax, dmax, ext, {})
        for idx in indices
    ]


def _load_humaneval(count: int, seed: int, qmax: int, dmax: int, ext: MultiFamilyTokenizerExtractor) -> list[EvalItem]:
    ds = load_dataset("openai/openai_humaneval", "openai_humaneval", split="test")
    rng = random.Random(seed + 301)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        out.append(
            _make_item(
                f"humaneval_{row['task_id'].replace('/', '_')}",
                "code_generation",
                "humaneval",
                row["prompt"].strip(),
                qmax,
                dmax,
                ext,
                {"task_id": row["task_id"], "entry_point": row["entry_point"]},
            )
        )
    return out


def _load_longbench_v2(count: int, seed: int, qmax: int, dmax: int, ext: MultiFamilyTokenizerExtractor) -> list[EvalItem]:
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
        out.append(
            _make_item(
                f"longbench_v2_{idx}",
                "long_context",
                "longbench_v2",
                full,
                qmax,
                dmax,
                ext,
                {
                    "domain": row["domain"],
                    "sub_domain": row["sub_domain"],
                    "length_bucket": row["length"],
                    "difficulty": row["difficulty"],
                },
            )
        )
    return out


def _load_alpaca(count: int, seed: int, qmax: int, dmax: int, ext: MultiFamilyTokenizerExtractor) -> list[EvalItem]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    rng = random.Random(seed + 501)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        inst = row["instruction"].strip()
        inp = (row.get("input") or "").strip()
        full = f"{inst}\n\n{inp}" if inp else inst
        out.append(_make_item(f"alpaca_{idx}", "general_chat_summarization", "alpaca", full, qmax, dmax, ext, {"has_input": bool(inp)}))
    return out


def _load_cnn_dailymail(count: int, seed: int, qmax: int, dmax: int, ext: MultiFamilyTokenizerExtractor) -> list[EvalItem]:
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    rng = random.Random(seed + 502)
    indices = rng.sample(range(len(ds)), k=min(count, len(ds)))
    out: list[EvalItem] = []
    for idx in indices:
        row = ds[int(idx)]
        full = f"Summarize the following article:\n\n{row['article'].strip()}"
        out.append(_make_item(f"cnn_dm_{idx}", "general_chat_summarization", "cnn_dailymail", full, qmax, dmax, ext, {}))
    return out


LOADERS: dict[str, Callable[[int, int, int, int, MultiFamilyTokenizerExtractor], list[EvalItem]]] = {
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
    extractor: MultiFamilyTokenizerExtractor,
    on_source_loaded: Callable[[int, str, int], None] | None = None,
) -> list[EvalItem]:
    seed = int(config["seed"])
    ds_cfg = config["dataset"]
    qmax = int(ds_cfg.get("qwen_max_chars", 16000))
    dmax = int(ds_cfg.get("decider_max_chars", 4000))
    sources_cfg = ds_cfg["sources"]

    all_items: list[EvalItem] = []
    done = 0
    for expected_cat, source_list in sources_cfg.items():
        for spec in source_list:
            name = spec["name"]
            count = int(spec["count"])
            loaded = LOADERS[name](count, seed, qmax, dmax, extractor)
            for item in loaded:
                item.true_category = expected_cat
            all_items.extend(loaded)
            done += 1
            if on_source_loaded is not None:
                on_source_loaded(done, name, len(loaded))

    rng = random.Random(seed)
    rng.shuffle(all_items)
    return all_items
