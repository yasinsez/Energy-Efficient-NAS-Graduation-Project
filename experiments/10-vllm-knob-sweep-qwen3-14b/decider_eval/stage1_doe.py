#!/usr/bin/env python3
"""Verified Stage 1 Design-of-Experiments (DOE) generator for Qwen3-14B on 1x H100 64GB.

Reads capability_matrix.json produced by bsc_stage1_probe.py so every generated configuration
is strictly legal on the target MareNostrum 5 vLLM container, then produces:
  - 96 Training/LODO configs: 1 BF16 baseline + OFAT causal anchors + maximin pairwise-balanced DOE
  - 24 Blind Holdout configs: baseline + 11 seen configs + 12 unseen OOD configs
  - 8 Anchor configs x 2 extra repeats (3 total reps) for hardware variance (CV) audit
"""

from __future__ import annotations

import csv
import itertools
import json
import random
from pathlib import Path
from typing import Any

KNOB_ORDER = [
    "attention_backend",
    "compilation_mode",
    "cudagraph_mode",
    "quantization",
    "kv_cache_dtype",
    "enable_prefix_caching",
    "chunked_prefill_budget",
    "max_num_seqs",
    "block_size",
    "gpu_memory_utilization",
    "speculative_method",
]

DEFAULT_DOMAINS: dict[str, list[Any]] = {
    "attention_backend": ["FLASH_ATTN_V3", "FLASH_ATTN_V2", "FLASHINFER", "TRITON_ATTN"],
    "compilation_mode": [0, 3],
    "cudagraph_mode": ["NONE", "PIECEWISE", "FULL_AND_PIECEWISE"],
    "quantization": ["none", "fp8"],
    "kv_cache_dtype": ["auto", "fp8"],
    "enable_prefix_caching": [False, True],
    "chunked_prefill_budget": ["off", 512, 2048, 8192],
    "max_num_seqs": [8, 32, 64, 128],
    "block_size": [16, 32],
    "gpu_memory_utilization": [0.75, 0.90],
    "speculative_method": ["none", "ngram"],
}


def extract_legal_space(cap: dict[str, Any]) -> tuple[dict[str, list[Any]], set[tuple[str, str]], dict[str, Any]]:
    """Derive verified legal knob domains and blocked pairs from capability_matrix.json."""
    domains = {k: list(v) for k, v in DEFAULT_DOMAINS.items()}
    supported = cap.get("supported_values") or {}
    for k, vals in supported.items():
        if k in domains and vals:
            domains[k] = list(vals)

    # Ensure at least one fallback value per knob
    for k, vals in domains.items():
        if not vals:
            domains[k] = [DEFAULT_DOMAINS[k][0]]

    # Blocked (attention_backend, kv_cache_dtype) pairs reported by probe
    blocked_attn_kv: set[tuple[str, str]] = set()
    for pair in cap.get("blocked_attn_kv_pairs") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            blocked_attn_kv.add((str(pair[0]), str(pair[1])))

    # Baseline config using first verified backend and default V1 settings
    base_attn = "FLASH_ATTN_V3" if "FLASH_ATTN_V3" in domains["attention_backend"] else domains["attention_backend"][0]
    base_comp = 3 if 3 in domains["compilation_mode"] else domains["compilation_mode"][0]
    base_cg = "FULL_AND_PIECEWISE" if "FULL_AND_PIECEWISE" in domains["cudagraph_mode"] else domains["cudagraph_mode"][-1]
    if base_comp == 0:
        base_cg = "NONE"

    baseline = {
        "attention_backend": base_attn,
        "compilation_mode": base_comp,
        "cudagraph_mode": base_cg,
        "quantization": "none",
        "kv_cache_dtype": "auto",
        "enable_prefix_caching": False,
        "chunked_prefill_budget": 8192 if 8192 in domains["chunked_prefill_budget"] else domains["chunked_prefill_budget"][-1],
        "max_num_seqs": 32 if 32 in domains["max_num_seqs"] else domains["max_num_seqs"][0],
        "block_size": 16 if 16 in domains["block_size"] else domains["block_size"][0],
        "gpu_memory_utilization": 0.90 if 0.90 in domains["gpu_memory_utilization"] else domains["gpu_memory_utilization"][-1],
        "speculative_method": "none",
    }
    return domains, blocked_attn_kv, baseline


def is_legal_config(
    cfg: dict[str, Any],
    blocked_attn_kv: set[tuple[str, str]],
    cap: dict[str, Any],
) -> bool:
    # Rule 1: compilation_mode=0 (no torch.compile) pairs with cudagraph_mode=NONE (pure eager)
    if cfg["compilation_mode"] == 0 and cfg["cudagraph_mode"] != "NONE":
        return False
    # Rule 2: probe-verified attention_backend x kv_cache_dtype legality
    if (str(cfg["attention_backend"]), str(cfg["kv_cache_dtype"])) in blocked_attn_kv:
        return False
    # Rule 3: probe-verified quantization=fp8 x kv_cache_dtype=fp8 legality
    if cfg["quantization"] == "fp8" and cfg["kv_cache_dtype"] == "fp8" and cap.get("fp8_weight_and_kv_ok") is False:
        return False
    # Rule 4: if chunked_prefill is off, ensure max_num_batched_tokens isn't smaller than max_num_seqs
    if cfg["chunked_prefill_budget"] != "off":
        if int(cfg["chunked_prefill_budget"]) < int(cfg["max_num_seqs"]):
            return False
    # Rule 5: speculative_method=ngram + chunked_prefill off check from probe
    if cfg["speculative_method"] == "ngram" and cap.get("ngram_ok") is False:
        return False
    # Rule 6: avoid guaranteed OOM on 64 GB H100: BF16 weights (~30GB) + BF16 KV + 0.75 util + B=128 is very tight
    # (allow 0.90 util for B=128 in BF16, or FP8 weights/KV at 0.75 util)
    if (
        cfg["quantization"] == "none"
        and cfg["kv_cache_dtype"] == "auto"
        and float(cfg["gpu_memory_utilization"]) <= 0.75
        and int(cfg["max_num_seqs"]) >= 128
    ):
        return False
    return True


def _cfg_key(cfg: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(cfg[k] for k in KNOB_ORDER)


def _gower_dist(a: dict[str, Any], b: dict[str, Any]) -> float:
    return sum(1.0 for k in KNOB_ORDER if a[k] != b[k]) / float(len(KNOB_ORDER))


def generate_stage1_doe(
    cap: dict[str, Any],
    n_train_configs: int = 96,
    n_blind_seen: int = 11,
    n_blind_unseen: int = 12,
    n_train_shards: int = 8,
    n_blind_shards: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate verified Stage 1 config matrix with sharding assignments."""
    domains, blocked_attn_kv, baseline = extract_legal_space(cap)
    rng = random.Random(seed)

    # Enumerate all legal combinations (~few thousand)
    all_legal: list[dict[str, Any]] = []
    for combo in itertools.product(*(domains[k] for k in KNOB_ORDER)):
        c = dict(zip(KNOB_ORDER, combo))
        if is_legal_config(c, blocked_attn_kv, cap):
            all_legal.append(c)

    if not all_legal:
        raise RuntimeError("No legal Stage 1 configurations found from capability matrix!")

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    tags: list[str] = []

    def add_cfg(c: dict[str, Any], tag: str) -> bool:
        k = _cfg_key(c)
        if k in seen_keys:
            return False
        if not is_legal_config(c, blocked_attn_kv, cap):
            return False
        seen_keys.add(k)
        selected.append(dict(c))
        tags.append(tag)
        return True

    # 1. Exact BF16 baseline (s1_cfg_001)
    add_cfg(baseline, "baseline")

    # 2. One-Factor-At-A-Time (OFAT) causal seeds around baseline
    for knob in KNOB_ORDER:
        for val in domains[knob]:
            if val == baseline[knob]:
                continue
            cand = dict(baseline)
            cand[knob] = val
            if knob == "compilation_mode" and val == 0:
                cand["cudagraph_mode"] = "NONE"
            elif knob == "cudagraph_mode" and val != "NONE" and cand["compilation_mode"] == 0:
                cand["compilation_mode"] = 3
            add_cfg(cand, f"ofat_{knob}")

    # 3. High-value interaction seeds (e.g., FP8 x B=128, FP8_KV x FlashInfer, PrefixCache x Chunk512)
    interaction_seeds = [
        {"quantization": "fp8", "max_num_seqs": 128},
        {"quantization": "fp8", "max_num_seqs": 8},
        {"quantization": "fp8", "kv_cache_dtype": "fp8", "max_num_seqs": 128},
        {"attention_backend": "FLASHINFER", "kv_cache_dtype": "fp8", "enable_prefix_caching": True},
        {"attention_backend": "FLASH_ATTN_V3", "kv_cache_dtype": "fp8", "enable_prefix_caching": True},
        {"attention_backend": "FLASHINFER", "chunked_prefill_budget": 512, "max_num_seqs": 64},
        {"attention_backend": "TRITON_ATTN", "compilation_mode": 3, "cudagraph_mode": "PIECEWISE"},
        {"enable_prefix_caching": True, "block_size": 32, "chunked_prefill_budget": 2048},
        {"speculative_method": "ngram", "max_num_seqs": 8, "enable_prefix_caching": True},
        {"speculative_method": "ngram", "max_num_seqs": 64},
    ]
    for patch in interaction_seeds:
        cand = dict(baseline)
        cand.update(patch)
        if all(cand[k] in domains[k] for k in KNOB_ORDER):
            add_cfg(cand, "interaction_seed")

    # 4. Greedy maximin + pairwise-coverage sampling up to n_train_configs
    pair_counts: dict[tuple[str, Any, str, Any], int] = {}
    knob_pairs = list(itertools.combinations(KNOB_ORDER, 2))

    def record_pairs(c: dict[str, Any]) -> None:
        for k1, k2 in knob_pairs:
            key = (k1, c[k1], k2, c[k2])
            pair_counts[key] = pair_counts.get(key, 0) + 1

    for c in selected:
        record_pairs(c)

    pool = [c for c in all_legal if _cfg_key(c) not in seen_keys]
    rng.shuffle(pool)

    while len(selected) < min(n_train_configs, len(all_legal)) and pool:
        sample_k = min(250, len(pool))
        cands = rng.sample(pool, k=sample_k)
        best_c = None
        best_score = -1e9
        for c in cands:
            min_d = min(_gower_dist(c, s) for s in selected)
            # Reward covering rare pairwise interactions
            pair_rarity = sum(1.0 / (1.0 + pair_counts.get((k1, c[k1], k2, c[k2]), 0)) for k1, k2 in knob_pairs) / len(knob_pairs)
            score = 0.65 * min_d + 0.35 * pair_rarity
            if score > best_score:
                best_score = score
                best_c = c
        assert best_c is not None
        add_cfg(best_c, "doe_spacefill")
        record_pairs(best_c)
        k_best = _cfg_key(best_c)
        pool = [c for c in pool if _cfg_key(c) != k_best]

    train_records: list[dict[str, Any]] = []
    for idx, (c, tag) in enumerate(zip(selected, tags), 1):
        rec = {
            "config_id": f"s1_cfg_{idx:03d}",
            "config_role": tag,
            "eval_pool": "train_lodo",
            "rep_id": 1,
            "shard_idx": (idx - 1) % n_train_shards,
            **c,
        }
        train_records.append(rec)

    # 5. Blind Holdout configs: baseline + n_blind_seen diverse train configs + n_blind_unseen new configs
    blind_records: list[dict[str, Any]] = []
    # Always include s1_cfg_001 baseline first
    blind_selected: list[tuple[str, str, dict[str, Any]]] = [
        ("s1_cfg_001", "blind_baseline", dict(selected[0]))
    ]
    # Pick n_blind_seen diverse configs from train_records[1:]
    rem_train = list(zip([r["config_id"] for r in train_records[1:]], selected[1:]))
    for _ in range(min(n_blind_seen, len(rem_train))):
        best_item = max(
            rem_train,
            key=lambda item: min(_gower_dist(item[1], b[2]) for b in blind_selected),
        )
        blind_selected.append((best_item[0], "blind_seen_cfg", dict(best_item[1])))
        rem_train = [x for x in rem_train if x[0] != best_item[0]]

    # Pick n_blind_unseen brand-new configs never used in Training!
    unseen_pool = [c for c in all_legal if _cfg_key(c) not in seen_keys]
    rng.shuffle(unseen_pool)
    for u_idx in range(1, min(n_blind_unseen, len(unseen_pool)) + 1):
        cands = rng.sample(unseen_pool, k=min(200, len(unseen_pool)))
        best_u = max(cands, key=lambda c: min(_gower_dist(c, b[2]) for b in blind_selected))
        blind_selected.append((f"s1_blind_{u_idx:03d}", "blind_unseen_cfg", dict(best_u)))
        ku = _cfg_key(best_u)
        unseen_pool = [c for c in unseen_pool if _cfg_key(c) != ku]

    for b_i, (cid, role, c) in enumerate(blind_selected):
        blind_records.append(
            {
                "config_id": cid,
                "config_role": role,
                "eval_pool": "blind_holdout",
                "rep_id": 1,
                "shard_idx": b_i % n_blind_shards,
                **c,
            }
        )

    # 6. Stability check: 8 diverse anchor configs x 2 extra repeats (rep_id=2, 3) on train_lodo
    anchor_pick = [train_records[0]]
    cand_anchors = train_records[1: min(25, len(train_records))]
    while len(anchor_pick) < min(8, len(train_records)) and cand_anchors:
        nxt = max(cand_anchors, key=lambda r: min(_gower_dist(r, a) for a in anchor_pick))
        anchor_pick.append(nxt)
        cand_anchors = [x for x in cand_anchors if x["config_id"] != nxt["config_id"]]

    stability_records: list[dict[str, Any]] = []
    for rep in (2, 3):
        for r in anchor_pick:
            rec = {k: r[k] for k in ["config_id", *KNOB_ORDER]}
            rec["config_role"] = "stability_repeat"
            rec["eval_pool"] = "train_lodo"
            rec["rep_id"] = rep
            rec["shard_idx"] = 0
            stability_records.append(rec)

    return {
        "seed": seed,
        "total_legal_space_size": len(all_legal),
        "verified_domains": domains,
        "blocked_attn_kv_pairs": sorted(list(blocked_attn_kv)),
        "n_train_configs": len(train_records),
        "n_blind_configs": len(blind_records),
        "n_stability_runs": len(stability_records),
        "n_train_shards": n_train_shards,
        "n_blind_shards": n_blind_shards,
        "train_configs": train_records,
        "blind_configs": blind_records,
        "stability_configs": stability_records,
    }


def write_doe_files(doe: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage1_configs.json"
    csv_path = out_dir / "stage1_configs.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(doe, f, indent=2)

    all_rows = doe["train_configs"] + doe["blind_configs"] + doe["stability_configs"]
    fieldnames = ["config_id", "eval_pool", "rep_id", "shard_idx", "config_role", *KNOB_ORDER]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in fieldnames})
    return json_path, csv_path


if __name__ == "__main__":
    # Quick local sanity test with default domains
    doe = generate_stage1_doe({})
    print(
        f"DOE test OK: legal_space={doe['total_legal_space_size']}, "
        f"train={doe['n_train_configs']}, blind={doe['n_blind_configs']}, "
        f"stability={doe['n_stability_runs']}"
    )
