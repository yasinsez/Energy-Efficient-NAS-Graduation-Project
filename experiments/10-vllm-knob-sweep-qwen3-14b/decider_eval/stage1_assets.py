#!/usr/bin/env python3
"""Build Stage 1 Qwen3-14B workload metadata, shared-prefix Workload #9, and offline ground-truth labels.

Uses strictly local cached Hugging Face datasets (HF_DATASETS_OFFLINE=1) and existing scored
features from artifacts/multi-model-bsc-benchmark/ — zero internet downloads.
"""

from __future__ import annotations

import collections
import gzip
import json
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from datasets import load_dataset

from decider_eval.features import extract_model_free_geometry, make_head_tail_window

PREV_ARTIFACT_DIR = Path(
    "../../results/multi-model-bsc-benchmark"
)
STAGE1_ARTIFACT_DIR = Path(
    "../../results/stage1-qwen3-14b-knobs"
)

TRAIN_DATASETS = [
    "nq_open",
    "mmlu",
    "gsm8k",
    "hendrycks_math",
    "humaneval",
    "alpaca",
    "cnn_dailymail",
    "longbench_v2",
    "qmsum_shared_prefix",
]

BLIND_HOLDOUT_DATASETS = [
    "arc_challenge",
    "svamp",
    "bigcodebench",
    "dialogsum",
    "quality",
]

ALL_STAGE1_DATASETS = TRAIN_DATASETS + BLIND_HOLDOUT_DATASETS

DATASET_GROUP_MAP = {
    "nq_open": ("Short QA", "short_factual_qa", "train_lodo"),
    "mmlu": ("Short QA", "short_factual_qa", "train_lodo"),
    "gsm8k": ("Math", "math_reasoning", "train_lodo"),
    "hendrycks_math": ("Math", "math_reasoning", "train_lodo"),
    "humaneval": ("Code", "code_generation", "train_lodo"),
    "alpaca": ("Chat/Summ", "general_chat_summarization", "train_lodo"),
    "cnn_dailymail": ("Chat/Summ", "general_chat_summarization", "train_lodo"),
    "longbench_v2": ("Long Ctx", "long_context", "train_lodo"),
    "qmsum_shared_prefix": ("Shared Prefix", "long_context", "train_lodo"),
    "arc_challenge": ("Short QA", "short_factual_qa", "blind_holdout"),
    "svamp": ("Math", "math_reasoning", "blind_holdout"),
    "bigcodebench": ("Code", "code_generation", "blind_holdout"),
    "dialogsum": ("Chat/Summ", "general_chat_summarization", "blind_holdout"),
    "quality": ("Long Ctx", "long_context", "blind_holdout"),
}


def build_qmsum_shared_prefix(
    n_meetings: int = 10,
    queries_per_meeting: int = 10,
    prefix_max_chars: int = 14500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct Workload #9 (N=100) from cached pszemraj/qmsum-cleaned train split.

    Every prompt in a meeting group shares a byte-identical ~14.5k-char (~3.6k-token)
    transcript prefix BEFORE the specific question so vLLM automatic prefix caching
    achieves ~85-90% real KV-cache hit rate.
    """
    ds = load_dataset("pszemraj/qmsum-cleaned", split="train")
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for idx, row in enumerate(ds):
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not inp or not out or "\n" not in inp:
            continue
        query, transcript = inp.split("\n", 1)
        query = query.strip()
        transcript = transcript.strip()
        if len(transcript) < 3000 or not query:
            continue
        key = transcript[:300]
        groups[key].append({"row_idx": idx, "query": query, "transcript": transcript, "reference": out})

    # Keep meetings with at least queries_per_meeting unique queries
    eligible = []
    for key, items in groups.items():
        dedup_q: list[dict[str, Any]] = []
        seen_q: set[str] = set()
        for it in items:
            ql = it["query"].lower()
            if ql not in seen_q:
                seen_q.add(ql)
                dedup_q.append(it)
        if len(dedup_q) >= queries_per_meeting:
            eligible.append((key, dedup_q))

    # Deterministically select meetings with well-sized transcripts (~12k-45k chars)
    eligible.sort(key=lambda kv: (-len(kv[1]), kv[0]))
    rng = random.Random(seed + 909)
    pool = eligible[: max(n_meetings * 2, len(eligible))]
    chosen_groups = rng.sample(pool, k=n_meetings)

    prompts_out: list[dict[str, Any]] = []
    gt_out: list[dict[str, Any]] = []

    for m_idx, (_, items) in enumerate(chosen_groups):
        # Use ONE canonical shared prefix string for all queries of this meeting
        canonical_tr = items[0]["transcript"]
        shared_prefix = make_head_tail_window(canonical_tr, max_chars=prefix_max_chars, head_ratio=0.65)
        selected_q = items[:queries_per_meeting]
        for q_idx, it in enumerate(selected_q):
            item_id = f"qmsum_sp_m{m_idx:02d}_q{q_idx:02d}_r{it['row_idx']}"
            full_prompt = f"Meeting Transcript:\n{canonical_tr}\n\nQuestion: {it['query']}"
            exec_prompt = f"Meeting Transcript:\n{shared_prefix}\n\nQuestion: {it['query']}"
            mf_full, mf_ms = extract_model_free_geometry(full_prompt)
            prompts_out.append(
                {
                    "item_id": item_id,
                    "split_group": "train_lodo",
                    "dataset": "qmsum_shared_prefix",
                    "true_category": "long_context",
                    "is_core_612": False,
                    "original_chars": len(full_prompt),
                    "exec_chars": len(exec_prompt),
                    "exec_prompt": exec_prompt,
                    "prefix_group_id": f"m{m_idx:02d}",
                    "model_free": mf_full,
                    "model_free_latency_ms": mf_ms,
                }
            )
            gt_out.append(
                {
                    "item_id": item_id,
                    "dataset": "qmsum_shared_prefix",
                    "eval_split": "train_lodo",
                    "metric_type": "rougeL_f1",
                    "reference": it["reference"],
                    "prefix_group_id": f"m{m_idx:02d}",
                }
            )

    return prompts_out, gt_out


def extract_ground_truth_for_existing(scored_jsonl: Path) -> list[dict[str, Any]]:
    """Align the 13 existing Stage 1 datasets' item_ids with exact cached HF ground truth."""
    wanted_datasets = set(ALL_STAGE1_DATASETS) - {"qmsum_shared_prefix"}
    items_by_ds: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with open(scored_jsonl, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["dataset"] in wanted_datasets:
                items_by_ds[r["dataset"]].append(r)

    gt_rows: list[dict[str, Any]] = []

    # 1. nq_open: item_id = nq_open_{idx} (validation)
    ds = load_dataset("google-research-datasets/nq_open", "nq_open", split="validation")
    for it in items_by_ds["nq_open"]:
        idx = int(it["item_id"].split("_")[-1])
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "nq_open",
                "eval_split": "train_lodo",
                "metric_type": "nq_relaxed_em",
                "answers": list(ds[idx]["answer"]),
            }
        )

    # 2. mmlu: item_id = mmlu_{idx} (test)
    ds = load_dataset("cais/mmlu", "all", split="test")
    letters = ["A", "B", "C", "D"]
    for it in items_by_ds["mmlu"]:
        idx = int(it["item_id"].split("_")[-1])
        ans = ds[idx]["answer"]
        ans_letter = letters[int(ans)] if isinstance(ans, int) else str(ans).strip().upper()
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "mmlu",
                "eval_split": "train_lodo",
                "metric_type": "mcq_em",
                "answer_letter": ans_letter,
                "choices": list(ds[idx]["choices"]),
            }
        )

    # 3. gsm8k: item_id = gsm8k_{idx} (test)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    for it in items_by_ds["gsm8k"]:
        idx = int(it["item_id"].split("_")[-1])
        raw_ans = str(ds[idx]["answer"])
        gold = raw_ans.split("####")[-1].strip() if "####" in raw_ans else raw_ans.strip()
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "gsm8k",
                "eval_split": "train_lodo",
                "metric_type": "math_em",
                "gold_answer": gold,
            }
        )

    # 4. hendrycks_math: item_id = math_{idx} (algebra test)
    ds = load_dataset("EleutherAI/hendrycks_math", "algebra", split="test")
    for it in items_by_ds["hendrycks_math"]:
        idx = int(it["item_id"].split("_")[-1])
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "hendrycks_math",
                "eval_split": "train_lodo",
                "metric_type": "math_em",
                "gold_solution": str(ds[idx]["solution"]),
            }
        )

    # 5. humaneval: item_id = humaneval_HumanEval_{num} (test)
    ds = load_dataset("openai/openai_humaneval", "openai_humaneval", split="test")
    he_map = {row["task_id"].replace("/", "_"): row for row in ds}
    for it in items_by_ds["humaneval"]:
        key = it["item_id"][len("humaneval_") :]
        row = he_map[key]
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "humaneval",
                "eval_split": "train_lodo",
                "metric_type": "code_pass1",
                "prompt": str(row["prompt"]),
                "test": str(row["test"]),
                "entry_point": str(row["entry_point"]),
            }
        )

    # 6. alpaca: item_id = alpaca_{idx} (train)
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    for it in items_by_ds["alpaca"]:
        idx = int(it["item_id"].split("_")[-1])
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "alpaca",
                "eval_split": "train_lodo",
                "metric_type": "rougeL_f1",
                "reference": str(ds[idx]["output"]),
            }
        )

    # 7. cnn_dailymail: item_id = cnn_dm_{idx} (test)
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    for it in items_by_ds["cnn_dailymail"]:
        idx = int(it["item_id"].split("_")[-1])
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "cnn_dailymail",
                "eval_split": "train_lodo",
                "metric_type": "rougeL_f1",
                "reference": str(ds[idx]["highlights"]),
            }
        )

    # 8. longbench_v2: item_id = longbench_v2_{idx} (train)
    ds = load_dataset("zai-org/LongBench-v2", split="train")
    for it in items_by_ds["longbench_v2"]:
        idx = int(it["item_id"].split("_")[-1])
        row = ds[idx]
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "longbench_v2",
                "eval_split": "train_lodo",
                "metric_type": "mcq_em",
                "answer_letter": str(row["answer"]).strip().upper(),
                "choices": [row["choice_A"], row["choice_B"], row["choice_C"], row["choice_D"]],
            }
        )

    # 9. arc_challenge (blind_holdout): item_id = arc_{id}
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_map = {str(row["id"]): row for row in ds}
    for it in items_by_ds["arc_challenge"]:
        key = it["item_id"][len("arc_") :]
        row = arc_map[key]
        raw_key = str(row["answerKey"]).strip().upper()
        labels = [str(x).strip().upper() for x in row["choices"]["label"]]
        texts = list(row["choices"]["text"])
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "arc_challenge",
                "eval_split": "blind_holdout",
                "metric_type": "mcq_em",
                "answer_letter": raw_key,
                "choice_labels": labels,
                "choices": texts,
            }
        )

    # 10. svamp (blind_holdout): item_id = svamp_{idx}
    ds = load_dataset("ChilleD/SVAMP", split="test")
    for it in items_by_ds["svamp"]:
        idx = int(it["item_id"].split("_")[-1])
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "svamp",
                "eval_split": "blind_holdout",
                "metric_type": "math_em",
                "gold_answer": str(ds[idx]["Answer"]).strip(),
            }
        )

    # 11. bigcodebench (blind_holdout): item_id = bcb_{task_id_underscored}
    ds = load_dataset("bigcode/bigcodebench", split="v0.1.2")
    bcb_map = {str(row["task_id"]).replace("/", "_"): row for row in ds}
    for it in items_by_ds["bigcodebench"]:
        key = it["item_id"][len("bcb_") :]
        row = bcb_map[key]
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "bigcodebench",
                "eval_split": "blind_holdout",
                "metric_type": "code_pass1",
                "prompt": str(row.get("code_prompt") or ""),
                "test": str(row["test"]),
                "entry_point": str(row["entry_point"]),
            }
        )

    # 12. dialogsum (blind_holdout): item_id = dialogsum_{idx}
    ds = load_dataset("knkarthick/dialogsum", split="test")
    for it in items_by_ds["dialogsum"]:
        idx = int(it["item_id"].split("_")[-1])
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "dialogsum",
                "eval_split": "blind_holdout",
                "metric_type": "rougeL_f1",
                "reference": str(ds[idx]["summary"]),
            }
        )

    # 13. quality (blind_holdout): item_id = quality_{idx}
    ds = load_dataset("emozilla/quality", split="validation")
    for it in items_by_ds["quality"]:
        idx = int(it["item_id"].split("_")[-1])
        row = ds[idx]
        ans = row["answer"]
        opts = list(row["options"])
        # emozilla/quality uses 0-indexed int (0..3) or 1-indexed — check range dynamically
        if isinstance(ans, int):
            ans_idx = ans if 0 <= ans < len(opts) else ans - 1
            ans_letter = "ABCDEFGH"[ans_idx]
        else:
            ans_letter = str(ans).strip().upper()
        gt_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": "quality",
                "eval_split": "blind_holdout",
                "metric_type": "mcq_em",
                "answer_letter": ans_letter,
                "choices": opts,
            }
        )

    return gt_rows


def build_stage1_assets(out_dir: Path = STAGE1_ARTIFACT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = PREV_ARTIFACT_DIR / "benchmark_prompts_scored.jsonl"

    sp_prompts, sp_gt = build_qmsum_shared_prefix()
    existing_gt = extract_ground_truth_for_existing(scored_path)
    all_gt = existing_gt + sp_gt

    # Save Workload #9 prompts (~50 KB gzipped) for upload to BSC
    sp_gz = out_dir / "qmsum_shared_prefix_100.jsonl.gz"
    with gzip.open(sp_gz, "wt", encoding="utf-8") as gz:
        for row in sp_prompts:
            gz.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Save full 1,400-item ground truth locally for offline CPU accuracy evaluation
    gt_path = out_dir / "stage1_ground_truth.jsonl"
    with open(gt_path, "w", encoding="utf-8") as f:
        for row in all_gt:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_ds = collections.Counter(r["dataset"] for r in all_gt)
    unique_prefixes = len({p["exec_prompt"].split("\n\nQuestion:")[0] for p in sp_prompts})
    summary = {
        "n_datasets": len(by_ds),
        "n_total_gt_items": len(all_gt),
        "counts_by_dataset": dict(sorted(by_ds.items())),
        "qmsum_shared_prefix_prompts": len(sp_prompts),
        "qmsum_shared_prefix_unique_docs": unique_prefixes,
        "qmsum_shared_prefix_gz_bytes": sp_gz.stat().st_size,
        "qmsum_shared_prefix_gz": str(sp_gz),
        "ground_truth_jsonl": str(gt_path),
    }
    with open(out_dir / "stage1_assets_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    info = build_stage1_assets()
    print(json.dumps(info, indent=2))
