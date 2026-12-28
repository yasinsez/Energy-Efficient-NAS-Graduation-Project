#!/usr/bin/env python3
"""Build the unified, color-coded single-table master view of all 10 BSC MareNostrum 5
H100 benchmark jobs (Model-Free + NVIDIA DeBERTa-v3 + Perplexity Decider-Flash 4B +
Perplexity Decider-v1.3 27B + all 7 dense Target LLMs 2.6B -> 72B at B=1 and B=32)
on the exact same 18 dataset rows.

Jobs still queued on MareNostrum 5 automatically appear in distinct shaded placeholder
columns (blank in CSV/XLSX, muted striped '—' in HTML) and turn into full colored
measured columns as soon as their results sync.

Outputs (all in the same directory):
  - dataset-master-table.html  (interactive, self-contained, color-coded single table)
  - dataset-master-table.xlsx  (color-coded Excel workbook with frozen panes, stdlib OOXML)
  - dataset_master_table.csv   (complete flat CSV, 18 rows x all columns)
  - dataset-master-table.md    (markdown summary & links)
"""

from __future__ import annotations

import csv
import html
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np

ART_DIR = Path(__file__).resolve().parent
RAW_DIR = Path.home() / ".cache" / "thesis_bsc_raw"

ALL_TARGET_MODELS = [
    # (model_label, short_display, slug, param_b, slurm_job_hint)
    ("gemma-2-2b-it", "gemma-2-2b", "gemma2_2b", 2.6, "49545464"),
    ("Llama-3.2-3B-Instruct", "Llama-3.2-3B", "llama32_3b", 3.2, "49546253"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B", "mistral_7b", 7.2, "49549396"),
    ("Qwen3.5-9B", "Qwen3.5-9B", "qwen35_9b", 9.0, "49545410"),
    ("Qwen3-14B", "Qwen3-14B", "qwen3_14b", 14.8, "49545411"),
    ("Qwen3.5-27B", "Qwen3.5-27B", "qwen35_27b", 27.0, "49545412"),
    ("Qwen2.5-72B-Instruct", "Qwen2.5-72B", "qwen25_72b", 72.0, "49545413"),
]

CAT_ORDER = [
    "short_factual_qa",
    "math_reasoning",
    "code_generation",
    "long_context",
    "general_chat_summarization",
]
CAT_SHORT = {
    "short_factual_qa": "Short QA",
    "math_reasoning": "Math",
    "code_generation": "Code",
    "long_context": "Long Ctx",
    "general_chat_summarization": "Chat/Summ",
}
CAT_BADGE = {
    "Short QA": ("#dbeafe", "#1e40af"),
    "Math": ("#fef3c7", "#92400e"),
    "Code": ("#dcfce7", "#166534"),
    "Long Ctx": ("#fce7f3", "#9d174d"),
    "Chat/Summ": ("#ede9fe", "#5b21b6"),
}

MF_KEYS = [
    ("n_words", "Words", "0f"),
    ("n_lines", "Lines", "1f"),
    ("chars_per_word", "Ch/Word", "2f"),
    ("newline_per_word", "NL/Word", "3f"),
    ("shannon_byte_entropy", "Entropy", "2f"),
    ("zlib_compression_ratio", "Zlib", "2f"),
]

DEB_COMP = [
    ("reasoning", "Reas"),
    ("creativity_scope", "Creat"),
    ("contextual_knowledge", "CtxKn"),
    ("domain_knowledge", "Domain"),
    ("constraint_ct", "Constr"),
    ("number_of_few_shots", "FewSh"),
]

DEB_TASKS = [
    ("Open QA", "Open QA"),
    ("Closed QA", "Closed QA"),
    ("Code Generation", "Code Gen"),
    ("Summarization", "Summ"),
    ("Text Generation", "Text Gen"),
    ("Rewrite", "Rewrite"),
    ("Chatbot", "Chatbot"),
    ("Brainstorming", "Brainst"),
    ("Extraction", "Extract"),
    ("Classification", "Classif"),
    ("Other", "Other"),
    ("Unknown", "Unk"),
]

DEC_AXES = [
    ("exactness_sensitivity", "Exact"),
    ("reasoning_complexity", "Reas"),
    ("long_context_dependency", "LongCtx"),
    ("executable_formal_output", "Code"),
    ("quantitative_calculation", "Math"),
    ("context_grounded_synthesis", "CtxSyn"),
    ("open_ended_creativity", "Creat"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def col_letter(idx_1based: int) -> str:
    s = ""
    n = idx_1based
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def build_data() -> tuple[list[dict[str, Any]], set[str], bool]:
    scored = load_jsonl(ART_DIR / "benchmark_prompts_scored.jsonl")
    deb_b1 = {x["item_id"]: x for x in load_jsonl(RAW_DIR / "profiler_nvidia_deberta/per_prompt_b1.jsonl")}
    deb_ds = {x["dataset"]: x for x in load_jsonl(RAW_DIR / "profiler_nvidia_deberta/per_dataset_batched.jsonl")}
    fla_b1 = {x["item_id"]: x for x in load_jsonl(RAW_DIR / "profiler_pplx_decider_flash_v1_3/per_prompt_b1.jsonl")}
    fla_ds = {x["dataset"]: x for x in load_jsonl(RAW_DIR / "profiler_pplx_decider_flash_v1_3/per_dataset_batched.jsonl")}
    d27_b1 = {x["item_id"]: x for x in load_jsonl(RAW_DIR / "profiler_pplx_decider_v1_3/per_prompt_b1.jsonl")}
    d27_ds = {x["dataset"]: x for x in load_jsonl(RAW_DIR / "profiler_pplx_decider_v1_3/per_dataset_batched.jsonl")}
    has_d27_hw = len(d27_b1) == len(scored) and len(d27_ds) == 18

    with open(ART_DIR / "multi_model_per_prompt_b1.csv", encoding="utf-8") as f:
        b1_rows = list(csv.DictReader(f))
    with open(ART_DIR / "multi_model_per_dataset_batched.csv", encoding="utf-8") as f:
        ds_rows = list(csv.DictReader(f))

    completed_models = set(r["model_label"] for r in b1_rows) & set(r["model_label"] for r in ds_rows)

    by_ds_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_ds_sc[r["dataset"]].append(r)

    ds_order = sorted(by_ds_sc.keys(), key=lambda d: (CAT_ORDER.index(by_ds_sc[d][0]["true_category"]), d))

    b1_by_md: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in b1_rows:
        b1_by_md[(r["model_label"], r["dataset"])].append(r)
    ds_by_md = {(r["model_label"], r["dataset"]): r for r in ds_rows}

    ref_model = next((m[0] for m in ALL_TARGET_MODELS if m[0] in completed_models), None)

    records: list[dict[str, Any]] = []
    for d in ds_order:
        srows = by_ds_sc[d]
        cat = srows[0]["true_category"]
        chars = [float(r["original_chars"]) for r in srows]
        rec: dict[str, Any] = {
            "dataset": d,
            "group": CAT_SHORT[cat],
            "true_category": cat,
            "n_total": len(srows),
            "n_b1": len(b1_by_md[(ref_model, d)]) if ref_model else 0,
            "prompt_chars_mean": round(float(np.mean(chars)), 1),
            "prompt_chars_med": round(float(np.median(chars)), 1),
        }

        # Model-Free 6d
        for k, _, _ in MF_KEYS:
            vals = [float(r["model_free"][k]) for r in srows]
            rec[f"mf_{k}_mean"] = round(float(np.mean(vals)), 4)
            rec[f"mf_{k}_med"] = round(float(np.median(vals)), 4)

        # DeBERTa-v3 complexity & task probs + H100 cost
        for k, _ in DEB_COMP:
            vals = [float(deb_b1[r["item_id"]]["nvidia_complexity"][k]) for r in srows]
            rec[f"deb_comp_{k}_mean"] = round(float(np.mean(vals)), 4)
            rec[f"deb_comp_{k}_med"] = round(float(np.median(vals)), 4)
        for tk, _ in DEB_TASKS:
            vals = [float(deb_b1[r["item_id"]]["nvidia_task_probs"][tk]) for r in srows]
            slug = tk.lower().replace(" ", "_")
            rec[f"deb_task_{slug}_mean"] = round(float(np.mean(vals)), 4)
            rec[f"deb_task_{slug}_med"] = round(float(np.median(vals)), 4)
        deb_ms = [float(deb_b1[r["item_id"]]["latency_ms"]) for r in srows]
        deb_j = [float(deb_b1[r["item_id"]]["gpu_energy_j"]) for r in srows]
        rec["prof_deb_b1_ms_mean"] = round(float(np.mean(deb_ms)), 2)
        rec["prof_deb_b1_ms_med"] = round(float(np.median(deb_ms)), 2)
        rec["prof_deb_b1_j_mean"] = round(float(np.mean(deb_j)), 3)
        rec["prof_deb_b1_j_med"] = round(float(np.median(deb_j)), 3)
        rec["prof_deb_batched_ms"] = round(float(deb_ds[d]["ms_per_prompt"]), 2)
        rec["prof_deb_batched_j"] = round(float(deb_ds[d]["mj_per_prompt"]) / 1000.0, 3)

        # Decider-Flash (4B) raw axes + H100 cost
        for k, _ in DEC_AXES:
            vals = [float(fla_b1[r["item_id"]]["decider_8axis"][k]) for r in srows]
            rec[f"dec4b_{k}_mean"] = round(float(np.mean(vals)), 4)
            rec[f"dec4b_{k}_med"] = round(float(np.median(vals)), 4)
        ot4 = [float(fla_b1[r["item_id"]]["decider_pred_out_arith"]) for r in srows]
        rec["dec4b_pred_tok_mean"] = round(float(np.mean(ot4)), 1)
        rec["dec4b_pred_tok_med"] = round(float(np.median(ot4)), 1)
        fla_ms = [float(fla_b1[r["item_id"]]["latency_ms"]) for r in srows]
        fla_j = [float(fla_b1[r["item_id"]]["gpu_energy_j"]) for r in srows]
        rec["prof_dec4b_b1_ms_mean"] = round(float(np.mean(fla_ms)), 1)
        rec["prof_dec4b_b1_ms_med"] = round(float(np.median(fla_ms)), 1)
        rec["prof_dec4b_b1_j_mean"] = round(float(np.mean(fla_j)), 2)
        rec["prof_dec4b_b1_j_med"] = round(float(np.median(fla_j)), 2)
        rec["prof_dec4b_batched_ms"] = round(float(fla_ds[d]["ms_per_prompt"]), 1)
        rec["prof_dec4b_batched_j"] = round(float(fla_ds[d]["mj_per_prompt"]) / 1000.0, 2)

        # Decider-v1.3 (27B) raw axes + H100 cost (None when pending)
        for k, _ in DEC_AXES:
            vals = [float(r["decider_8axis"][k]) for r in srows]
            rec[f"dec27_{k}_mean"] = round(float(np.mean(vals)), 4)
            rec[f"dec27_{k}_med"] = round(float(np.median(vals)), 4)
        ot27 = [float(r["decider_pred_out_arith"]) for r in srows]
        rec["dec27_pred_tok_mean"] = round(float(np.mean(ot27)), 1)
        rec["dec27_pred_tok_med"] = round(float(np.median(ot27)), 1)
        if has_d27_hw:
            d27_ms = [float(d27_b1[r["item_id"]]["latency_ms"]) for r in srows]
            d27_j = [float(d27_b1[r["item_id"]]["gpu_energy_j"]) for r in srows]
            rec["prof_dec27_b1_ms_mean"] = round(float(np.mean(d27_ms)), 1)
            rec["prof_dec27_b1_ms_med"] = round(float(np.median(d27_ms)), 1)
            rec["prof_dec27_b1_j_mean"] = round(float(np.mean(d27_j)), 2)
            rec["prof_dec27_b1_j_med"] = round(float(np.median(d27_j)), 2)
            rec["prof_dec27_batched_ms"] = round(float(d27_ds[d]["ms_per_prompt"]), 1)
            rec["prof_dec27_batched_j"] = round(float(d27_ds[d]["mj_per_prompt"]) / 1000.0, 2)
        else:
            for k in (
                "prof_dec27_b1_ms_mean",
                "prof_dec27_b1_ms_med",
                "prof_dec27_b1_j_mean",
                "prof_dec27_b1_j_med",
                "prof_dec27_batched_ms",
                "prof_dec27_batched_j",
            ):
                rec[k] = None

        # All 7 Target LLMs (completed values or None placeholders for queued jobs)
        b32_outs = []
        b32_peaks = []
        for mlabel, _, mslug, _, _ in ALL_TARGET_MODELS:
            if mlabel in completed_models:
                mr = b1_by_md[(mlabel, d)]
                ej = [float(x["gpu_energy_j"]) for x in mr]
                lt = [float(x["total_latency_ms"]) / 1000.0 for x in mr]
                ot = [float(x["output_tokens"]) for x in mr]
                pw = [float(x["gpu_avg_power_w"]) for x in mr]
                mj = [float(x["gpu_mj_per_output_token"]) for x in mr]
                rec[f"{mslug}_b1_j_mean"] = round(float(np.mean(ej)), 1)
                rec[f"{mslug}_b1_j_med"] = round(float(np.median(ej)), 1)
                rec[f"{mslug}_b1_lat_mean"] = round(float(np.mean(lt)), 2)
                rec[f"{mslug}_b1_lat_med"] = round(float(np.median(lt)), 2)
                rec[f"{mslug}_b1_out_mean"] = round(float(np.mean(ot)), 1)
                rec[f"{mslug}_b1_out_med"] = round(float(np.median(ot)), 1)
                rec[f"{mslug}_b1_pwr_mean"] = round(float(np.mean(pw)), 1)
                rec[f"{mslug}_b1_pwr_med"] = round(float(np.median(pw)), 1)
                rec[f"{mslug}_b1_mj_mean"] = round(float(np.mean(mj)), 0)
                rec[f"{mslug}_b1_mj_med"] = round(float(np.median(mj)), 0)

                dr = ds_by_md[(mlabel, d)]
                rec[f"{mslug}_b32_j"] = round(float(dr["gpu_j_per_request"]), 1)
                rec[f"{mslug}_b32_mj"] = round(float(dr["gpu_mj_per_output_token"]), 1)
                rec[f"{mslug}_b32_out"] = round(float(dr["mean_output_tokens"]), 1)
                rec[f"{mslug}_b32_in"] = round(float(dr["mean_input_tokens"]), 1)
                rec[f"{mslug}_b32_toks"] = round(float(dr["throughput_out_tok_s"]), 0)
                rec[f"{mslug}_b32_pwr"] = round(float(dr["gpu_avg_power_w"]), 1)
                rec[f"{mslug}_b32_peak"] = round(float(dr["gpu_peak_power_w"]), 0)
                b32_outs.append(float(dr["mean_output_tokens"]))
                b32_peaks.append(float(dr["gpu_peak_power_w"]))
            else:
                for suffix in (
                    "b1_j_mean", "b1_j_med", "b1_lat_mean", "b1_lat_med",
                    "b1_out_mean", "b1_out_med", "b1_pwr_mean", "b1_pwr_med",
                    "b1_mj_mean", "b1_mj_med", "b32_j", "b32_mj", "b32_out",
                    "b32_in", "b32_toks", "b32_pwr", "b32_peak",
                ):
                    rec[f"{mslug}_{suffix}"] = None

        rec["llm_avg_out_tok"] = round(float(np.mean(b32_outs)), 1) if b32_outs else None
        rec["llm_max_peak_w"] = round(float(max(b32_peaks)), 0) if b32_peaks else None
        records.append(rec)

    return records, completed_models, has_d27_hw


def define_column_groups(completed_models: set[str], has_d27_hw: bool) -> list[dict[str, Any]]:
    """Define ordered column groups with exact color palette & pending column flags."""
    n_comp = len(completed_models)
    groups: list[dict[str, Any]] = [
        {
            "id": "dataset",
            "title": "Dataset & Prompt Size",
            "hdr_bg": "#334155",
            "hdr_fg": "#ffffff",
            "sub_bg": "#e2e8f0",
            "cell_bg": "#f8fafc",
            "xlsx_hdr": "334155",
            "xlsx_sub": "E2E8F0",
            "xlsx_cell": "F8FAFC",
            "default_on": True,
            "cols": [
                {"label": "Dataset", "type": "str", "mean": "dataset", "med": "dataset", "sticky": 1},
                {"label": "Group", "type": "badge", "mean": "group", "med": "group", "sticky": 2},
                {"label": "N", "type": "int", "mean": "n_total", "med": "n_total"},
                {"label": "N (B=1)", "type": "int", "mean": "n_b1", "med": "n_b1"},
                {"label": "Prompt Chars", "type": "num0", "mean": "prompt_chars_mean", "med": "prompt_chars_med"},
            ],
        },
        {
            "id": "model_free",
            "title": "Model-Free Prompt Features (6d)",
            "hdr_bg": "#0e7490",
            "hdr_fg": "#ffffff",
            "sub_bg": "#cffafe",
            "cell_bg": "#ecfeff",
            "xlsx_hdr": "0E7490",
            "xlsx_sub": "CFFAFE",
            "xlsx_cell": "ECFEFF",
            "default_on": True,
            "cols": [
                {"label": lbl, "type": f"num_{fmt}", "mean": f"mf_{k}_mean", "med": f"mf_{k}_med"}
                for k, lbl, fmt in MF_KEYS
            ],
        },
        {
            "id": "deberta_comp",
            "title": "NVIDIA DeBERTa-v3 (0.18B) — Complexity & H100 Cost",
            "hdr_bg": "#047857",
            "hdr_fg": "#ffffff",
            "sub_bg": "#d1fae5",
            "cell_bg": "#ecfdf5",
            "xlsx_hdr": "047857",
            "xlsx_sub": "D1FAE5",
            "xlsx_cell": "ECFDF5",
            "default_on": True,
            "cols": [
                *[{"label": lbl, "type": "prob", "mean": f"deb_comp_{k}_mean", "med": f"deb_comp_{k}_med"} for k, lbl in DEB_COMP],
                {"label": "B=1 ms", "type": "num1", "mean": "prof_deb_b1_ms_mean", "med": "prof_deb_b1_ms_med"},
                {"label": "B=1 J", "type": "num2", "mean": "prof_deb_b1_j_mean", "med": "prof_deb_b1_j_med"},
                {"label": "B=32 J", "type": "num2", "mean": "prof_deb_batched_j", "med": "prof_deb_batched_j"},
            ],
        },
        {
            "id": "deberta_tasks",
            "title": "NVIDIA DeBERTa-v3 (0.18B) — 12 Task Probabilities",
            "hdr_bg": "#15803d",
            "hdr_fg": "#ffffff",
            "sub_bg": "#dcfce7",
            "cell_bg": "#f0fdf4",
            "xlsx_hdr": "15803D",
            "xlsx_sub": "DCFCE7",
            "xlsx_cell": "F0FDF4",
            "default_on": True,
            "cols": [
                {
                    "label": lbl,
                    "type": "prob",
                    "mean": f"deb_task_{tk.lower().replace(' ', '_')}_mean",
                    "med": f"deb_task_{tk.lower().replace(' ', '_')}_med",
                }
                for tk, lbl in DEB_TASKS
            ],
        },
        {
            "id": "decider_4b",
            "title": "Perplexity Decider-Flash (4.0B) — Raw Axes & H100 Cost",
            "hdr_bg": "#1d4ed8",
            "hdr_fg": "#ffffff",
            "sub_bg": "#dbeafe",
            "cell_bg": "#eff6ff",
            "xlsx_hdr": "1D4ED8",
            "xlsx_sub": "DBEAFE",
            "xlsx_cell": "EFF6FF",
            "default_on": True,
            "cols": [
                *[{"label": lbl, "type": "prob", "mean": f"dec4b_{k}_mean", "med": f"dec4b_{k}_med"} for k, lbl in DEC_AXES],
                {"label": "Pred Tok", "type": "num0", "mean": "dec4b_pred_tok_mean", "med": "dec4b_pred_tok_med"},
                {"label": "B=1 ms", "type": "num0", "mean": "prof_dec4b_b1_ms_mean", "med": "prof_dec4b_b1_ms_med"},
                {"label": "B=1 J", "type": "num1", "mean": "prof_dec4b_b1_j_mean", "med": "prof_dec4b_b1_j_med"},
                {"label": "B=16 J", "type": "num1", "mean": "prof_dec4b_batched_j", "med": "prof_dec4b_batched_j"},
            ],
        },
        {
            "id": "decider_27b",
            "title": "Perplexity Decider-v1.3 (27.0B) — Raw Axes & H100 Cost",
            "hdr_bg": "#6d28d9",
            "hdr_fg": "#ffffff",
            "sub_bg": "#ede9fe",
            "cell_bg": "#f5f3ff",
            "xlsx_hdr": "6D28D9",
            "xlsx_sub": "EDE9FE",
            "xlsx_cell": "F5F3FF",
            "default_on": True,
            "cols": [
                *[{"label": lbl, "type": "prob", "mean": f"dec27_{k}_mean", "med": f"dec27_{k}_med"} for k, lbl in DEC_AXES],
                {"label": "Pred Tok", "type": "num0", "mean": "dec27_pred_tok_mean", "med": "dec27_pred_tok_med"},
                {"label": "B=1 ms", "type": "num0", "mean": "prof_dec27_b1_ms_mean", "med": "prof_dec27_b1_ms_med", "pending": not has_d27_hw, "job": "49550618"},
                {"label": "B=1 J", "type": "num1", "mean": "prof_dec27_b1_j_mean", "med": "prof_dec27_b1_j_med", "pending": not has_d27_hw, "job": "49550618"},
                {"label": "B=4 J", "type": "num1", "mean": "prof_dec27_batched_j", "med": "prof_dec27_batched_j", "pending": not has_d27_hw, "job": "49550618"},
            ],
        },
        {
            "id": "llm_b1",
            "title": f"Target LLMs — Isolated B = 1 Energy (J/req · {n_comp}/7 Completed, {7 - n_comp} Queued)",
            "hdr_bg": "#b45309",
            "hdr_fg": "#ffffff",
            "sub_bg": "#fef3c7",
            "cell_bg": "#fffbeb",
            "xlsx_hdr": "B45309",
            "xlsx_sub": "FEF3C7",
            "xlsx_cell": "FFFBEB",
            "default_on": True,
            "cols": [
                {
                    "label": f"{short} (J)",
                    "type": "num0",
                    "mean": f"{slug}_b1_j_mean",
                    "med": f"{slug}_b1_j_med",
                    "pending": mlabel not in completed_models,
                    "job": jid,
                }
                for mlabel, short, slug, _, jid in ALL_TARGET_MODELS
            ],
        },
        {
            "id": "llm_b32",
            "title": f"Target LLMs — Batched B = 32 Energy (J/req), Actual Out Tok & Peak Power ({n_comp}/7 Completed, {7 - n_comp} Queued)",
            "hdr_bg": "#be123c",
            "hdr_fg": "#ffffff",
            "sub_bg": "#ffe4e6",
            "cell_bg": "#fff1f2",
            "xlsx_hdr": "BE123C",
            "xlsx_sub": "FFE4E6",
            "xlsx_cell": "FFF1F2",
            "default_on": True,
            "cols": [
                {"label": f"Out Tok ({n_comp}-LLM Avg)", "type": "num0", "mean": "llm_avg_out_tok", "med": "llm_avg_out_tok"},
                {"label": "Peak W (Max)", "type": "num0", "mean": "llm_max_peak_w", "med": "llm_max_peak_w"},
                *[
                    {
                        "label": f"{short} B32 (J)",
                        "type": "num1",
                        "mean": f"{slug}_b32_j",
                        "med": f"{slug}_b32_j",
                        "pending": mlabel not in completed_models,
                        "job": jid,
                    }
                    for mlabel, short, slug, _, jid in ALL_TARGET_MODELS
                ],
            ],
        },
        {
            "id": "llm_extra",
            "title": "Expanded Per-Model Hardware Details (All 7 Models: B=1 Out Tok / Lat / Power & B=32 Out Tok / tok/s / mJ/tok)",
            "hdr_bg": "#7c2d12",
            "hdr_fg": "#ffffff",
            "sub_bg": "#ffedd5",
            "cell_bg": "#fff7ed",
            "xlsx_hdr": "7C2D12",
            "xlsx_sub": "FFEDD5",
            "xlsx_cell": "FFF7ED",
            "default_on": False,
            "cols": [
                col
                for mlabel, short, slug, _, jid in ALL_TARGET_MODELS
                for col in (
                    {"label": f"{short} B1 Tok", "type": "num0", "mean": f"{slug}_b1_out_mean", "med": f"{slug}_b1_out_med", "pending": mlabel not in completed_models, "job": jid},
                    {"label": f"{short} B1 s", "type": "num2", "mean": f"{slug}_b1_lat_mean", "med": f"{slug}_b1_lat_med", "pending": mlabel not in completed_models, "job": jid},
                    {"label": f"{short} B1 W", "type": "num0", "mean": f"{slug}_b1_pwr_mean", "med": f"{slug}_b1_pwr_med", "pending": mlabel not in completed_models, "job": jid},
                    {"label": f"{short} B32 Tok", "type": "num0", "mean": f"{slug}_b32_out", "med": f"{slug}_b32_out", "pending": mlabel not in completed_models, "job": jid},
                    {"label": f"{short} B32 tok/s", "type": "num0", "mean": f"{slug}_b32_toks", "med": f"{slug}_b32_toks", "pending": mlabel not in completed_models, "job": jid},
                    {"label": f"{short} B32 mJ/t", "type": "num0", "mean": f"{slug}_b32_mj", "med": f"{slug}_b32_mj", "pending": mlabel not in completed_models, "job": jid},
                )
            ],
        },
    ]
    return groups


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    keys = list(records[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in records:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def write_xlsx(records: list[dict[str, Any]], groups: list[dict[str, Any]], path: Path) -> None:
    """Write a native, color-coded OOXML .xlsx file with distinct gray placeholders for queued columns."""
    fills = [
        '<fill><patternFill patternType="none"/></fill>',
        '<fill><patternFill patternType="gray125"/></fill>',
    ]
    fonts = [
        '<font><sz val="10"/><name val="Calibri"/><color rgb="FF0F172A"/></font>',       # 0 regular
        '<font><b/><sz val="10"/><name val="Calibri"/><color rgb="FFFFFFFF"/></font>',    # 1 white bold
        '<font><b/><sz val="10"/><name val="Calibri"/><color rgb="FF0F172A"/></font>',    # 2 dark bold
        '<font><i/><sz val="10"/><name val="Calibri"/><color rgb="FF64748B"/></font>',    # 3 muted italic (pending)
        '<font><b/><i/><sz val="10"/><name val="Calibri"/><color rgb="FF475569"/></font>', # 4 pending sub-header
    ]
    borders = [
        '<border><left/><right/><top/><bottom/><diagonal/></border>',
        '<border><left style="thin"><color rgb="FFCBD5E1"/></left><right style="thin"><color rgb="FFCBD5E1"/></right><top style="thin"><color rgb="FFCBD5E1"/></top><bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>',
        '<border><left style="medium"><color rgb="FF64748B"/></left><right style="thin"><color rgb="FFCBD5E1"/></right><top style="thin"><color rgb="FFCBD5E1"/></top><bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>',
        '<border><left style="dashed"><color rgb="FF94A3B8"/></left><right style="dashed"><color rgb="FF94A3B8"/></right><top style="thin"><color rgb="FFCBD5E1"/></top><bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>',
    ]
    numfmts = [
        (164, "0.00"),
        (165, "0.0"),
        (166, "#,##0"),
        (167, "0.000"),
    ]
    cell_xfs = [
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>',
    ]
    style_map: dict[tuple[str, str, str, bool], int] = {}

    def add_fill(hex6: str) -> int:
        xml = f'<fill><patternFill patternType="solid"><fgColor rgb="FF{hex6}"/><bgColor indexed="64"/></patternFill></fill>'
        if xml not in fills:
            fills.append(xml)
        return fills.index(xml)

    def get_style(kind: str, hex6: str, fmt_key: str, left_thick: bool = False) -> int:
        key = (kind, hex6, fmt_key, left_thick)
        if key in style_map:
            return style_map[key]
        fill_id = add_fill(hex6)
        b_id = 3 if kind.startswith("pend_") else (2 if left_thick else 1)
        if kind == "hdr":
            xf = f'<xf numFmtId="0" fontId="1" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        elif kind == "sub":
            xf = f'<xf numFmtId="0" fontId="2" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        elif kind == "pend_sub":
            xf = f'<xf numFmtId="0" fontId="4" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        elif kind == "pend_cell":
            xf = f'<xf numFmtId="0" fontId="3" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        else:
            nf = {"str": 0, "int": 166, "num0": 166, "num1": 165, "num2": 164, "prob": 164, "num_0f": 166, "num_1f": 165, "num_2f": 164, "num_3f": 167, "badge": 0}.get(fmt_key, 0)
            align = "left" if fmt_key in ("str", "badge") else "right"
            font_id = 2 if fmt_key == "str" else 0
            xf = f'<xf numFmtId="{nf}" fontId="{font_id}" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyNumberFormat="1" applyAlignment="1"><alignment horizontal="{align}" vertical="center"/></xf>'
        cell_xfs.append(xf)
        idx = len(cell_xfs) - 1
        style_map[key] = idx
        return idx

    def make_sheet_xml(stat_mode: str) -> str:
        merges: list[str] = []
        col_defs: list[str] = []
        row1_cells: list[str] = []
        row2_cells: list[str] = []
        flat_cols: list[tuple[dict[str, Any], dict[str, Any], bool]] = []

        c_idx = 1
        for gi, g in enumerate(groups):
            start_c = c_idx
            for ci, col in enumerate(g["cols"]):
                is_group_start = ci == 0 and gi > 0
                is_pend = bool(col.get("pending"))
                flat_cols.append((g, col, is_group_start))
                col_w = 18 if col["label"] == "Dataset" else (13.5 if is_pend else (12 if col["label"] in ("Group", "Prompt Chars") else 10.5))
                col_defs.append(f'<col min="{c_idx}" max="{c_idx}" width="{col_w}" customWidth="1"/>')
                s_hdr = get_style("hdr", g["xlsx_hdr"], "str", is_group_start)
                s_sub = get_style("pend_sub", "E2E8F0", "str", is_group_start) if is_pend else get_style("sub", g["xlsx_sub"], "str", is_group_start)
                ref1 = f"{col_letter(c_idx)}1"
                ref2 = f"{col_letter(c_idx)}2"
                if ci == 0:
                    row1_cells.append(f'<c r="{ref1}" t="inlineStr" s="{s_hdr}"><is><t>{xml_escape(g["title"])}</t></is></c>')
                else:
                    row1_cells.append(f'<c r="{ref1}" s="{s_hdr}"/>')
                sub_lbl = f'{col["label"]} (queued)' if is_pend else col["label"]
                row2_cells.append(f'<c r="{ref2}" t="inlineStr" s="{s_sub}"><is><t>{xml_escape(sub_lbl)}</t></is></c>')
                c_idx += 1
            end_c = c_idx - 1
            if end_c > start_c:
                merges.append(f'<mergeCell ref="{col_letter(start_c)}1:{col_letter(end_c)}1"/>')

        rows_xml = [
            f'<row r="1" ht="24" customHeight="1">{"".join(row1_cells)}</row>',
            f'<row r="2" ht="28" customHeight="1">{"".join(row2_cells)}</row>',
        ]

        for ri, rec in enumerate(records, start=3):
            cells = []
            for ci_0, (g, col, is_start) in enumerate(flat_cols):
                ref = f"{col_letter(ci_0 + 1)}{ri}"
                val = rec[col[stat_mode]]
                if col.get("pending") or val is None:
                    s_id = get_style("pend_cell", "F1F5F9", "str", is_start)
                    cells.append(f'<c r="{ref}" s="{s_id}"/>')
                elif col["type"] in ("str", "badge"):
                    s_id = get_style("cell", g["xlsx_cell"], col["type"], is_start)
                    cells.append(f'<c r="{ref}" t="inlineStr" s="{s_id}"><is><t>{xml_escape(str(val))}</t></is></c>')
                else:
                    s_id = get_style("cell", g["xlsx_cell"], col["type"], is_start)
                    cells.append(f'<c r="{ref}" s="{s_id}"><v>{val}</v></c>')
            rows_xml.append(f'<row r="{ri}" ht="19" customHeight="1">{"".join(cells)}</row>')

        # Summary row
        sum_r = len(records) + 3
        sum_cells = []
        for ci_0, (g, col, is_start) in enumerate(flat_cols):
            ref = f"{col_letter(ci_0 + 1)}{sum_r}"
            if col.get("pending"):
                s_id = get_style("pend_sub", "E2E8F0", "str", is_start)
                sum_cells.append(f'<c r="{ref}" t="inlineStr" s="{s_id}"><is><t>queued</t></is></c>')
                continue
            s_id = get_style("sub", g["xlsx_sub"], col["type"], is_start)
            if ci_0 == 0:
                sum_cells.append(f'<c r="{ref}" t="inlineStr" s="{s_id}"><is><t>OVERALL (18-DS Mean)</t></is></c>')
            elif ci_0 == 1:
                sum_cells.append(f'<c r="{ref}" t="inlineStr" s="{s_id}"><is><t>All 5 Groups</t></is></c>')
            elif col["type"] == "int" and col["label"] in ("N", "N (B=1)"):
                tot = sum(int(r[col[stat_mode]]) for r in records)
                sum_cells.append(f'<c r="{ref}" s="{s_id}"><v>{tot}</v></c>')
            elif col["type"] not in ("str", "badge"):
                vals = [float(r[col[stat_mode]]) for r in records if r[col[stat_mode]] is not None]
                avg = float(np.mean(vals)) if vals else 0.0
                sum_cells.append(f'<c r="{ref}" s="{s_id}"><v>{round(avg, 4)}</v></c>')
            else:
                sum_cells.append(f'<c r="{ref}" s="{s_id}"/>')
        rows_xml.append(f'<row r="{sum_r}" ht="21" customHeight="1">{"".join(sum_cells)}</row>')

        merge_xml = f'<mergeCells count="{len(merges)}">{"".join(merges)}</mergeCells>' if merges else ""
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetViews><sheetView workbookViewId="0">'
            '<pane xSplit="2" ySplit="2" topLeftCell="C3" activePane="bottomRight" state="frozen"/>'
            '</sheetView></sheetViews>'
            '<sheetFormatPr defaultRowHeight="19"/>'
            f'<cols>{"".join(col_defs)}</cols>'
            f'<sheetData>{"".join(rows_xml)}</sheetData>'
            f'{merge_xml}'
            '</worksheet>'
        )

    sheet1 = make_sheet_xml("mean")
    sheet2 = make_sheet_xml("med")

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<numFmts count="{len(numfmts)}">'
        + "".join(f'<numFmt numFmtId="{nid}" formatCode="{xml_escape(code)}"/>' for nid, code in numfmts)
        + "</numFmts>"
        f'<fonts count="{len(fonts)}">{"".join(fonts)}</fonts>'
        f'<fills count="{len(fills)}">{"".join(fills)}</fills>'
        f'<borders count="{len(borders)}">{"".join(borders)}</borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        f'<cellXfs count="{len(cell_xfs)}">{"".join(cell_xfs)}</cellXfs>'
        '</styleSheet>'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets>'
        '<sheet name="Master (Mean)" sheetId="1" r:id="rId1"/>'
        '<sheet name="Master (Median)" sheetId="2" r:id="rId2"/>'
        '</sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2)


def write_html(records: list[dict[str, Any]], groups: list[dict[str, Any]], completed_models: set[str], has_d27_hw: bool, path: Path) -> None:
    """Write a completely self-contained, color-coded interactive single-table HTML page."""
    payload = {
        "records": records,
        "groups": groups,
        "cat_badges": CAT_BADGE,
    }
    n_done = len(completed_models) + (3 if has_d27_hw else 2)
    pending_names = [m[1] for m in ALL_TARGET_MODELS if m[0] not in completed_models]
    if not has_d27_hw:
        pending_names.append("Decider-v1.3 H100 cost")
    pend_note = f" · Hatched gray columns = queued on MareNostrum 5 ({', '.join(pending_names)})" if pending_names else " · All 10/10 jobs complete!"
    subtitle = (
        f"18 datasets (N = 1,735 total · 612 isolated B=1) · {n_done}/10 MareNostrum 5 H100 jobs completed{pend_note}. "
        f"Zero fixed classification rules — pure raw predictor features & hardware measurements on the same row."
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Unified Multi-Model H100 Dataset Master Table (All 10 Jobs)</title>
<style>
  :root {{
    --bg: #ffffff;
    --fg: #0f172a;
    --muted: #475569;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 14px 16px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--fg);
    font-size: 12px;
    line-height: 1.35;
  }}
  .header {{ margin-bottom: 10px; }}
  h1 {{ margin: 0 0 4px 0; font-size: 16px; font-weight: 700; color: #0f172a; }}
  .subtitle {{ color: var(--muted); font-size: 11.5px; margin-bottom: 10px; }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 10px;
    padding: 8px 10px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
  }}
  .ctrl-group {{ display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }}
  .ctrl-label {{ font-weight: 600; font-size: 11px; color: #334155; margin-right: 2px; }}
  .seg-btn {{
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    padding: 3px 9px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }}
  .seg-btn.active {{ background: #0f172a; color: #ffffff; border-color: #0f172a; }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    border: 1.5px solid transparent;
    transition: opacity 0.12s;
    user-select: none;
  }}
  .pill.off {{ opacity: 0.38; filter: grayscale(40%); }}
  .swatch {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .swatch-pend {{
    width: 11px; height: 11px; border-radius: 3px; display: inline-block;
    border: 1px dashed #64748b;
    background: repeating-linear-gradient(-45deg, #f1f5f9, #f1f5f9 3px, #cbd5e1 3px, #cbd5e1 6px);
  }}
  .search-input {{
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 11px;
    width: 150px;
  }}
  .table-wrap {{
    width: 100%;
    max-height: 75vh;
    overflow: auto;
    border: 1px solid #94a3b8;
    border-radius: 8px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
  }}
  table {{
    border-collapse: separate;
    border-spacing: 0;
    width: max-content;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    padding: 5px 7px;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    white-space: nowrap;
  }}
  thead tr.grp-row th {{
    position: sticky;
    top: 0;
    z-index: 5;
    font-size: 11px;
    font-weight: 700;
    text-align: center;
    letter-spacing: 0.01em;
    padding: 6px 8px;
    border-bottom: 1px solid rgba(255,255,255,0.25);
  }}
  thead tr.col-row th {{
    position: sticky;
    top: 27px;
    z-index: 4;
    font-size: 10.5px;
    font-weight: 700;
    color: #0f172a;
    text-align: right;
    cursor: pointer;
    border-bottom: 2px solid #94a3b8;
  }}
  thead tr.col-row th.left-align {{ text-align: left; }}
  thead tr.col-row th:hover {{ filter: brightness(0.95); }}
  thead tr.col-row th.pend-th {{
    background: #e2e8f0 !important;
    color: #475569;
    font-style: italic;
    border-left: 1.5px dashed #94a3b8;
    border-right: 1.5px dashed #94a3b8;
    text-align: center;
  }}
  .pend-tag {{
    display: inline-block;
    margin-left: 4px;
    padding: 0 4px;
    border-radius: 3px;
    font-size: 9px;
    font-style: normal;
    font-weight: 700;
    background: #cbd5e1;
    color: #334155;
    vertical-align: middle;
  }}
  td.pend-cell {{
    background: repeating-linear-gradient(-45deg, #f8fafc, #f8fafc 5px, #eef2f6 5px, #eef2f6 10px) !important;
    color: #94a3b8;
    font-style: italic;
    text-align: center;
    border-left: 1.5px dashed #cbd5e1;
    border-right: 1.5px dashed #cbd5e1;
  }}
  tfoot td.pend-cell {{
    background: #e2e8f0 !important;
    color: #475569;
    font-size: 10px;
  }}
  .sort-ind {{ font-size: 9px; margin-left: 3px; color: #334155; }}
  td {{ text-align: right; font-size: 11.5px; }}
  td.left-align {{ text-align: left; }}
  td.ds-cell {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-weight: 700;
    color: #0f172a;
  }}
  .sticky-1 {{ position: sticky; left: 0; z-index: 3; min-width: 134px; max-width: 134px; }}
  .sticky-2 {{
    position: sticky; left: 134px; z-index: 3; min-width: 82px; max-width: 82px;
    border-right: 2px solid #64748b !important;
  }}
  thead tr.grp-row th.sticky-grp {{ left: 0; z-index: 7; }}
  thead tr.col-row th.sticky-1, thead tr.col-row th.sticky-2 {{ z-index: 6; }}
  .grp-start {{ border-left: 2.5px solid #64748b !important; }}
  tbody tr:hover td {{ filter: brightness(0.94); }}
  tfoot td {{
    position: sticky; bottom: 0; z-index: 4; font-weight: 700;
    border-top: 2px solid #64748b; border-bottom: none;
  }}
  tfoot td.sticky-1, tfoot td.sticky-2 {{ z-index: 6; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700; }}
  .hi-val {{ font-weight: 700; }}
  .hint {{ margin-top: 7px; color: #64748b; font-size: 11px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
</style>
</head>
<body>
  <div class="header">
    <h1>Unified Multi-Model H100 Dataset Master Table (All Predictors + All 7 Dense LLMs)</h1>
    <div class="subtitle">{html.escape(subtitle)}</div>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <span class="ctrl-label">Statistic:</span>
      <button class="seg-btn active" data-stat="mean">Mean</button>
      <button class="seg-btn" data-stat="med">Median</button>
      <button class="seg-btn" data-stat="both">Mean / Med</button>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Filter:</span>
      <input id="searchBox" class="search-input" type="text" placeholder="Dataset or group..." />
    </div>
    <div class="ctrl-group">
      <button id="togglePending" class="pill" style="background:#f1f5f9;color:#334155;border-color:#64748b;">
        <span class="swatch-pend"></span>Show Queued Placeholders
      </button>
    </div>
    <div class="ctrl-group" id="groupPills">
      <span class="ctrl-label">Column Groups:</span>
    </div>
  </div>

  <div class="table-wrap">
    <table id="masterTable">
      <thead id="thead"></thead>
      <tbody id="tbody"></tbody>
      <tfoot id="tfoot"></tfoot>
    </table>
  </div>

  <div class="hint">
    <span><span class="swatch-pend"></span> Hatched gray columns mark data still queued on MareNostrum 5 (<code>Decider-v1.3</code> H100 cost, <code>Qwen3.5-27B</code>, <code>Qwen2.5-72B</code>).</span>
    <span>Scroll horizontally — <strong>Dataset</strong> and <strong>Group</strong> stay pinned. Click any header to sort.</span>
  </div>

<script>
const DATA = {json.dumps(payload)};
let statMode = "mean";
let showPending = true;
let sortKey = null;
let sortDir = 1;
let filterText = "";
const visibleGroups = {{}};
DATA.groups.forEach(g => {{ visibleGroups[g.id] = g.default_on; }});

function fmtNum(val, type) {{
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  if (type === "str" || type === "badge") return String(val);
  const n = Number(val);
  if (type === "int" || type === "num0" || type === "num_0f") return Math.round(n).toLocaleString("en-US");
  if (type === "num1" || type === "num_1f") return n.toFixed(1);
  if (type === "num2" || type === "prob" || type === "num_2f") return n.toFixed(2);
  if (type === "num_3f") return n.toFixed(3);
  return String(n);
}}

function formatCell(rec, col) {{
  if (col.pending) return "—";
  if (col.type === "str") return rec[col.mean];
  if (col.type === "badge") {{
    const g = rec[col.mean];
    const [bg, fg] = DATA.cat_badges[g] || ["#e2e8f0", "#334155"];
    return `<span class="badge" style="background:${{bg}};color:${{fg}}">${{g}}</span>`;
  }}
  if (statMode === "both" && col.mean !== col.med) {{
    return `${{fmtNum(rec[col.mean], col.type)}} / ${{fmtNum(rec[col.med], col.type)}}`;
  }}
  const key = statMode === "med" ? col.med : col.mean;
  return fmtNum(rec[key], col.type);
}}

function getSortVal(rec, col) {{
  const key = statMode === "med" ? col.med : col.mean;
  return rec[key];
}}

function renderPills() {{
  const box = document.getElementById("groupPills");
  box.innerHTML = '<span class="ctrl-label">Column Groups:</span>';
  DATA.groups.forEach(g => {{
    if (g.id === "dataset") return;
    const btn = document.createElement("button");
    btn.className = "pill" + (visibleGroups[g.id] ? "" : " off");
    btn.style.background = g.sub_bg;
    btn.style.color = "#0f172a";
    btn.style.borderColor = g.hdr_bg;
    const shortTitle = g.id === "model_free" ? "Model-Free (6d)"
      : g.id === "deberta_comp" ? "DeBERTa Comp + H100"
      : g.id === "deberta_tasks" ? "DeBERTa 12 Tasks"
      : g.id === "decider_4b" ? "Decider-Flash (4B)"
      : g.id === "decider_27b" ? "Decider-v1.3 (27B)"
      : g.id === "llm_b1" ? "LLMs B=1 (J)"
      : g.id === "llm_b32" ? "LLMs B=32 (J & W)"
      : "+ Expanded LLM Details";
    btn.innerHTML = `<span class="swatch" style="background:${{g.hdr_bg}}"></span>${{shortTitle}}`;
    btn.onclick = () => {{
      visibleGroups[g.id] = !visibleGroups[g.id];
      renderPills();
      renderTable();
    }};
    box.appendChild(btn);
  }});
}}

function renderTable() {{
  const activeGroups = DATA.groups
    .filter(g => visibleGroups[g.id])
    .map(g => ({{ ...g, activeCols: g.cols.filter(c => showPending || !c.pending) }}))
    .filter(g => g.activeCols.length > 0);

  const thead = document.getElementById("thead");
  const tbody = document.getElementById("tbody");
  const tfoot = document.getElementById("tfoot");

  let tr1 = '<tr class="grp-row">';
  activeGroups.forEach((g, gi) => {{
    if (g.id === "dataset") {{
      tr1 += `<th colspan="2" class="sticky-grp" style="background:${{g.hdr_bg}};color:${{g.hdr_fg}};border-right:2px solid #64748b">Dataset</th>`;
      tr1 += `<th colspan="${{g.activeCols.length - 2}}" style="background:${{g.hdr_bg}};color:${{g.hdr_fg}}">Prompt Size</th>`;
    }} else {{
      const cls = gi > 0 ? "grp-start" : "";
      tr1 += `<th colspan="${{g.activeCols.length}}" class="${{cls}}" style="background:${{g.hdr_bg}};color:${{g.hdr_fg}}">${{g.title}}</th>`;
    }}
  }});
  tr1 += "</tr>";

  let tr2 = '<tr class="col-row">';
  const flatCols = [];
  activeGroups.forEach((g, gi) => {{
    g.activeCols.forEach((col, ci) => {{
      const isStart = ci === 0 && gi > 0;
      const colUid = g.id + "::" + col.label;
      flatCols.push({{ g, col, isStart, colUid }});
      const clsList = [];
      if (isStart) clsList.push("grp-start");
      if (col.sticky === 1) clsList.push("sticky-1");
      if (col.sticky === 2) clsList.push("sticky-2");
      if (col.type === "str" || col.type === "badge") clsList.push("left-align");
      if (col.pending) clsList.push("pend-th");
      const ind = (!col.pending && sortKey === colUid) ? (sortDir === 1 ? "▲" : "▼") : "";
      const tag = col.pending ? `<span class="pend-tag" title="Slurm job ${{col.job || ''}}">queued</span>` : "";
      tr2 += `<th data-uid="${{colUid}}" class="${{clsList.join(" ")}}" style="background:${{g.sub_bg}}">${{col.label}}${{tag}}<span class="sort-ind">${{ind}}</span></th>`;
    }});
  }});
  tr2 += "</tr>";
  thead.innerHTML = tr1 + tr2;

  thead.querySelectorAll("tr.col-row th:not(.pend-th)").forEach(th => {{
    th.onclick = () => {{
      const uid = th.getAttribute("data-uid");
      if (sortKey === uid) sortDir *= -1;
      else {{ sortKey = uid; sortDir = uid.startsWith("dataset::") ? 1 : -1; }}
      renderTable();
    }};
  }});

  let rows = DATA.records.filter(r => {{
    if (!filterText) return true;
    const q = filterText.toLowerCase();
    return r.dataset.toLowerCase().includes(q) || r.group.toLowerCase().includes(q);
  }});
  if (sortKey) {{
    const target = flatCols.find(x => x.colUid === sortKey && !x.col.pending);
    if (target) {{
      rows = [...rows].sort((a, b) => {{
        const va = getSortVal(a, target.col);
        const vb = getSortVal(b, target.col);
        if (typeof va === "string") return va.localeCompare(vb) * sortDir;
        return (Number(va) - Number(vb)) * sortDir;
      }});
    }}
  }}

  let bodyHtml = "";
  rows.forEach(rec => {{
    bodyHtml += "<tr>";
    flatCols.forEach(({{ g, col, isStart }}) => {{
      const cls = [];
      if (isStart) cls.push("grp-start");
      if (col.sticky === 1) cls.push("sticky-1 ds-cell left-align");
      if (col.sticky === 2) cls.push("sticky-2 left-align");
      if (col.pending) {{
        cls.push("pend-cell");
        bodyHtml += `<td class="${{cls.join(" ")}}" title="Queued on MareNostrum 5 (job ${{col.job || ''}})">—</td>`;
      }} else {{
        const rawKey = statMode === "med" ? col.med : col.mean;
        const rawVal = Number(rec[rawKey]);
        if (col.type === "prob" && rawVal >= 0.50) cls.push("hi-val");
        bodyHtml += `<td class="${{cls.join(" ")}}" style="background:${{g.cell_bg}}">${{formatCell(rec, col)}}</td>`;
      }}
    }});
    bodyHtml += "</tr>";
  }});
  tbody.innerHTML = bodyHtml;

  let footHtml = "<tr>";
  flatCols.forEach(({{ g, col, isStart }}, idx) => {{
    const cls = [];
    if (isStart) cls.push("grp-start");
    if (col.sticky === 1) cls.push("sticky-1 left-align");
    if (col.sticky === 2) cls.push("sticky-2 left-align");
    if (col.pending) {{
      cls.push("pend-cell");
      footHtml += `<td class="${{cls.join(" ")}}">queued</td>`;
      return;
    }}
    let content = "";
    if (idx === 0) content = `AVERAGE (${{rows.length}} ds)`;
    else if (idx === 1) content = "All";
    else if (col.label === "N" || col.label === "N (B=1)") {{
      content = rows.reduce((s, r) => s + Number(r[col.mean]), 0).toLocaleString("en-US");
    }} else if (col.type !== "str" && col.type !== "badge" && rows.length > 0) {{
      const validM = rows.map(r => r[col.mean]).filter(v => v !== null && v !== undefined).map(Number);
      const validD = rows.map(r => r[col.med]).filter(v => v !== null && v !== undefined).map(Number);
      const mMean = validM.reduce((a, b) => a + b, 0) / validM.length;
      const mMed = validD.reduce((a, b) => a + b, 0) / validD.length;
      if (statMode === "both" && col.mean !== col.med) {{
        content = `${{fmtNum(mMean, col.type)}} / ${{fmtNum(mMed, col.type)}}`;
      }} else {{
        content = fmtNum(statMode === "med" ? mMed : mMean, col.type);
      }}
    }}
    footHtml += `<td class="${{cls.join(" ")}}" style="background:${{g.sub_bg}}">${{content}}</td>`;
  }});
  footHtml += "</tr>";
  tfoot.innerHTML = footHtml;
}}

document.querySelectorAll(".seg-btn").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll(".seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    statMode = btn.getAttribute("data-stat");
    renderTable();
  }};
}});

document.getElementById("togglePending").onclick = e => {{
  showPending = !showPending;
  e.currentTarget.classList.toggle("off", !showPending);
  renderTable();
}};

document.getElementById("searchBox").addEventListener("input", e => {{
  filterText = e.target.value.trim();
  renderTable();
}});

renderPills();
renderTable();
</script>
</body>
</html>
"""
    path.write_text(html_doc, encoding="utf-8")


def write_markdown(records: list[dict[str, Any]], completed_models: set[str], has_d27_hw: bool, path: Path) -> None:
    """Write an updated compact markdown reference including pending placeholder columns."""
    md = [
        "# Unified Multi-Model H100 Dataset Master Table (All 10 Jobs: Predictors + 7 Dense LLMs)",
        "",
        "> **Color-coded interactive single table (with hatched gray queued placeholders):** [`dataset-master-table.html`](dataset-master-table.html)  ",
        "> **Color-coded Excel workbook (Mean & Median sheets, frozen panes, gray queued placeholders):** [`dataset-master-table.xlsx`](dataset-master-table.xlsx)  ",
        "> **Complete raw spreadsheet CSV (`18 rows × all columns`, blank cells for queued jobs):** [`dataset_master_table.csv`](dataset_master_table.csv)",
        "",
        "### Color-Coded Column Bands Included on Every Row",
        "- **Slate (`#334155`):** Dataset, Group, $N$, $N_{B=1}$, Prompt Chars",
        "- **Teal (`#0e7490`):** Model-Free Prompt Geometry (`Words`, `Lines`, `Ch/Word`, `NL/Word`, `Entropy`, `Zlib`)",
        "- **Emerald / Green (`#047857` / `#15803d`):** NVIDIA DeBERTa-v3 (0.18B) — 6 Complexity Heads + All 12 Task Probabilities + H100 Cost (`B=1 ms`, `B=1 J`, `B=32 J`)",
        "- **Blue (`#1d4ed8`):** Perplexity Decider-Flash (4.0B) — All 7 Raw Axes + `Pred Tok` + H100 Cost (`B=1 ms`, `B=1 J`, `B=16 J`)",
        "- **Violet (`#6d28d9`):** Perplexity Decider-v1.3 (27.0B) — All 7 Raw Axes + `Pred Tok` + H100 Cost *(hatched gray placeholder until job `49550618` completes)*",
        f"- **Amber (`#b45309`):** Target LLMs Isolated `B = 1` Energy (J/req) across all 7 models (`{len(completed_models)}/7` filled, `{7 - len(completed_models)}` queued placeholders)",
        f"- **Rose (`#be123c`):** Target LLMs Batched `B = 32` Energy (J/req) across all 7 models + Actual Out Tok + Peak Power W",
        "- **Hatched Gray:** Queued MareNostrum 5 columns (`Decider-v1.3` H100 cost `49550618`, `Qwen3.5-27B` `49545412`, `Qwen2.5-72B` `49545413`) — left blank in CSV/XLSX and shaded `—` in HTML.",
        "",
        "### Quick Plain-Text Snapshot (All Predictors + All 7 Target LLMs on One Row)",
        "",
        "| Dataset | Group | Chars | MF Entr | DeBERTa Top / Reas / B32 J | Decider-4B Code / Math / LongCtx / Tok / B1 J | Decider-27B Code / Math / LongCtx / Tok / B1 J | Out Tok (Avg) | Peak W | "
        + " | ".join(f"{m[1]} B1 Med / B32 J" for m in ALL_TARGET_MODELS)
        + " |",
        "|---|---|---:|---:|---|---|---|---:|---:|" + "---:|" * len(ALL_TARGET_MODELS),
    ]
    for r in records:
        top_t = max(
            ((lbl, r[f"deb_task_{tk.lower().replace(' ', '_')}_mean"]) for tk, lbl in DEB_TASKS),
            key=lambda kv: kv[1],
        )
        d27_hw = f"{r['prof_dec27_b1_j_med']:.0f}J" if has_d27_hw and r["prof_dec27_b1_j_med"] is not None else "*queued*"
        m_cells = " | ".join(
            (f"{r[f'{slug}_b1_j_med']:.0f} / {r[f'{slug}_b32_j']:.1f}" if mlabel in completed_models else "*queued*")
            for mlabel, _, slug, _, _ in ALL_TARGET_MODELS
        )
        md.append(
            f"| `{r['dataset']}` | {r['group']} | {r['prompt_chars_mean']:.0f} | {r['mf_shannon_byte_entropy_mean']:.2f} | "
            f"{top_t[0]} {top_t[1]:.2f} / {r['deb_comp_reasoning_mean']:.2f} / {r['prof_deb_batched_j']:.2f}J | "
            f"{r['dec4b_executable_formal_output_mean']:.2f} / {r['dec4b_quantitative_calculation_mean']:.2f} / {r['dec4b_long_context_dependency_mean']:.2f} / {r['dec4b_pred_tok_mean']:.0f}t / {r['prof_dec4b_b1_j_med']:.0f}J | "
            f"{r['dec27_executable_formal_output_mean']:.2f} / {r['dec27_quantitative_calculation_mean']:.2f} / {r['dec27_long_context_dependency_mean']:.2f} / {r['dec27_pred_tok_mean']:.0f}t / {d27_hw} | "
            f"{r['llm_avg_out_tok']:.0f} | {r['llm_max_peak_w']:.0f}W | {m_cells} |"
        )
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    records, completed_models, has_d27_hw = build_data()
    groups = define_column_groups(completed_models, has_d27_hw)
    total_cols = sum(len(g["cols"]) for g in groups)
    default_cols = sum(len(g["cols"]) for g in groups if g["default_on"])
    pend_default = sum(1 for g in groups if g["default_on"] for c in g["cols"] if c.get("pending"))

    write_csv(records, ART_DIR / "dataset_master_table.csv")
    write_xlsx(records, groups, ART_DIR / "dataset-master-table.xlsx")
    write_html(records, groups, completed_models, has_d27_hw, ART_DIR / "dataset-master-table.html")
    write_markdown(records, completed_models, has_d27_hw, ART_DIR / "dataset-master-table.md")

    print(f"Built full 10-job master tables ({len(records)} datasets, {len(completed_models)}/7 LLMs done, d27_hw={has_d27_hw}):")
    print(f"  - HTML: {ART_DIR / 'dataset-master-table.html'} ({default_cols} default cols incl. {pend_default} queued placeholders, {total_cols} total cols)")
    print(f"  - XLSX: {ART_DIR / 'dataset-master-table.xlsx'} (2 sheets: Master Mean & Master Median, {total_cols} cols, frozen C3)")
    print(f"  - CSV:  {ART_DIR / 'dataset_master_table.csv'} ({len(records)} rows x {len(records[0])} cols)")
    print(f"  - MD:   {ART_DIR / 'dataset-master-table.md'}")


if __name__ == "__main__":
    main()
