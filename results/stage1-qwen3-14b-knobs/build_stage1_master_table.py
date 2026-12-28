#!/usr/bin/env python3
"""Build color-coded interactive HTML and native Excel (.xlsx) master tables for
Stage 1 (Qwen3-14B on 1x H100 64 GB, 1,128 measured rows x 134 columns).

Reuses the exact color-coded column-band design language from
multi-model-bsc-benchmark/dataset-master-table.html so predictor feature bands
(Model-Free = Teal, DeBERTa = Emerald/Green, Decider-Flash 4B = Blue) match the
previous master table while adding distinct color bands for Stage 1's vLLM/compiler
knobs (Indigo), H100 energy/power (Amber), throughput/latency/warmup (Rose), and
Layer 1/2 accuracy & BF16 drift (Purple).

Outputs (in artifacts/stage1-qwen3-14b-knobs/):
  - stage1-master-table.html  (interactive, self-contained, color-coded explorer)
  - stage1-master-table.xlsx  (native color-coded OOXML workbook, 3 sheets, frozen panes)
"""

from __future__ import annotations

import csv
import html
import json
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

ART_DIR = Path(__file__).resolve().parent
MASTER_CSV = ART_DIR / "stage1_master_table.csv"

CAT_BADGE: dict[str, tuple[str, str]] = {
    "Short QA": ("#dbeafe", "#1e40af"),
    "Math": ("#fef3c7", "#92400e"),
    "Code": ("#dcfce7", "#166534"),
    "Long Ctx": ("#fce7f3", "#9d174d"),
    "Chat/Summ": ("#ede9fe", "#5b21b6"),
    "Shared Prefix": ("#cffafe", "#155e75"),
}

SPLIT_BADGE: dict[str, tuple[str, str]] = {
    "train_lodo": ("#e0f2fe", "#075985"),
    "blind_holdout": ("#ffedd5", "#9a3412"),
}

MF_KEYS = [
    ("n_words", "Words", "num0"),
    ("n_lines", "Lines", "num1"),
    ("chars_per_word", "Ch/Word", "num2"),
    ("newline_per_word", "NL/Word", "num3"),
    ("shannon_byte_entropy", "Entropy", "num2"),
    ("zlib_compression_ratio", "Zlib", "num2"),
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
    ("open_qa", "Open QA"),
    ("closed_qa", "Closed QA"),
    ("code_generation", "Code Gen"),
    ("summarization", "Summ"),
    ("text_generation", "Text Gen"),
    ("rewrite", "Rewrite"),
    ("chatbot", "Chatbot"),
    ("brainstorming", "Brainst"),
    ("extraction", "Extract"),
    ("classification", "Classif"),
    ("other", "Other"),
    ("unknown", "Unk"),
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

INT_FIELDS = {
    "rep_id", "tp_size", "compilation_mode", "max_num_seqs", "block_size",
    "n_total", "n_prompts", "q14_num_length_capped", "q14_n_scored",
}
STR_FIELDS = {
    "run_stage", "config_id", "eval_split", "config_role", "dataset", "group",
    "true_category", "model", "attention_backend", "cudagraph_mode",
    "quantization", "kv_cache_dtype", "chunked_prefill_budget",
    "speculative_method", "gpu_freq_mhz", "status", "error_msg",
    "q14_energy_source", "q14_task_metric_name",
}
BOOL_FIELDS = {"enable_prefix_caching"}


def col_letter(idx_1based: int) -> str:
    s = ""
    n = idx_1based
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def parse_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(csv_path, encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            rec: dict[str, Any] = {}
            for k, v in raw.items():
                if v in ("", "None", None):
                    rec[k] = None
                elif k in BOOL_FIELDS:
                    rec[k] = "True" if str(v).strip().lower() in ("true", "1", "yes") else "False"
                elif k in INT_FIELDS:
                    rec[k] = int(float(v))
                elif k in STR_FIELDS:
                    rec[k] = str(v)
                else:
                    rec[k] = round(float(v), 5)
            records.append(rec)

    # Tag per-dataset minimum energy row among rep_id==1 for quick "Best per Dataset" filter
    best_by_ds: dict[str, tuple[float, int]] = {}
    for idx, r in enumerate(records):
        if r["rep_id"] == 1 and r.get("q14_mj_per_out_tok") is not None:
            ds = r["dataset"]
            val = float(r["q14_mj_per_out_tok"])
            if ds not in best_by_ds or val < best_by_ds[ds][0]:
                best_by_ds[ds] = (val, idx)
    best_indices = {idx for _, idx in best_by_ds.values()}

    # Identify configs that have stability replicates (rep_id > 1)
    stab_cfgs = {r["config_id"] for r in records if r["rep_id"] > 1}
    for idx, r in enumerate(records):
        r["is_ds_best"] = idx in best_indices
        r["has_stab_reps"] = (r["eval_split"] == "train_lodo") and (r["config_id"] in stab_cfgs)

    # Order cleanly: train_lodo rep=1 first, then blind_holdout rep=1, then stability rep=2,3
    split_rank = {"train_lodo": 0, "blind_holdout": 1}
    records.sort(key=lambda r: (0 if r["rep_id"] == 1 else 1, split_rank.get(r["eval_split"], 9), r["dataset"], r["config_id"], r["rep_id"]))
    return records


def define_column_groups() -> list[dict[str, Any]]:
    return [
        {
            "id": "identity",
            "pill": "Identity & Split",
            "title": "Experiment Identity, Split & Dataset",
            "hdr_bg": "#334155",
            "hdr_fg": "#ffffff",
            "sub_bg": "#e2e8f0",
            "cell_bg": "#f8fafc",
            "xlsx_hdr": "334155",
            "xlsx_sub": "E2E8F0",
            "xlsx_cell": "F8FAFC",
            "default_on": True,
            "pinned": True,
            "cols": [
                {"label": "Config ID", "type": "mono", "mean": "config_id", "med": "config_id", "sticky": 1},
                {"label": "Dataset", "type": "mono", "mean": "dataset", "med": "dataset", "sticky": 2},
                {"label": "Split", "type": "split_badge", "mean": "eval_split", "med": "eval_split"},
                {"label": "Group", "type": "cat_badge", "mean": "group", "med": "group"},
                {"label": "Rep", "type": "int", "mean": "rep_id", "med": "rep_id"},
                {"label": "DOE Role", "type": "str", "mean": "config_role", "med": "config_role"},
                {"label": "N", "type": "int", "mean": "n_prompts", "med": "n_prompts"},
                {"label": "Prompt Chars", "type": "num0", "mean": "prompt_chars_mean", "med": "prompt_chars_med"},
            ],
        },
        {
            "id": "knobs",
            "pill": "vLLM & Compiler Knobs (11)",
            "title": "Stage 1 Control Knobs — vLLM, Compiler & Scheduler (Qwen3-14B, 1× H100)",
            "hdr_bg": "#4338ca",
            "hdr_fg": "#ffffff",
            "sub_bg": "#e0e7ff",
            "cell_bg": "#eef2ff",
            "xlsx_hdr": "4338CA",
            "xlsx_sub": "E0E7FF",
            "xlsx_cell": "EEF2FF",
            "default_on": True,
            "cols": [
                {"label": "Attention", "type": "str", "mean": "attention_backend", "med": "attention_backend"},
                {"label": "Comp", "type": "int", "mean": "compilation_mode", "med": "compilation_mode"},
                {"label": "CUDA Graph", "type": "str", "mean": "cudagraph_mode", "med": "cudagraph_mode"},
                {"label": "Quant", "type": "chip", "mean": "quantization", "med": "quantization"},
                {"label": "KV Dtype", "type": "chip", "mean": "kv_cache_dtype", "med": "kv_cache_dtype"},
                {"label": "Prefix Cache", "type": "bool", "mean": "enable_prefix_caching", "med": "enable_prefix_caching"},
                {"label": "Chunk", "type": "str", "mean": "chunked_prefill_budget", "med": "chunked_prefill_budget"},
                {"label": "Max Seqs (B)", "type": "int", "mean": "max_num_seqs", "med": "max_num_seqs"},
                {"label": "Block", "type": "int", "mean": "block_size", "med": "block_size"},
                {"label": "GPU Util", "type": "num2", "mean": "gpu_memory_utilization", "med": "gpu_memory_utilization"},
                {"label": "Spec Decode", "type": "chip", "mean": "speculative_method", "med": "speculative_method"},
            ],
        },
        {
            "id": "energy",
            "pill": "H100 Energy & Power",
            "title": "H100 NVML Energy, Power & VRAM Telemetry",
            "hdr_bg": "#b45309",
            "hdr_fg": "#ffffff",
            "sub_bg": "#fef3c7",
            "cell_bg": "#fffbeb",
            "xlsx_hdr": "B45309",
            "xlsx_sub": "FEF3C7",
            "xlsx_cell": "FFFBEB",
            "default_on": True,
            "cols": [
                {"label": "mJ / Out Tok", "type": "num1", "mean": "q14_mj_per_out_tok", "med": "q14_mj_per_out_tok", "bold": True},
                {"label": "mJ / Tot Tok", "type": "num1", "mean": "q14_mj_per_total_tok", "med": "q14_mj_per_total_tok"},
                {"label": "J / Req", "type": "num1", "mean": "q14_j_per_req", "med": "q14_j_per_req"},
                {"label": "Total GPU J", "type": "num0", "mean": "q14_gpu_energy_j", "med": "q14_gpu_energy_j"},
                {"label": "Avg W", "type": "num1", "mean": "q14_avg_pwr_w", "med": "q14_avg_pwr_w"},
                {"label": "Peak W", "type": "num0", "mean": "q14_peak_pwr_w", "med": "q14_peak_pwr_w"},
                {"label": "Peak VRAM MB", "type": "num0", "mean": "q14_peak_mem_mb", "med": "q14_peak_mem_mb"},
                {"label": "GPU Util %", "type": "num1", "mean": "q14_avg_util_pct", "med": "q14_avg_util_pct"},
            ],
        },
        {
            "id": "perf",
            "pill": "Throughput, Latency & Warmup",
            "title": "Throughput, Serving Latency (TTFT / TPOT / E2E) & Compile Warmup",
            "hdr_bg": "#be123c",
            "hdr_fg": "#ffffff",
            "sub_bg": "#ffe4e6",
            "cell_bg": "#fff1f2",
            "xlsx_hdr": "BE123C",
            "xlsx_sub": "FFE4E6",
            "xlsx_cell": "FFF1F2",
            "default_on": True,
            "cols": [
                {"label": "Out tok/s", "type": "num0", "mean": "q14_out_tok_s", "med": "q14_out_tok_s", "bold": True},
                {"label": "Tot tok/s", "type": "num0", "mean": "q14_total_tok_s", "med": "q14_total_tok_s"},
                {"label": "TTFT p50 ms", "type": "num1", "mean": "q14_ttft_p50_ms", "med": "q14_ttft_p50_ms"},
                {"label": "TTFT p95 ms", "type": "num1", "mean": "q14_ttft_p95_ms", "med": "q14_ttft_p95_ms"},
                {"label": "TPOT p50 ms", "type": "num2", "mean": "q14_tpot_p50_ms", "med": "q14_tpot_p50_ms"},
                {"label": "TPOT p95 ms", "type": "num2", "mean": "q14_tpot_p95_ms", "med": "q14_tpot_p95_ms"},
                {"label": "E2E p50 s", "type": "num2", "mean": "q14_e2e_p50_s", "med": "q14_e2e_p50_s"},
                {"label": "E2E p95 s", "type": "num2", "mean": "q14_e2e_p95_s", "med": "q14_e2e_p95_s"},
                {"label": "Dur s", "type": "num1", "mean": "q14_dur_s", "med": "q14_dur_s"},
                {"label": "In Tok", "type": "num0", "mean": "q14_in_tok_mean", "med": "q14_in_tok_mean"},
                {"label": "Out Tok", "type": "num1", "mean": "q14_out_tok_mean", "med": "q14_out_tok_mean"},
                {"label": "Capped", "type": "int", "mean": "q14_num_length_capped", "med": "q14_num_length_capped"},
                {"label": "Warmup s", "type": "num1", "mean": "compile_warmup_s", "med": "compile_warmup_s"},
                {"label": "Warmup J", "type": "num0", "mean": "compile_warmup_j", "med": "compile_warmup_j"},
            ],
        },
        {
            "id": "accuracy",
            "pill": "Accuracy & BF16 Drift",
            "title": "Layer 1 Task Accuracy & Layer 2 BF16 Drift",
            "hdr_bg": "#7e22ce",
            "hdr_fg": "#ffffff",
            "sub_bg": "#f3e8ff",
            "cell_bg": "#faf5ff",
            "xlsx_hdr": "7E22CE",
            "xlsx_sub": "F3E8FF",
            "xlsx_cell": "FAF5FF",
            "default_on": True,
            "cols": [
                {"label": "Metric", "type": "str", "mean": "q14_task_metric_name", "med": "q14_task_metric_name"},
                {"label": "Task Acc", "type": "num3", "mean": "q14_task_accuracy", "med": "q14_task_accuracy", "bold": True},
                {"label": "ΔAcc vs BF16", "type": "delta", "mean": "q14_acc_delta_vs_bf16", "med": "q14_acc_delta_vs_bf16"},
                {"label": "Match % BF16", "type": "num1", "mean": "q14_output_match_vs_bf16_pct", "med": "q14_output_match_vs_bf16_pct"},
                {"label": "ROUGE-L BF16", "type": "num3", "mean": "q14_rougeL_vs_bf16", "med": "q14_rougeL_vs_bf16"},
            ],
        },
        {
            "id": "model_free",
            "pill": "Model-Free (6d)",
            "title": "Model-Free Prompt Features (6d · Reused / Profiled)",
            "hdr_bg": "#0e7490",
            "hdr_fg": "#ffffff",
            "sub_bg": "#cffafe",
            "cell_bg": "#ecfeff",
            "xlsx_hdr": "0E7490",
            "xlsx_sub": "CFFAFE",
            "xlsx_cell": "ECFEFF",
            "default_on": True,
            "cols": [
                {"label": lbl, "type": typ, "mean": f"mf_{k}_mean", "med": f"mf_{k}_med"}
                for k, lbl, typ in MF_KEYS
            ],
        },
        {
            "id": "deberta_comp",
            "pill": "DeBERTa Comp + H100",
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
                {"label": "Batch ms", "type": "num2", "mean": "prof_deb_batched_ms", "med": "prof_deb_batched_ms"},
                {"label": "Batch J", "type": "num2", "mean": "prof_deb_batched_j", "med": "prof_deb_batched_j"},
            ],
        },
        {
            "id": "deberta_tasks",
            "pill": "DeBERTa 12 Tasks",
            "title": "NVIDIA DeBERTa-v3 (0.18B) — 12 Task Probabilities",
            "hdr_bg": "#15803d",
            "hdr_fg": "#ffffff",
            "sub_bg": "#dcfce7",
            "cell_bg": "#f0fdf4",
            "xlsx_hdr": "15803D",
            "xlsx_sub": "DCFCE7",
            "xlsx_cell": "F0FDF4",
            "default_on": False,
            "cols": [
                {"label": lbl, "type": "prob", "mean": f"deb_task_{slug}_mean", "med": f"deb_task_{slug}_med"}
                for slug, lbl in DEB_TASKS
            ],
        },
        {
            "id": "decider_4b",
            "pill": "Decider-Flash (4B)",
            "title": "Perplexity Decider-Flash (4.0B) — 7 Raw Axes, Pred Tok & H100 Cost",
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
                {"label": "Batch ms", "type": "num1", "mean": "prof_dec4b_batched_ms", "med": "prof_dec4b_batched_ms"},
                {"label": "Batch J", "type": "num1", "mean": "prof_dec4b_batched_j", "med": "prof_dec4b_batched_j"},
            ],
        },
    ]


def write_xlsx(records: list[dict[str, Any]], groups: list[dict[str, Any]], path: Path) -> None:
    """Write a native, color-coded OOXML .xlsx workbook with 3 sheets and frozen panes."""
    fills = [
        '<fill><patternFill patternType="none"/></fill>',
        '<fill><patternFill patternType="gray125"/></fill>',
    ]
    fonts = [
        '<font><sz val="10"/><name val="Calibri"/><color rgb="FF0F172A"/></font>',       # 0 regular
        '<font><b/><sz val="10"/><name val="Calibri"/><color rgb="FFFFFFFF"/></font>',    # 1 white bold
        '<font><b/><sz val="10"/><name val="Calibri"/><color rgb="FF0F172A"/></font>',    # 2 dark bold
        '<font><b/><sz val="10"/><name val="Calibri"/><color rgb="FF166534"/></font>',    # 3 green bold
        '<font><b/><sz val="10"/><name val="Calibri"/><color rgb="FF991B1B"/></font>',    # 4 red bold
    ]
    borders = [
        '<border><left/><right/><top/><bottom/><diagonal/></border>',
        '<border><left style="thin"><color rgb="FFCBD5E1"/></left><right style="thin"><color rgb="FFCBD5E1"/></right><top style="thin"><color rgb="FFCBD5E1"/></top><bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>',
        '<border><left style="medium"><color rgb="FF64748B"/></left><right style="thin"><color rgb="FFCBD5E1"/></right><top style="thin"><color rgb="FFCBD5E1"/></top><bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>',
    ]
    numfmts = [
        (164, "0.00"),
        (165, "0.0"),
        (166, "#,##0"),
        (167, "0.000"),
        (168, "+0.000;-0.000;0.000"),
    ]
    cell_xfs = [
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>',
    ]
    style_map: dict[tuple[str, str, str, bool, int], int] = {}

    def add_fill(hex6: str) -> int:
        xml = f'<fill><patternFill patternType="solid"><fgColor rgb="FF{hex6}"/><bgColor indexed="64"/></patternFill></fill>'
        if xml not in fills:
            fills.append(xml)
        return fills.index(xml)

    def get_style(kind: str, hex6: str, fmt_key: str, left_thick: bool = False, font_override: int = -1) -> int:
        key = (kind, hex6, fmt_key, left_thick, font_override)
        if key in style_map:
            return style_map[key]
        fill_id = add_fill(hex6)
        b_id = 2 if left_thick else 1
        if kind == "hdr":
            xf = f'<xf numFmtId="0" fontId="1" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        elif kind == "sub":
            xf = f'<xf numFmtId="0" fontId="2" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        else:
            nf = {
                "int": 166, "num0": 166, "num1": 165, "num2": 164, "prob": 164, "num3": 167, "delta": 168,
            }.get(fmt_key, 0)
            is_text = fmt_key in ("str", "mono", "split_badge", "cat_badge", "chip", "bool")
            align = "left" if is_text else "right"
            font_id = font_override if font_override >= 0 else (2 if fmt_key == "mono" else 0)
            xf = f'<xf numFmtId="{nf}" fontId="{font_id}" fillId="{fill_id}" borderId="{b_id}" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyNumberFormat="1" applyAlignment="1"><alignment horizontal="{align}" vertical="center"/></xf>'
        cell_xfs.append(xf)
        idx = len(cell_xfs) - 1
        style_map[key] = idx
        return idx

    def make_sheet_xml(sheet_rows: list[dict[str, Any]], footer_label: str) -> str:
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
                flat_cols.append((g, col, is_group_start))
                lbl = col["label"]
                col_w = 19 if lbl == "Dataset" else (16 if lbl in ("Attention", "CUDA Graph", "DOE Role") else (13 if lbl in ("Config ID", "Split", "Group", "Metric", "mJ / Out Tok", "ΔAcc vs BF16") else 10.5))
                col_defs.append(f'<col min="{c_idx}" max="{c_idx}" width="{col_w}" customWidth="1"/>')
                s_hdr = get_style("hdr", g["xlsx_hdr"], "str", is_group_start)
                s_sub = get_style("sub", g["xlsx_sub"], "str", is_group_start)
                ref1 = f"{col_letter(c_idx)}1"
                ref2 = f"{col_letter(c_idx)}2"
                if ci == 0:
                    row1_cells.append(f'<c r="{ref1}" t="inlineStr" s="{s_hdr}"><is><t>{xml_escape(g["title"])}</t></is></c>')
                else:
                    row1_cells.append(f'<c r="{ref1}" s="{s_hdr}"/>')
                row2_cells.append(f'<c r="{ref2}" t="inlineStr" s="{s_sub}"><is><t>{xml_escape(lbl)}</t></is></c>')
                c_idx += 1
            end_c = c_idx - 1
            if end_c > start_c:
                merges.append(f'<mergeCell ref="{col_letter(start_c)}1:{col_letter(end_c)}1"/>')

        rows_xml = [
            f'<row r="1" ht="24" customHeight="1">{"".join(row1_cells)}</row>',
            f'<row r="2" ht="26" customHeight="1">{"".join(row2_cells)}</row>',
        ]

        text_types = {"str", "mono", "split_badge", "cat_badge", "chip", "bool"}
        for ri, rec in enumerate(sheet_rows, start=3):
            cells = []
            for ci_0, (g, col, is_start) in enumerate(flat_cols):
                ref = f"{col_letter(ci_0 + 1)}{ri}"
                val = rec.get(col["mean"])
                ctype = col["type"]
                if val is None:
                    s_id = get_style("cell", g["xlsx_cell"], "str", is_start)
                    cells.append(f'<c r="{ref}" s="{s_id}"/>')
                elif ctype in text_types:
                    s_id = get_style("cell", g["xlsx_cell"], ctype, is_start)
                    cells.append(f'<c r="{ref}" t="inlineStr" s="{s_id}"><is><t>{xml_escape(str(val))}</t></is></c>')
                else:
                    f_ov = -1
                    if col.get("bold"):
                        f_ov = 2
                    elif ctype == "delta":
                        fv = float(val)
                        if fv >= 0.005:
                            f_ov = 3
                        elif fv <= -0.02:
                            f_ov = 4
                    s_id = get_style("cell", g["xlsx_cell"], ctype, is_start, f_ov)
                    cells.append(f'<c r="{ref}" s="{s_id}"><v>{val}</v></c>')
            rows_xml.append(f'<row r="{ri}" ht="18" customHeight="1">{"".join(cells)}</row>')

        # Summary average row
        sum_r = len(sheet_rows) + 3
        sum_cells = []
        for ci_0, (g, col, is_start) in enumerate(flat_cols):
            ref = f"{col_letter(ci_0 + 1)}{sum_r}"
            ctype = col["type"]
            if ci_0 == 0:
                s_id = get_style("sub", g["xlsx_sub"], "str", is_start)
                sum_cells.append(f'<c r="{ref}" t="inlineStr" s="{s_id}"><is><t>{xml_escape(footer_label)}</t></is></c>')
            elif ci_0 == 1:
                s_id = get_style("sub", g["xlsx_sub"], "str", is_start)
                n_ds = len({r["dataset"] for r in sheet_rows})
                sum_cells.append(f'<c r="{ref}" t="inlineStr" s="{s_id}"><is><t>{n_ds} datasets</t></is></c>')
            elif ctype not in text_types and col["label"] not in ("Rep", "Comp", "Block"):
                vals = [float(r[col["mean"]]) for r in sheet_rows if r.get(col["mean"]) is not None]
                s_id = get_style("cell", g["xlsx_sub"], ctype, is_start, 2)
                if vals:
                    avg = sum(vals) / len(vals)
                    sum_cells.append(f'<c r="{ref}" s="{s_id}"><v>{round(avg, 4)}</v></c>')
                else:
                    sum_cells.append(f'<c r="{ref}" s="{s_id}"/>')
            else:
                s_id = get_style("sub", g["xlsx_sub"], "str", is_start)
                sum_cells.append(f'<c r="{ref}" s="{s_id}"/>')
        rows_xml.append(f'<row r="{sum_r}" ht="21" customHeight="1">{"".join(sum_cells)}</row>')

        last_col = col_letter(len(flat_cols))
        auto_filter = f'<autoFilter ref="A2:{last_col}{len(sheet_rows) + 2}"/>'
        merge_xml = f'<mergeCells count="{len(merges)}">{"".join(merges)}</mergeCells>' if merges else ""
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetViews><sheetView workbookViewId="0">'
            '<pane xSplit="2" ySplit="2" topLeftCell="C3" activePane="bottomRight" state="frozen"/>'
            '</sheetView></sheetViews>'
            '<sheetFormatPr defaultRowHeight="18"/>'
            f'<cols>{"".join(col_defs)}</cols>'
            f'<sheetData>{"".join(rows_xml)}</sheetData>'
            f'{auto_filter}'
            f'{merge_xml}'
            '</worksheet>'
        )

    primary_rows = [r for r in records if r["rep_id"] == 1]
    best_rows = sorted([r for r in records if r["is_ds_best"]], key=lambda r: (r["eval_split"], r["dataset"]))

    sheet1 = make_sheet_xml(records, f"MEAN ({len(records)} rows)")
    sheet2 = make_sheet_xml(primary_rows, f"MEAN ({len(primary_rows)} rep=1 rows)")
    sheet3 = make_sheet_xml(best_rows, f"MEAN ({len(best_rows)} best configs)")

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
        '<Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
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
        '<sheet name="Stage 1 All (1128)" sheetId="1" r:id="rId1"/>'
        '<sheet name="Primary rep=1 (984)" sheetId="2" r:id="rId2"/>'
        '<sheet name="Best per Dataset (14)" sheetId="3" r:id="rId3"/>'
        '</sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>'
        '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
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
        zf.writestr("xl/worksheets/sheet3.xml", sheet3)


def write_html(records: list[dict[str, Any]], groups: list[dict[str, Any]], path: Path) -> None:
    """Write a self-contained, color-coded interactive Stage 1 HTML master table."""
    datasets = sorted({r["dataset"] for r in records})

    # Factor out dataset-level predictor features (14 entries instead of repeating 1,128x)
    ds_feat_groups = {"model_free", "deberta_comp", "deberta_tasks", "decider_4b"}
    ds_feat_keys: set[str] = {"prompt_chars_mean", "prompt_chars_med"}
    row_keys: set[str] = {"is_ds_best", "has_stab_reps", "config_id", "dataset", "eval_split", "group", "rep_id", "config_role"}
    for g in groups:
        target = ds_feat_keys if g["id"] in ds_feat_groups else row_keys
        for col in g["cols"]:
            if col["mean"] in ("prompt_chars_mean", "prompt_chars_med"):
                ds_feat_keys.add(col["mean"])
                ds_feat_keys.add(col["med"])
            else:
                target.add(col["mean"])
                target.add(col["med"])

    ds_feats: dict[str, dict[str, Any]] = {}
    for r in records:
        ds = r["dataset"]
        if ds not in ds_feats:
            ds_feats[ds] = {k: r.get(k) for k in sorted(ds_feat_keys)}

    slim_records = [{k: r.get(k) for k in sorted(row_keys)} for r in records]

    payload = {
        "records": slim_records,
        "ds_feats": ds_feats,
        "groups": groups,
        "datasets": datasets,
        "cat_badges": CAT_BADGE,
        "split_badges": SPLIT_BADGE,
    }

    med_mj = statistics.median([float(r["q14_mj_per_out_tok"]) for r in records if r.get("q14_mj_per_out_tok")])
    min_mj = min([float(r["q14_mj_per_out_tok"]) for r in records if r.get("q14_mj_per_out_tok")])
    max_mj = max([float(r["q14_mj_per_out_tok"]) for r in records if r.get("q14_mj_per_out_tok")])
    max_tps = max([float(r["q14_out_tok_s"]) for r in records if r.get("q14_out_tok_s")])

    subtitle = (
        f"1,128 / 1,128 H100 cells completed (0 OOM/errors) · 108 unique vLLM/compiler configs × 14 workloads "
        f"(9 train/LODO incl. qmsum_shared_prefix + 5 blind holdouts) + 72 3-rep stability cells · "
        f"Energy/tok {min_mj:.1f}–{max_mj:.1f} mJ/tok (med {med_mj:.1f}, {max_mj/min_mj:.1f}×) · Peak {max_tps:,.0f} tok/s. "
        f"Color bands separate Control Knobs, Energy/Power, Latency/Throughput, Accuracy/Drift, and Reused Predictor Features."
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 1 Qwen3-14B (1× H100) Color-Coded Master Table — 1,128 Rows</title>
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
  .subtitle {{ color: var(--muted); font-size: 11.5px; margin-bottom: 8px; }}
  .legend-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
  }}
  .legend-chip {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 10.5px;
    font-weight: 600;
    border: 1px solid rgba(15,23,42,0.12);
  }}
  .controls {{
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-bottom: 10px;
    padding: 9px 11px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
  }}
  .ctrl-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  .ctrl-group {{ display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }}
  .ctrl-label {{ font-weight: 700; font-size: 11px; color: #334155; margin-right: 2px; }}
  .seg-btn {{
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    padding: 3px 8px;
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
  .pill.off {{ opacity: 0.36; filter: grayscale(45%); }}
  .swatch {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .search-input, .select-input {{
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 11px;
    background: #ffffff;
    color: #0f172a;
  }}
  .search-input {{ width: 210px; }}
  .table-wrap {{
    width: 100%;
    max-height: 70vh;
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
    padding: 4px 7px;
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
    border-bottom: 1px solid rgba(255,255,255,0.28);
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
  .sort-ind {{ font-size: 9px; margin-left: 3px; color: #334155; }}
  td {{ text-align: right; font-size: 11.5px; }}
  td.left-align {{ text-align: left; }}
  td.mono-cell {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-weight: 700;
    color: #0f172a;
  }}
  .sticky-1 {{ position: sticky; left: 0; z-index: 3; min-width: 106px; max-width: 106px; }}
  .sticky-2 {{
    position: sticky; left: 106px; z-index: 3; min-width: 152px; max-width: 152px;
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
  .chip-hi {{
    display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 10px; font-weight: 700;
    background: #c7d2fe; color: #312e81;
  }}
  .chip-lo {{ color: #64748b; font-size: 10.5px; }}
  .bool-t {{ color: #166534; font-weight: 700; }}
  .bool-f {{ color: #94a3b8; }}
  .delta-pos {{ color: #166534; font-weight: 700; }}
  .delta-neg {{ color: #991b1b; font-weight: 700; }}
  .delta-neu {{ color: #475569; }}
  .hi-val {{ font-weight: 700; }}
  .pager {{
    margin-top: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 11px;
    color: #475569;
  }}
  .pager-btns {{ display: flex; align-items: center; gap: 5px; }}
</style>
</head>
<body>
  <div class="header">
    <h1>Stage 1 — Qwen3-14B (1× H100 64 GB) vLLM &amp; Compiler Knob Sweep Master Table</h1>
    <div class="subtitle">{html.escape(subtitle)}</div>
  </div>

  <div class="controls">
    <div class="ctrl-row">
      <div class="ctrl-group">
        <span class="ctrl-label">Row Slice:</span>
        <button class="seg-btn active" data-slice="primary">Primary rep=1 (984)</button>
        <button class="seg-btn" data-slice="all">All Rows (1,128)</button>
        <button class="seg-btn" data-slice="train">Train/LODO (864)</button>
        <button class="seg-btn" data-slice="blind">Blind Holdout (120)</button>
        <button class="seg-btn" data-slice="ofat">OFAT Anchors (171)</button>
        <button class="seg-btn" data-slice="stability">Stability 3-Rep (216)</button>
        <button class="seg-btn" data-slice="best">Best per Dataset (14)</button>
        <select id="bestMetricSelect" class="select-input" title="Objective used when Best per Dataset (14) is active">
          <option value="q14_mj_per_out_tok:min" selected>Best by: Min mJ / Out Tok</option>
          <option value="q14_j_per_req:min">Best by: Min J / Req</option>
          <option value="q14_out_tok_s:max">Best by: Max Out tok/s</option>
          <option value="q14_ttft_p50_ms:min">Best by: Min TTFT p50</option>
          <option value="q14_tpot_p50_ms:min">Best by: Min TPOT p50</option>
        </select>
      </div>
      <div class="ctrl-group">
        <span class="ctrl-label">Dataset:</span>
        <select id="datasetSelect" class="select-input">
          <option value="">All 14 Datasets</option>
        </select>
      </div>
      <div class="ctrl-group">
        <span class="ctrl-label">Search:</span>
        <input id="searchBox" class="search-input" type="text" placeholder="Config, attn, fp8, ngram, group..." />
      </div>
      <div class="ctrl-group">
        <span class="ctrl-label">Feature Stat:</span>
        <button class="seg-btn stat-btn active" data-stat="mean">Mean</button>
        <button class="seg-btn stat-btn" data-stat="med">Median</button>
        <button class="seg-btn stat-btn" data-stat="both">Mean / Med</button>
      </div>
    </div>
    <div class="ctrl-row" id="groupPills">
      <span class="ctrl-label">Color-Coded Column Groups:</span>
    </div>
  </div>

  <div class="table-wrap">
    <table id="masterTable">
      <thead id="thead"></thead>
      <tbody id="tbody"></tbody>
      <tfoot id="tfoot"></tfoot>
    </table>
  </div>

  <div class="pager">
    <div id="statusText">Loading...</div>
    <div class="pager-btns">
      <label for="pageSizeSelect" style="font-weight:600">Rows/page:</label>
      <select id="pageSizeSelect" class="select-input">
        <option value="100">100</option>
        <option value="200" selected>200</option>
        <option value="500">500</option>
        <option value="2000">All (1,128)</option>
      </select>
      <button id="prevPage" class="seg-btn">◀ Prev</button>
      <span id="pageInfo" style="min-width:85px;text-align:center;font-weight:600">Page 1 / 1</span>
      <button id="nextPage" class="seg-btn">Next ▶</button>
    </div>
  </div>

<script>
const DATA = {json.dumps(payload, separators=(",", ":"))};
let sliceMode = "primary";
let bestMetric = "q14_mj_per_out_tok:min";
let statMode = "mean";
let datasetFilter = "";
let filterText = "";
let sortKey = null;
let sortDir = 1;
let pageSize = 200;
let curPage = 1;

const BEST_METRIC_LABELS = {{
  "q14_mj_per_out_tok:min": "Min mJ / Out Tok",
  "q14_j_per_req:min": "Min J / Req",
  "q14_out_tok_s:max": "Max Out tok/s",
  "q14_ttft_p50_ms:min": "Min TTFT p50",
  "q14_tpot_p50_ms:min": "Min TPOT p50",
}};

function computeBestSet(metricSpec) {{
  const [field, dir] = metricSpec.split(":");
  const isMax = dir === "max";
  const bestByDs = new Map();
  DATA.records.forEach((r, idx) => {{
    if (r.rep_id !== 1) return;
    const v = r[field];
    if (v === null || v === undefined || Number.isNaN(Number(v))) return;
    const nv = Number(v);
    const prev = bestByDs.get(r.dataset);
    if (!prev || (isMax ? nv > prev.val : nv < prev.val)) {{
      bestByDs.set(r.dataset, {{ val: nv, idx }});
    }}
  }});
  const out = new Set();
  bestByDs.forEach(entry => out.add(entry.idx));
  return out;
}}

const visibleGroups = {{}};
DATA.groups.forEach(g => {{ visibleGroups[g.id] = g.default_on; }});

// Populate dataset dropdown
const dsSel = document.getElementById("datasetSelect");
DATA.datasets.forEach(ds => {{
  const opt = document.createElement("option");
  opt.value = ds;
  opt.textContent = ds;
  dsSel.appendChild(opt);
}});

function fmtNum(val, type) {{
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const n = Number(val);
  if (type === "int" || type === "num0") return Math.round(n).toLocaleString("en-US");
  if (type === "num1") return n.toFixed(1);
  if (type === "num2" || type === "prob") return n.toFixed(2);
  if (type === "num3") return n.toFixed(3);
  if (type === "delta") return (n >= 0 ? "+" : "") + n.toFixed(3);
  return String(n);
}}

function getVal(rec, key) {{
  if (key in rec) return rec[key];
  const df = DATA.ds_feats[rec.dataset];
  return df ? df[key] : null;
}}

function formatCell(rec, col) {{
  const raw = getVal(rec, col.mean);
  if (col.type === "str" || col.type === "mono") return raw ?? "—";
  if (col.type === "cat_badge") {{
    const [bg, fg] = DATA.cat_badges[raw] || ["#e2e8f0", "#334155"];
    return `<span class="badge" style="background:${{bg}};color:${{fg}}">${{raw}}</span>`;
  }}
  if (col.type === "split_badge") {{
    const [bg, fg] = DATA.split_badges[raw] || ["#e2e8f0", "#334155"];
    const lbl = raw === "train_lodo" ? "train / LODO" : "blind holdout";
    return `<span class="badge" style="background:${{bg}};color:${{fg}}">${{lbl}}</span>`;
  }}
  if (col.type === "chip") {{
    const isHi = raw === "fp8" || raw === "ngram";
    return isHi ? `<span class="chip-hi">${{raw}}</span>` : `<span class="chip-lo">${{raw}}</span>`;
  }}
  if (col.type === "bool") {{
    return raw === "True" ? '<span class="bool-t">True</span>' : '<span class="bool-f">False</span>';
  }}
  if (col.type === "delta") {{
    if (raw === null || raw === undefined) return "—";
    const n = Number(raw);
    const cls = n >= 0.005 ? "delta-pos" : (n <= -0.02 ? "delta-neg" : "delta-neu");
    return `<span class="${{cls}}">${{fmtNum(n, "delta")}}</span>`;
  }}
  if (statMode === "both" && col.mean !== col.med) {{
    return `${{fmtNum(getVal(rec, col.mean), col.type)}} / ${{fmtNum(getVal(rec, col.med), col.type)}}`;
  }}
  const key = statMode === "med" ? col.med : col.mean;
  return fmtNum(getVal(rec, key), col.type);
}}

function getSortVal(rec, col) {{
  const key = statMode === "med" ? col.med : col.mean;
  return getVal(rec, key);
}}

function renderPills() {{
  const box = document.getElementById("groupPills");
  box.innerHTML = '<span class="ctrl-label">Color-Coded Column Groups:</span>';
  DATA.groups.forEach(g => {{
    if (g.pinned) return;
    const btn = document.createElement("button");
    btn.className = "pill" + (visibleGroups[g.id] ? "" : " off");
    btn.style.background = g.sub_bg;
    btn.style.color = "#0f172a";
    btn.style.borderColor = g.hdr_bg;
    btn.innerHTML = `<span class="swatch" style="background:${{g.hdr_bg}}"></span>${{g.pill}}`;
    btn.onclick = () => {{
      visibleGroups[g.id] = !visibleGroups[g.id];
      renderPills();
      renderTable();
    }};
    box.appendChild(btn);
  }});
  const allBtn = document.createElement("button");
  allBtn.className = "seg-btn";
  allBtn.textContent = "Show All Bands";
  allBtn.onclick = () => {{
    DATA.groups.forEach(g => {{ visibleGroups[g.id] = true; }});
    renderPills();
    renderTable();
  }};
  box.appendChild(allBtn);
}}

function getFilteredRows() {{
  const bestSet = sliceMode === "best" ? computeBestSet(bestMetric) : null;
  return DATA.records.filter((r, idx) => {{
    if (sliceMode === "primary" && r.rep_id !== 1) return false;
    if (sliceMode === "train" && !(r.eval_split === "train_lodo" && r.rep_id === 1)) return false;
    if (sliceMode === "blind" && r.eval_split !== "blind_holdout") return false;
    if (sliceMode === "ofat" && !(r.rep_id === 1 && r.eval_split === "train_lodo" && (r.config_id === "s1_cfg_001" || String(r.config_role).startsWith("ofat_")))) return false;
    if (sliceMode === "stability" && !r.has_stab_reps) return false;
    if (sliceMode === "best" && !bestSet.has(idx)) return false;
    if (datasetFilter && r.dataset !== datasetFilter) return false;
    if (filterText) {{
      const q = filterText.toLowerCase();
      const hay = `${{r.config_id}} ${{r.dataset}} ${{r.group}} ${{r.eval_split}} ${{r.config_role}} ${{r.attention_backend}} ${{r.cudagraph_mode}} ${{r.quantization}} ${{r.kv_cache_dtype}} ${{r.speculative_method}} B=${{r.max_num_seqs}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
}}

function renderTable() {{
  const activeGroups = DATA.groups.filter(g => visibleGroups[g.id]);
  const thead = document.getElementById("thead");
  const tbody = document.getElementById("tbody");
  const tfoot = document.getElementById("tfoot");

  // Header row 1 (color-coded band titles)
  let tr1 = '<tr class="grp-row">';
  activeGroups.forEach((g, gi) => {{
    if (g.id === "identity") {{
      tr1 += `<th colspan="2" class="sticky-grp" style="background:${{g.hdr_bg}};color:${{g.hdr_fg}};border-right:2px solid #64748b">Config &amp; Dataset</th>`;
      tr1 += `<th colspan="${{g.cols.length - 2}}" style="background:${{g.hdr_bg}};color:${{g.hdr_fg}}">Split, Role &amp; Prompt Size</th>`;
    }} else {{
      const cls = gi > 0 ? "grp-start" : "";
      tr1 += `<th colspan="${{g.cols.length}}" class="${{cls}}" style="background:${{g.hdr_bg}};color:${{g.hdr_fg}}">${{g.title}}</th>`;
    }}
  }});
  tr1 += "</tr>";

  // Header row 2 (column names)
  const textTypes = new Set(["str", "mono", "cat_badge", "split_badge", "chip", "bool"]);
  let tr2 = '<tr class="col-row">';
  const flatCols = [];
  activeGroups.forEach((g, gi) => {{
    g.cols.forEach((col, ci) => {{
      const isStart = ci === 0 && gi > 0;
      const colUid = g.id + "::" + col.label;
      flatCols.push({{ g, col, isStart, colUid }});
      const clsList = [];
      if (isStart) clsList.push("grp-start");
      if (col.sticky === 1) clsList.push("sticky-1");
      if (col.sticky === 2) clsList.push("sticky-2");
      if (textTypes.has(col.type)) clsList.push("left-align");
      const ind = sortKey === colUid ? (sortDir === 1 ? "▲" : "▼") : "";
      tr2 += `<th data-uid="${{colUid}}" class="${{clsList.join(" ")}}" style="background:${{g.sub_bg}}">${{col.label}}<span class="sort-ind">${{ind}}</span></th>`;
    }});
  }});
  tr2 += "</tr>";
  thead.innerHTML = tr1 + tr2;

  thead.querySelectorAll("tr.col-row th").forEach(th => {{
    th.onclick = () => {{
      const uid = th.getAttribute("data-uid");
      if (sortKey === uid) sortDir *= -1;
      else {{ sortKey = uid; sortDir = uid.startsWith("identity::") || uid.includes("mJ /") || uid.includes("TTFT") || uid.includes("TPOT") ? 1 : -1; }}
      curPage = 1;
      renderTable();
    }};
  }});

  let rows = getFilteredRows();
  if (sortKey) {{
    const target = flatCols.find(x => x.colUid === sortKey);
    if (target) {{
      rows = [...rows].sort((a, b) => {{
        const va = getSortVal(a, target.col);
        const vb = getSortVal(b, target.col);
        if (va === null || va === undefined) return 1;
        if (vb === null || vb === undefined) return -1;
        if (typeof va === "string") return va.localeCompare(String(vb)) * sortDir;
        return (Number(va) - Number(vb)) * sortDir;
      }});
    }}
  }}

  const totalPages = Math.max(1, Math.ceil(rows.length / pageSize));
  if (curPage > totalPages) curPage = totalPages;
  const startIdx = (curPage - 1) * pageSize;
  const pageRows = rows.slice(startIdx, startIdx + pageSize);

  let bodyHtml = "";
  pageRows.forEach(rec => {{
    bodyHtml += "<tr>";
    flatCols.forEach(({{ g, col, isStart }}) => {{
      const cls = [];
      if (isStart) cls.push("grp-start");
      if (col.sticky === 1) cls.push("sticky-1 mono-cell left-align");
      else if (col.sticky === 2) cls.push("sticky-2 mono-cell left-align");
      else if (textTypes.has(col.type)) cls.push("left-align");
      const rawKey = statMode === "med" ? col.med : col.mean;
      const rawVal = Number(getVal(rec, rawKey));
      if (col.bold || (col.type === "prob" && rawVal >= 0.50)) cls.push("hi-val");
      bodyHtml += `<td class="${{cls.join(" ")}}" style="background:${{g.cell_bg}}">${{formatCell(rec, col)}}</td>`;
    }});
    bodyHtml += "</tr>";
  }});
  tbody.innerHTML = bodyHtml;

  // Footer summary across ALL filtered rows (not just current page)
  let footHtml = "<tr>";
  flatCols.forEach(({{ g, col, isStart }}, idx) => {{
    const cls = [];
    if (isStart) cls.push("grp-start");
    if (col.sticky === 1) cls.push("sticky-1 left-align");
    if (col.sticky === 2) cls.push("sticky-2 left-align");
    let content = "";
    if (idx === 0) content = `MEAN (${{rows.length}})`;
    else if (idx === 1) content = `${{new Set(rows.map(r => r.dataset)).size}} datasets`;
    else if (!textTypes.has(col.type) && !["Rep", "Comp", "Block"].includes(col.label) && rows.length > 0) {{
      const validM = rows.map(r => getVal(r, col.mean)).filter(v => v !== null && v !== undefined).map(Number);
      const validD = rows.map(r => getVal(r, col.med)).filter(v => v !== null && v !== undefined).map(Number);
      if (validM.length > 0) {{
        const mMean = validM.reduce((a, b) => a + b, 0) / validM.length;
        const mMed = validD.reduce((a, b) => a + b, 0) / validD.length;
        if (statMode === "both" && col.mean !== col.med) {{
          content = `${{fmtNum(mMean, col.type)}} / ${{fmtNum(mMed, col.type)}}`;
        }} else {{
          content = fmtNum(statMode === "med" ? mMed : mMean, col.type);
        }}
      }}
    }}
    footHtml += `<td class="${{cls.join(" ")}}" style="background:${{g.sub_bg}}">${{content}}</td>`;
  }});
  footHtml += "</tr>";
  tfoot.innerHTML = footHtml;

  const endIdx = Math.min(rows.length, startIdx + pageRows.length);
  const bestNote = sliceMode === "best" ? ` · Objective: <strong>${{BEST_METRIC_LABELS[bestMetric]}}</strong>` : "";
  document.getElementById("statusText").innerHTML =
    `Showing rows <strong>${{rows.length ? startIdx + 1 : 0}}–${{endIdx}}</strong> of <strong>${{rows.length.toLocaleString("en-US")}}</strong> matching cells (${{flatCols.length}} visible columns${{bestNote}}). ` +
    `<strong>Config ID</strong> and <strong>Dataset</strong> stay pinned while scrolling horizontally; click any column header to sort.`;
  document.getElementById("pageInfo").textContent = `Page ${{curPage}} / ${{totalPages}}`;
  document.getElementById("prevPage").disabled = curPage <= 1;
  document.getElementById("nextPage").disabled = curPage >= totalPages;
}}

document.querySelectorAll(".seg-btn[data-slice]").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll(".seg-btn[data-slice]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    sliceMode = btn.getAttribute("data-slice");
    curPage = 1;
    renderTable();
  }};
}});

document.getElementById("bestMetricSelect").addEventListener("change", e => {{
  bestMetric = e.target.value;
  sliceMode = "best";
  document.querySelectorAll(".seg-btn[data-slice]").forEach(b => {{
    b.classList.toggle("active", b.getAttribute("data-slice") === "best");
  }});
  curPage = 1;
  renderTable();
}});

document.querySelectorAll(".stat-btn").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll(".stat-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    statMode = btn.getAttribute("data-stat");
    renderTable();
  }};
}});

dsSel.addEventListener("change", e => {{
  datasetFilter = e.target.value;
  curPage = 1;
  renderTable();
}});

document.getElementById("searchBox").addEventListener("input", e => {{
  filterText = e.target.value.trim();
  curPage = 1;
  renderTable();
}});

document.getElementById("pageSizeSelect").addEventListener("change", e => {{
  pageSize = Number(e.target.value);
  curPage = 1;
  renderTable();
}});

document.getElementById("prevPage").onclick = () => {{ if (curPage > 1) {{ curPage--; renderTable(); }} }};
document.getElementById("nextPage").onclick = () => {{ curPage++; renderTable(); }};

renderPills();
renderTable();
</script>
</body>
</html>
"""
    path.write_text(html_doc, encoding="utf-8")


def main() -> None:
    records = parse_csv_rows(MASTER_CSV)
    groups = define_column_groups()
    total_cols = sum(len(g["cols"]) for g in groups)
    default_cols = sum(len(g["cols"]) for g in groups if g["default_on"])

    html_out = ART_DIR / "stage1-master-table.html"
    xlsx_out = ART_DIR / "stage1-master-table.xlsx"

    write_html(records, groups, html_out)
    write_xlsx(records, groups, xlsx_out)

    print(f"Built Stage 1 color-coded master tables ({len(records)} rows, {len(groups)} color bands, {total_cols} display cols):")
    print(f"  - HTML: {html_out} ({html_out.stat().st_size / 1024:.1f} KB, {default_cols} default cols / {total_cols} total)")
    print(f"  - XLSX: {xlsx_out} ({xlsx_out.stat().st_size / 1024:.1f} KB, 3 sheets, frozen C3 + AutoFilter)")


if __name__ == "__main__":
    main()
