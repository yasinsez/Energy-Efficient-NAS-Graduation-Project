"""Study D of the term report, calculated again from the Stage 1 table: Table 6, the repeated runs, the change in
accuracy, the possible gain from routing, and Figure 2.

Run it on any computer, a GPU is not needed. In the folder of the repository:
    python -m pip install numpy pandas matplotlib
    python results/term_report_checks.py
It writes term_report_checks.json (all numbers) and term_report_fig2.png next to itself.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = 'results/stage1-qwen3-14b-knobs/stage1_master_table.csv'

SETTINGS = ['attention_backend', 'compilation_mode', 'cudagraph_mode', 'quantization', 'kv_cache_dtype',
            'enable_prefix_caching', 'chunked_prefill_budget', 'max_num_seqs', 'block_size',
            'gpu_memory_utilization', 'speculative_method']
PER_TOKEN, PER_REQUEST, CUT, ACCURACY = 'q14_mj_per_out_tok', 'q14_j_per_req', 'q14_num_length_capped', 'q14_task_accuracy'

# names in Figure 2, by the settings that differ from the reference
LABELS = {
    (('quantization', 'fp8'),): 'FP8 weights',
    (('kv_cache_dtype', 'fp8'),): 'FP8 KV cache',
    (('max_num_seqs', '8'),): '8 parallel requests',
    (('max_num_seqs', '64'),): '64 parallel requests',
    (('max_num_seqs', '128'),): '128 parallel requests',
    (('speculative_method', 'ngram'),): 'N-gram speculation',
    (('cudagraph_mode', 'PIECEWISE'),): 'CUDA graphs piecewise',
    (('cudagraph_mode', 'NONE'),): 'CUDA graphs off',
    (('compilation_mode', '0'), ('cudagraph_mode', 'NONE')): 'Compiler and graphs off',
    (('chunked_prefill_budget', '512'),): 'Prefill budget 512',
    (('chunked_prefill_budget', '2048'),): 'Prefill budget 2,048',
    (('chunked_prefill_budget', 'off'),): 'Chunked prefill off',
    (('block_size', '32'),): 'Cache block size 32',
    (('enable_prefix_caching', 'True'),): 'Prefix caching on',
    (('gpu_memory_utilization', '0.75'),): 'GPU memory limit 0.75',
    (('attention_backend', 'FLASH_ATTN_V2'),): 'FlashAttention-2',
    (('attention_backend', 'FLASHINFER'),): 'FlashInfer',
    (('attention_backend', 'TRITON_ATTN'),): 'Triton attention',
}


def load():
    """Stage 1 table. The repository folder is found by going up from the folder of this file."""
    folder = HERE
    while not os.path.isfile(f'{folder}/{TABLE}'):
        if folder == os.path.dirname(folder):
            raise SystemExit(f'{TABLE} was not found. Keep this file inside the repository.')
        folder = os.path.dirname(folder)
    d = pd.read_csv(f'{folder}/{TABLE}', keep_default_na=False)
    d = d[d.status == 'ok'].copy()
    for c in (PER_TOKEN, PER_REQUEST, CUT, ACCURACY):
        d[c] = pd.to_numeric(d[c])
    d['cut'] = d[CUT].fillna(0) > 0       # at least one answer reached the limit of 2,048 tokens
    return d


def table_6(d, reference, selected, main, held_out):
    out = {}
    for split, workloads in (('main', main), ('held out', held_out)):
        for column in (PER_TOKEN, PER_REQUEST):
            t = d.groupby(['config_id', 'dataset'])[column].median().unstack()[workloads]
            ref, sel, best = t.loc[reference].mean(), t.loc[selected].mean(), t.min().mean()
            out[f'{split}, {column}'] = dict(reference=ref, selected=sel, best_per_workload=best,
                                             saving_of_selected=100 * (1 - sel / ref), possible_gain_from_routing=100 * (1 - best / sel))
    return out


def repeated_runs(d, reference):
    g = d.groupby(['config_id', 'dataset'])
    t = pd.DataFrame(dict(n=g.size(), cv=100 * g[PER_TOKEN].std() / g[PER_TOKEN].mean(), counts=g[CUT].nunique())).query('n > 1')
    out = dict(pairs=len(t), median_cv=t.cv.median(), cv_above_10=(t.cv > 10).sum(),
               cv_above_10_with_another_number_of_cut_answers=((t.cv > 10) & (t.counts > 1)).sum())
    for w in ('humaneval', 'mmlu', 'nq_open'):
        r = d[(d.config_id == reference) & (d.dataset == w)].sort_values('rep_id')
        out[f'reference on {w}'] = dict(energy=list(r[PER_TOKEN]), cut_answers=list(r[CUT]),
                                        first_run_against_later_two=100 * (r[PER_TOKEN].iloc[0] / r[PER_TOKEN].iloc[1:].mean() - 1))
    return out


def accuracy(d, reference, selected):
    t = d.groupby(['config_id', 'dataset'])[ACCURACY].median().unstack()
    change = t.loc[selected] - t.loc[reference]
    text = d.groupby('dataset').q14_task_metric_name.first() == 'rougeL_f1'
    return dict(right_or_wrong_in_points=100 * change[~text].mean(), workloads=(~text).sum(), rouge_l=change[text].mean(), text_workloads=text.sum())


def figure_2_points(d, reference, main):
    """Change (%) when one setting differs. A run is compared only with reference runs of the same kind,
    that is, with or without an answer that reached the token limit."""
    values = d.groupby('config_id')[SETTINGS].first().astype(str)
    rows = []
    for config in d[d.config_role.str.startswith('ofat_')].config_id.unique():
        differs = tuple((s, values.loc[config, s]) for s in SETTINGS if values.loc[config, s] != values.loc[reference, s])
        for w in main:
            ref = d[(d.config_id == reference) & (d.dataset == w)].groupby('cut')[PER_TOKEN].median()
            runs = d[(d.config_id == config) & (d.dataset == w) & d.cut.isin(ref.index)]
            change = 100 * (runs[PER_TOKEN] / runs.cut.map(ref).astype(float) - 1)
            rows.append(dict(label=LABELS[differs], workload=w, change=change.median() if len(runs) else np.nan))
    return pd.DataFrame(rows)


def figure_2(t):
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                         'font.size': 8.4, 'axes.labelsize': 8.4, 'xtick.labelsize': 7.8, 'ytick.labelsize': 7.8,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'savefig.bbox': 'tight', 'savefig.dpi': 300})
    order = list(t.groupby('label').change.median().sort_values().index)
    fig, ax = plt.subplots(figsize=(5.9, 3.45))
    ax.axvspan(-10, 10, color='#EDEDED', lw=0, zorder=0)
    ax.axvline(0, color='#7F7F7F', lw=1.2, zorder=1)
    for x in (-50, 50, 100, 150, 200):
        ax.axvline(x, color='#D9D9D9', lw=0.6, zorder=0)
    for i, label in enumerate(order):
        y, v = len(order) - 1 - i, t[t.label == label].change.dropna().to_numpy()
        clear = abs(np.median(v)) > 10
        ax.scatter(v, [y] * len(v), s=13, color='#0072B2' if clear else '#8C8C8C', alpha=0.42, lw=0, zorder=2)
        ax.scatter([np.median(v)], [y], marker='D', s=38, color='#0072B2' if clear else '#4D4D4D', lw=0, zorder=3)
    shared = t[(t.label == 'Prefix caching on') & (t.workload == 'qmsum_shared_prefix')].change.iloc[0]
    ax.text(14, len(order) - 1 - order.index('Prefix caching on'), f'−{abs(shared):.0f}% on the workload with a shared prefix',
            va='center', fontsize=7.8, bbox=dict(fc='white', ec='none', pad=0.8), zorder=4)
    ax.set_yticks(range(len(order)), order[::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-60, 202)
    ax.set_ylim(-0.75, len(order) - 0.25)
    ax.set_xticks([-50, 0, 50, 100, 150, 200], ['−50', '0', '50', '100', '150', '200'])
    ax.set_xlabel('Change in GPU energy per output token vs. reference setting (%, lower is better)')
    fig.savefig(f'{HERE}/term_report_fig2.png')
    plt.close(fig)


def plain(x):
    """Rounded Python numbers for the JSON file."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    return int(x) if isinstance(x, (int, np.integer)) else float(f'{x:.4g}') if isinstance(x, (float, np.floating)) else x


if __name__ == '__main__':
    d = load()
    main = sorted(d[d.eval_split == 'train_lodo'].dataset.unique())
    held_out = sorted(set(d.dataset) - set(main))
    reference = d[d.config_role == 'baseline'].config_id.iloc[0]
    selected = d.groupby(['config_id', 'dataset'])[PER_TOKEN].median().unstack()[main].dropna().mean(axis=1).idxmin()
    points = figure_2_points(d, reference, main)
    figure_2(points)
    result = plain(dict(reference=reference, selected=selected, table_6=table_6(d, reference, selected, main, held_out),
                        repeated_runs=repeated_runs(d, reference), accuracy=accuracy(d, reference, selected),
                        figure_2=dict(points=len(points), left_out=points.change.isna().sum(),
                                      median_change=points.groupby('label').change.median().sort_values().to_dict())))
    with open(f'{HERE}/term_report_checks.json', 'w') as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
