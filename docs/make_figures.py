"""Draws all pictures of the main README from the tables in this repository.

    python -m pip install numpy pandas matplotlib
    python docs/make_figures.py

The pictures are written to docs/images/. No GPU is needed, and it takes a few seconds.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'results')
IMAGES = os.path.join(HERE, 'images')

WIDTH = 9.0                                   # inches; 1,800 pixels at 200 dpi
INK, MUTED, GRID, DOT = '#1F2328', '#59636E', '#DDE3E9', '#9AA7B4'
BLUE, ORANGE = '#0072B2', '#E69F00'
BIG, MID, SMALL = 13, 11.5, 10.5              # title, labels, ticks and notes

REFERENCE, SELECTED = 's1_cfg_001', 's1_cfg_033'
PER_TOKEN, TIME, CUT = 'q14_mj_per_out_tok', 'q14_tpot_p50_ms', 'q14_num_length_capped'
SETTINGS = ['attention_backend', 'compilation_mode', 'cudagraph_mode', 'quantization', 'kv_cache_dtype',
            'enable_prefix_caching', 'chunked_prefill_budget', 'max_num_seqs', 'block_size',
            'gpu_memory_utilization', 'speculative_method']

WORKLOADS = {'alpaca': 'Alpaca', 'cnn_dailymail': 'CNN/DailyMail', 'gsm8k': 'GSM8K', 'hendrycks_math': 'MATH, algebra',
             'humaneval': 'HumanEval', 'longbench_v2': 'LongBench v2', 'mmlu': 'MMLU', 'nq_open': 'Natural Questions',
             'qmsum_shared_prefix': 'QMSum, shared prefix', 'arc_challenge': 'ARC-Challenge', 'bigcodebench': 'BigCodeBench',
             'dialogsum': 'DialogSum', 'quality': 'QuALITY', 'svamp': 'SVAMP', 'trivia_qa': 'TriviaQA', 'no_robots': 'No Robots',
             'mbpp': 'MBPP', 'dolly_15k': 'Dolly 15k', 'qmsum': 'QMSum'}

# names of the single changes, by the settings that differ from the reference
CHANGES = {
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

# work packages: name, first and last month (1 = July 2026), state
PLAN = [('Literature and problem definition', 1, 5, 'done'), ('Prompt features', 4, 7, 'now'), ('Energy measurements on the cluster', 5, 8, 'now'),
        ('Prediction of energy and latency', 6, 9, 'now'), ('Pareto pools and router', 9, 10, 'plan'), ('Validation, open release and thesis', 10, 12, 'plan')]
# look of the boxes: done, in progress, planned
LOOK = {'done': dict(fc=BLUE, ec=BLUE, ls='-', c='white', s='#D6E9F5'), 'now': dict(fc='#DCEEF8', ec=BLUE, ls='-', c=INK, s=MUTED),
        'plan': dict(fc='white', ec='#7D8A97', ls=(0, (4, 3)), c=INK, s=MUTED)}

LLMS = {'Qwen2.5-72B-Instruct': 'Qwen2.5 72B', 'Qwen3.5-27B': 'Qwen3.5 27B', 'Qwen3-14B': 'Qwen3 14B',
        'Qwen3.5-9B': 'Qwen3.5 9B', 'Mistral-7B-Instruct-v0.3': 'Mistral 7B', 'Llama-3.2-3B-Instruct': 'Llama 3.2 3B',
        'gemma-2-2b-it': 'Gemma 2 2B'}


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Inter', 'Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': MID, 'axes.titlesize': BIG, 'axes.labelsize': MID, 'xtick.labelsize': SMALL, 'ytick.labelsize': SMALL,
        'legend.fontsize': SMALL, 'legend.frameon': False, 'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'axes.edgecolor': MUTED,
        'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
        'axes.titlepad': 12, 'figure.facecolor': 'white', 'savefig.dpi': 200})


def settings_table():
    """The 1,128 measurements of experiment 10."""
    d = pd.read_csv(f'{RESULTS}/stage1-qwen3-14b-knobs/stage1_master_table.csv', keep_default_na=False)
    for c in (PER_TOKEN, TIME, CUT):
        d[c] = pd.to_numeric(d[c])
    cut = (d[CUT].fillna(0) > 0).rename('cut')                # at least one answer reached the limit of 2,048 tokens
    return pd.concat([d, cut], axis=1)


def split(d):
    main = list(d[d.eval_split == 'train_lodo'].dataset.unique())
    return main, [w for w in d.dataset.unique() if w not in main]


# ------------------------------------------------------------------ pictures
def header(d):
    main, _ = split(d)
    t = d.groupby(['config_id', 'dataset'])[PER_TOKEN].median().unstack()[main].dropna()
    t = t.loc[t.mean(axis=1).sort_values().index]
    fig = plt.figure(figsize=(WIDTH, 3.1), facecolor='#0B1F33')
    ax = fig.add_axes([0.03, 0.05, 0.94, 0.90], facecolor='none')
    x, y = np.repeat(np.arange(len(t)), len(main)), t.to_numpy().ravel()
    ax.scatter(x, y, c=np.log(y), cmap='plasma', vmin=np.log(75), vmax=np.log(1500), s=20, lw=0, alpha=0.92)
    ax.set_yscale('log')
    ax.set_xlim(-2, len(t) + 13)
    ax.set_ylim(88, 5200)
    ax.axis('off')
    low, high = np.unravel_index(t.to_numpy().argmin(), t.shape)[0], np.unravel_index(t.to_numpy().argmax(), t.shape)[0]
    white = dict(color='white', fontsize=MID)
    ax.annotate(f'{t.to_numpy().max():,.0f} mJ', (high, t.to_numpy().max()), xytext=(len(t) + 1.2, t.to_numpy().max()), va='center', fontweight='bold', **white)
    ax.annotate(f'{t.to_numpy().min():,.0f} mJ', (low, t.to_numpy().min()), xytext=(low + 2.5, t.to_numpy().min() * 0.985), va='center', fontweight='bold', **white)
    ax.text(0, 3900, 'Same model. Same GPU. 15 times the energy.', color='white', fontsize=23, fontweight='bold', va='center')
    ax.text(0, 2420, 'We predict the energy of a prompt before it runs, to choose the vLLM configuration that needs the least.',
            color='#C9D6E3', fontsize=MID, va='center')
    ax.text(len(t) + 12.5, 92, 'One dot: one vLLM configuration on one workload\nHeight: GPU energy per output token (log scale)\nQwen3-14B on one NVIDIA H100',
            color='#A9BACB', fontsize=SMALL, ha='right', va='bottom', linespacing=1.4)
    return fig


def method():
    fig = plt.figure(figsize=(WIDTH, 4.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 90)
    ax.set_ylim(0.4, 44.4)
    ax.axis('off')
    def lane(y, h, text):
        ax.add_patch(FancyBboxPatch((1.2, y), 87.6, h, boxstyle='round,pad=0,rounding_size=1.4', fc='#F6F8FA', ec=GRID, lw=1))
        ax.text(3, y + h - 2.0, text, fontsize=MID, fontweight='bold', va='center')

    def box(x, y, w, h, title, text, state):
        s = LOOK[state]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=s['fc'], ec=s['ec'], ls=s['ls'], lw=1.3))
        ax.text(x + w / 2, y + h - (2.2 if text else h / 2), title, ha='center', va='center', fontsize=MID, fontweight='bold', color=s['c'])
        if text:
            ax.text(x + w / 2, y + (h - 3.2) / 2, text, ha='center', va='center', fontsize=SMALL, color=s['s'], linespacing=1.35)

    def arrow(a, b, path=None):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=13, lw=1.4, color=MUTED, shrinkA=0, shrinkB=0, connectionstyle=path or 'arc3'))

    lane(25.2, 17.6, 'Offline: once for each LLM and GPU')
    lane(5.2, 17.6, 'Online: for every prompt')
    w, x = 18.4, [3, 25.2, 47.4, 69.6]
    y1, y2, h = 27.2, 7.2, 10.8
    box(x[0], y1, w, h, 'Measure', '108 configurations\non 14 workloads', 'done')
    box(x[1], y1, w, h, 'Train the predictor', 'first answer length,\nthen energy', 'now')
    box(x[2], y1, w, h, 'Find the best', 'Pareto front of energy,\nlatency and accuracy', 'plan')
    box(x[3], y1, w, h, 'Choose pools', '3 to 5 ready vLLM\nconfigurations', 'plan')
    box(x[0], y2, w, h, 'Read the prompt', 'length, task type\nand difficulty', 'now')
    box(x[1], y2, w, h, 'Predict its cost', 'energy in each pool,\nbefore it runs', 'now')
    box(x[2], y2, w, h, 'Route', 'lowest energy within\naccuracy and time limits', 'plan')
    for k, name in enumerate(('Pool A', 'Pool B', 'Pool C')):
        box(x[3], y2 + (2 - k) * 3.85, w, 3.1, name, '', 'plan')
        arrow((x[2] + w, y2 + h / 2), (x[3], y2 + (2 - k) * 3.85 + 1.55))
    for y in (y1, y2):
        for a, b in ((0, 1), (1, 2)) + (((2, 3),) if y == y1 else ()):
            arrow((x[a] + w, y + h / 2), (x[b], y + h / 2))
    arrow((x[1] + w / 2, y1), (x[1] + w / 2, y2 + h))
    arrow((x[3] + w / 2, y1), (x[3] + w / 2, y2 + h))
    for k, (state, text) in enumerate((('done', 'done for one GPU'), ('now', 'first version tested'), ('plan', 'planned for spring 2027'))):
        s = LOOK[state]
        x0 = 3 + (0, 20.5, 43)[k]
        ax.add_patch(FancyBboxPatch((x0, 1.35), 2.6, 1.7, boxstyle='round,pad=0,rounding_size=0.5', fc=s['fc'], ec=s['ec'], ls=s['ls'], lw=1.2))
        ax.text(x0 + 3.6, 2.15, text, va='center', fontsize=SMALL)
    return fig


def roadmap():
    fig = plt.figure(figsize=(WIDTH, 3.2))
    ax = fig.add_axes([0.012, 0.125, 0.976, 0.715])
    for m in range(0, 13):
        ax.axvline(m, color=GRID, lw=0.8, zorder=0)
    for k, (name, first, last, state) in enumerate(PLAN):
        s = LOOK[state]
        ax.add_patch(FancyBboxPatch((first - 0.94, k + 0.16), last - first + 0.88, 0.68, boxstyle='round,pad=0,rounding_size=0.12', mutation_aspect=1.6,
                                    fc=s['fc'], ec=s['ec'], ls=s['ls'], lw=1.3, zorder=2))
        inside = last - first >= 3
        ax.text(first - 0.78 if inside else (last + 0.12 if first < 8 else first - 1.1), k + 0.5, name, va='center', ha='left' if inside or first < 8 else 'right',
                fontsize=SMALL, fontweight='bold', color=s['c'] if inside else INK, zorder=3, bbox=None if inside else dict(fc='white', ec='none', pad=1.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(len(PLAN), 0)
    ax.set_xticks(np.arange(12) + 0.5, ['Jul\n2026', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', 'Jan\n2027', 'Feb', 'Mar', 'Apr', 'May', 'Jun'])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    for k, (state, text) in enumerate((('done', 'done'), ('now', 'in progress'), ('plan', 'planned'))):
        s, x0 = LOOK[state], 0.032 + (0, 0.105, 0.265)[k]
        fig.add_artist(FancyBboxPatch((x0, 0.035), 0.026, 0.05, transform=fig.transFigure, boxstyle='round,pad=0,rounding_size=0.006', fc=s['fc'], ec=s['ec'], ls=s['ls'], lw=1.2))
        fig.text(x0 + 0.036, 0.06, text, va='center', fontsize=SMALL)
    return fig


def workloads(d):
    main, held = split(d)
    t = d.groupby(['config_id', 'dataset'])[PER_TOKEN].median().unstack()
    ref, sel, best = t.loc[REFERENCE], t.loc[SELECTED], t.min()
    saving = 100 * (sel / ref - 1)
    fig, ax = plt.subplots(figsize=(WIDTH, 5.7))
    fig.subplots_adjust(left=0.205, right=0.905, top=0.905, bottom=0.165)
    y, ticks, names = 0.0, [], []
    for title, group in (('Main workloads: used to choose the configuration', main), ('Held-out workloads: used only for testing', held)):
        ax.text(0.0, y, title, transform=ax.get_yaxis_transform(), fontsize=SMALL, fontweight='bold', color=MUTED, va='center', ha='left',
                bbox=dict(fc='white', ec='none', pad=1.5), zorder=5)
        y += 1
        for w in ref[group].sort_values().index:
            v = t[w].dropna()
            ax.plot([ref[w], sel[w]], [y, y], color='#8FC1DE', lw=3, zorder=1, solid_capstyle='butt')
            ax.scatter(v, [y] * len(v), s=13, color='#5F6E7C', alpha=0.38, lw=0, zorder=2)
            ax.scatter(best[w], y, marker='|', s=130, color=INK, lw=2, zorder=4)
            ax.scatter(ref[w], y, s=58, facecolor='white', edgecolor=INK, lw=1.6, zorder=4)
            ax.scatter(sel[w], y, marker='D', s=48, color=BLUE, lw=0, zorder=3)
            ax.text(1.012, y, f'−{abs(saving[w]):.0f}%', transform=ax.get_yaxis_transform(), color=BLUE, fontweight='bold', va='center')
            ticks.append(y)
            names.append(WORKLOADS[w])
            y += 1
        y += 0.35
    ax.set_yticks(ticks, names)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(y - 0.7, -0.6)
    ax.set_xscale('log')
    ax.set_xlim(98, 1800)
    ax.set_xticks([100, 200, 500, 1000], ['100', '200', '500', '1,000'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('GPU energy per output token (mJ, log scale, lower is better)')
    ax.set_title(f'The selected configuration uses {abs(saving).min():.0f}–{abs(saving).max():.0f}% less energy than our reference on every workload', x=-0.285)
    marks = [plt.Line2D([], [], marker='o', ls='', ms=7.5, mfc='white', mec=INK, mew=1.6), plt.Line2D([], [], marker='D', ls='', ms=7, color=BLUE),
             plt.Line2D([], [], marker='|', ls='', ms=11, mew=2, color=INK), plt.Line2D([], [], marker='o', ls='', ms=4, color=DOT)]
    fig.legend(marks, ['reference', 'selected configuration', 'best for this workload (hindsight)', 'every other configuration'],
               loc='lower center', ncols=4, columnspacing=1.6, handletextpad=0.4, bbox_to_anchor=(0.5, 0.005))
    return fig


def single_changes(d):
    """Change (%) when one setting differs. A run is compared only with reference runs of the same kind,
    that is, with or without an answer that reached the token limit."""
    main, _ = split(d)
    values = d.groupby('config_id')[SETTINGS].first().astype(str)
    rows = []
    for config in d[d.config_role.str.startswith('ofat_')].config_id.unique():
        differs = tuple((s, values.loc[config, s]) for s in SETTINGS if values.loc[config, s] != values.loc[REFERENCE, s])
        for w in main:
            ref = d[(d.config_id == REFERENCE) & (d.dataset == w)].groupby('cut')[PER_TOKEN].median()
            runs = d[(d.config_id == config) & (d.dataset == w) & d.cut.isin(ref.index)]
            change = 100 * (runs[PER_TOKEN] / runs.cut.map(ref).astype(float) - 1)
            rows.append(dict(label=CHANGES[differs], workload=w, change=change.median() if len(runs) else np.nan))
    return pd.DataFrame(rows)


def settings(d):
    t = single_changes(d)
    order = list(t.groupby('label').change.median().sort_values().index)
    fig, ax = plt.subplots(figsize=(WIDTH, 5.6))
    fig.subplots_adjust(left=0.222, right=0.915, top=0.91, bottom=0.175)
    ax.axvspan(-10, 10, color='#EEF1F4', lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=1.2, zorder=1)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for i, label in enumerate(order):
        v = t[t.label == label].change.dropna().to_numpy()
        clear = abs(np.median(v)) > 10
        ax.scatter(v, [i] * len(v), s=20, color=BLUE if clear else DOT, alpha=0.45, lw=0, zorder=2)
        ax.scatter([np.median(v)], [i], marker='D', s=62, color=BLUE if clear else '#4B5560', lw=0, zorder=3)
        value = f'{np.median(v):+.0f}%'.replace('-', '−').replace('+0%', '0%').replace('−0%', '0%')
        ax.text(1.075, i, value, transform=ax.get_yaxis_transform(), ha='right', va='center', color=BLUE if clear else MUTED, fontweight='bold' if clear else 'normal')
    shared = t[(t.label == 'Prefix caching on') & (t.workload == 'qmsum_shared_prefix')].change.iloc[0]
    ax.text(16, order.index('Prefix caching on'), f'the dot at −{abs(shared):.0f}% is the workload with a shared prefix', va='center', fontsize=SMALL,
            bbox=dict(fc='white', ec='none', pad=1.5))
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(len(order) - 0.3, -0.95)
    ax.set_xlim(-62, 204)
    ax.set_xticks([-50, 0, 50, 100, 150, 200], ['−50%', '0', '+50%', '+100%', '+150%', '+200%'])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Change in GPU energy per output token when only this setting changes (lower is better)')
    ax.set_title('FP8 weights and more parallel requests save the most energy', x=-0.305)
    marks = [plt.Line2D([], [], marker='D', ls='', ms=7.5, color=BLUE), plt.Line2D([], [], marker='D', ls='', ms=7.5, color='#4B5560'),
             plt.Line2D([], [], marker='o', ls='', ms=4.5, color=DOT)]
    fig.legend(marks, ['median over the main workloads', 'too close to call (within ±10%)', 'one workload'], loc='lower center', ncols=3,
               columnspacing=2, handletextpad=0.4, bbox_to_anchor=(0.5, 0.005))
    return fig


def speed(d):
    main, _ = split(d)
    t = d[d.dataset.isin(main)].groupby(['config_id', 'dataset'])[[PER_TOKEN, TIME]].median().unstack()
    x, y = t[TIME].mean(axis=1, skipna=False).dropna(), t[PER_TOKEN].mean(axis=1, skipna=False).dropna()
    first = d.groupby('config_id')[['quantization', 'max_num_seqs']].first().loc[x.index]
    fp8, few = first.quantization == 'fp8', first.max_num_seqs.astype(str) == '8'
    fig, ax = plt.subplots(figsize=(WIDTH, 4.9))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.90, bottom=0.215)
    limit = (y[few].min() + y[~few].max()) / 2           # the two groups do not overlap
    assert y[few].min() > y[~few].max()
    ax.axhspan(limit, 1200, color='#F3F5F7', lw=0, zorder=0)
    ax.text(38.4, 1095, 'at most 8 parallel requests', ha='right', va='top', fontsize=SMALL, color=MUTED)
    ax.text(38.4, 25, 'at most 32, 64 or 128 parallel requests', ha='right', va='bottom', fontsize=SMALL, color=MUTED)
    ax.scatter(x[~fp8], y[~fp8], marker='s', s=30, color=ORANGE, alpha=0.75, lw=0, zorder=2)
    ax.scatter(x[fp8], y[fp8], s=36, color=BLUE, alpha=0.65, lw=0, zorder=2)
    front = [c for c in x.index if not ((x <= x[c]) & (y <= y[c]) & ((x < x[c]) | (y < y[c]))).any()]
    front = sorted(front, key=x.get)
    ax.plot(x[front], y[front], color=INK, lw=1.4, marker='o', ms=4, zorder=3)
    for c, text, spot, ha, va in ((REFERENCE, 'our reference', (30.6, 640), 'left', 'bottom'), (SELECTED, 'selected configuration', (17.2, 205), 'right', 'top')):
        ax.scatter([x[c]], [y[c]], s=150, facecolor='none', edgecolor=INK, lw=1.6, zorder=4)
        ax.annotate(f'{text}\n{y[c]:.0f} mJ, {x[c]:.1f} ms', (x[c], y[c]), xytext=spot, ha=ha, va=va, fontweight='bold', fontsize=SMALL, linespacing=1.3, zorder=5,
                    arrowprops=dict(arrowstyle='-', color=INK, lw=1, shrinkA=2, shrinkB=7) if c == REFERENCE else None)
    ax.set_xlim(10.9, 38.8)
    ax.set_ylim(0, 1120)
    ax.set_xticks([15, 20, 25, 30, 35])
    ax.set_yticks([0, 250, 500, 750, 1000], ['0', '250', '500', '750', '1,000'])
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('Median time per output token (ms, lower is better)')
    ax.set_ylabel('GPU energy per output token (mJ)')
    ax.set_title('The configuration with the lowest energy is also one of the fastest', x=-0.088)
    marks = [plt.Line2D([], [], marker='s', ls='', ms=6, color=ORANGE), plt.Line2D([], [], marker='o', ls='', ms=6.5, color=BLUE), plt.Line2D([], [], marker='o', ms=4, lw=1.4, color=INK)]
    fig.legend(marks, [f'BF16 weights ({(~fp8).sum()} configurations)', f'FP8 weights ({fp8.sum()} configurations)', f'Pareto front ({len(front)} configurations)'],
               loc='lower center', ncols=3, columnspacing=2, handletextpad=0.4, bbox_to_anchor=(0.5, 0.005))
    return fig


def prompts():
    d = pd.read_csv(f'{RESULTS}/multi-model-bsc-benchmark/multi_model_per_prompt_b1.csv')
    fig = plt.figure(figsize=(WIDTH, 5.0))
    a, b = fig.add_axes([0.107, 0.125, 0.318, 0.765]), fig.add_axes([0.727, 0.125, 0.257, 0.765])
    shades = plt.get_cmap('viridis')(np.linspace(0.02, 0.74, len(LLMS)))
    r, height = {}, np.inf
    for (m, name), c in zip(LLMS.items(), shades):
        g = d[d.model_label == m]
        r[m] = np.corrcoef(g.output_tokens, g.gpu_energy_j)[0, 1]
        a.scatter(g.output_tokens, g.gpu_energy_j, s=7, color=c, alpha=0.55, lw=0, rasterized=True)
        end = g[g.output_tokens > 300]
        height = min(height / 1.68, 2048 * (end.gpu_energy_j / end.output_tokens).median())       # at the end of the points, but never on the label before
        a.text(2900, height, name, color=np.array(c[:3]) * 0.72, fontsize=SMALL, fontweight='bold', va='center')
    a.set_xscale('log')
    a.set_yscale('log')
    a.set_xlim(1, 2500)
    a.set_ylim(1.5, 160000)
    a.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    a.set_yticks([10, 100, 1000, 10000, 100000], ['10', '100', '1,000', '10,000', '100,000'])
    a.set_xlabel('Length of the answer (tokens)')
    a.set_ylabel('GPU energy of the request (J)')
    a.set_title('Energy follows the length of the answer', x=-0.31)
    a.text(1.3, 3.6, f'612 prompts for each LLM,\ncorrelation always above {np.floor(100 * min(r.values())) / 100:.2f}', fontsize=SMALL, color=MUTED, va='center', linespacing=1.4)
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)

    q = d[d.model_label == 'Qwen3-14B'].copy()
    q['log'] = np.log(q.gpu_energy_j)
    inside = ((q.log - q.groupby('dataset').log.transform('mean')) ** 2).sum() / ((q.log - q.log.mean()) ** 2).sum()
    order = list(q.groupby('dataset').gpu_energy_j.median().sort_values().index)
    rng = np.random.default_rng(0)
    for i, w in enumerate(order):
        v = q[q.dataset == w].gpu_energy_j.to_numpy()
        b.scatter(v, i + rng.uniform(-0.22, 0.22, len(v)), s=9, color=BLUE, alpha=0.40, lw=0)
        b.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color=INK, lw=2.2, solid_capstyle='butt')
    b.set_xscale('log')
    b.set_xlim(70, 16000)
    b.set_xticks([100, 1000, 10000], ['100', '1,000', '10,000'])
    b.set_yticks(range(len(order)), [WORKLOADS[w] for w in order])
    b.tick_params(axis='y', length=0)
    b.set_ylim(len(order) - 0.4, -1.6)
    b.text(1, 1.0, 'Qwen3-14B, bar: median', transform=b.transAxes, ha='right', va='top', fontsize=SMALL, color=MUTED)
    b.spines['left'].set_visible(False)
    b.grid(axis='x', color=GRID, lw=0.8)
    b.set_axisbelow(True)
    b.set_xlabel('Energy of the request (J)')
    b.set_title(f'{100 * inside:.0f}% of the variation is inside the datasets', x=-0.565)
    return fig


def predictor():
    a = json.load(open(f'{RESULTS}/output-length-predictor-check/roofline_stage1.json', encoding='utf-8'))
    e = json.load(open(f'{RESULTS}/output-length-predictor-check/length_to_energy.json', encoding='utf-8'))
    left = [('True length, known\nonly after the run', a['true']), ('Typical length of the\nother workloads', a['none']), ('Length estimated\nby Decider', a['decider'])]
    right = [('True length, known\nonly after the run', 'true_length'), ('Predicted length,\nall features', 'pred_length'), ('Predicted length,\nwithout Decider', 'pred_length_no_decider'), ('No features\n(typical energy)', 'train_median')]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
    fig.subplots_adjust(left=0.168, right=0.985, top=0.80, bottom=0.165, wspace=0.56)
    for ax, title, note in zip(axes, ('Workloads that the model has not seen', 'Prompts from datasets not seen before'),
                               ('Diamond: average. Dot: one of 14 workloads.', 'Diamond: Qwen3-14B. Dot: one of six other LLMs.')):
        ax.set_xlim(-1.5, 86)
        ax.set_xticks([0, 20, 40, 60], ['0', '20%', '40%', '60%'])
        ax.axvline(30, color=ORANGE, lw=1.6, ls=(0, (4, 2.5)), zorder=1)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('Median error of the predicted energy')
        ax.set_title(title, x=-0.508, pad=28)
        ax.text(-0.508, 1.045, note, transform=ax.transAxes, fontsize=SMALL, color=MUTED, va='bottom')
        ax.text(31.5, 1.0, 'our target', transform=ax.get_xaxis_transform(), fontsize=SMALL, color='#8A5A00', va='top')
    for i, (name, v) in enumerate(left):
        p = np.array(list(v['per_workload'].values()))
        axes[0].scatter(p[p <= 70], [i] * (p <= 70).sum(), s=24, color=BLUE, alpha=0.40, lw=0)
        for far in p[p > 70]:
            axes[0].annotate(f'{far:.0f}%', (86, i), xytext=(66, i), va='center', ha='left', fontsize=SMALL, color=BLUE, arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.2, shrinkA=1, shrinkB=0))
        mean = v['median_error_mean_over_workloads']
        axes[0].scatter([mean], [i], marker='D', s=70, color=BLUE, lw=0, zorder=3)
        axes[0].annotate(f'{mean:.0f}%', (mean, i), xytext=(0, 10), textcoords='offset points', ha='center', fontweight='bold', color=BLUE)
    for i, (name, k) in enumerate(right):
        p = {m: v[k]['median_ape'] for m, v in e.items()}
        axes[1].scatter([x for m, x in p.items() if m != 'Qwen3-14B'], [i] * (len(p) - 1), s=24, color=BLUE, alpha=0.40, lw=0)
        axes[1].scatter([p['Qwen3-14B']], [i], marker='D', s=70, color=BLUE, lw=0, zorder=3)
        own = p['Qwen3-14B']
        axes[1].annotate(f'{own:.1f}%' if own < 1 else f'{own:.0f}%', (own, i), xytext=(2 if own < 1 else 0, 10), textcoords='offset points',
                         ha='left' if own < 1 else 'center', fontweight='bold', color=BLUE)
    for ax, rows in zip(axes, (left, right)):
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.55, -0.95)
    return fig


def draw_all():
    style()
    d = settings_table()
    return {'header': header(d), 'method': method(), 'roadmap': roadmap(), 'result-1-workloads': workloads(d), 'result-2-settings': settings(d),
            'result-3-speed': speed(d), 'result-4-prompts': prompts(), 'result-5-predictor': predictor()}


if __name__ == '__main__':
    os.makedirs(IMAGES, exist_ok=True)
    for name, fig in draw_all().items():
        fig.savefig(f'{IMAGES}/{name}.png', facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f'docs/images/{name}.png')
