"""Numbers and figures of the term report (Section 2, preliminary studies A and C to F) that the other
scripts of this repository do not give.

Study A  R² of the latency model for 30 random splits.
Study C  How well input and output length explain the energy of seven LLMs.
Study D  Table 6, repeats, endless answers, Figure 2, saving against a configuration close to the default
         of vLLM, accuracy, Pareto front, attention kernels.
Study E  H1 for whole workloads and Figure 4: engine settings alone against input and output length.
Study F  H1 for single prompts: energy error per unseen dataset, for each of the seven LLMs.

Place this file in results/output-length-predictor-check/ and run it there. It reads
    roofline_stage1.json (written by roofline_stage1.py), ../stage1-qwen3-14b-knobs/stage1_master_table.csv,
    three tables in ../multi-model-bsc-benchmark/ and ../../roofline/reproduced_dataset.csv
and writes
    term_report_checks.json, term_report_fig2.png and term_report_fig4.png.
It needs numpy, pandas, scipy, scikit-learn and matplotlib, and takes about two minutes.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARK = f'{HERE}/../multi-model-bsc-benchmark'

# columns of the Stage 1 table
SETTINGS = ['attention_backend', 'compilation_mode', 'cudagraph_mode', 'quantization', 'kv_cache_dtype',
            'enable_prefix_caching', 'chunked_prefill_budget', 'max_num_seqs', 'block_size',
            'gpu_memory_utilization', 'speculative_method']
PER_TOKEN, PER_REQUEST, CUT = 'q14_mj_per_out_tok', 'q14_j_per_req', 'q14_num_length_capped'
TIME_PER_TOKEN, ACCURACY = 'q14_tpot_p50_ms', 'q14_task_accuracy'
SHARED = 'qmsum_shared_prefix'      # the workload with a shared prefix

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


# ---------------------------------------------------------------- study A
def study_a():
    """R² of a random forest (3-fold cross-validation) on 24 averaged configurations of Qwen3-14B."""
    runs = pd.read_csv(f'{HERE}/../../roofline/reproduced_dataset.csv')
    runs = runs[runs.model_name == 'Qwen3-14B']
    settings = ['batch_size', 'output_tokens', 'tp_degree', 'pp_degree', 'dp_degree', 'num_gpus']
    roofline = 'roofline_analytical_latency'
    g = runs.groupby(['task', 'config', 'workload', *settings, roofline], as_index=False).duration.mean()
    g['is_longbench'] = (g.task == 'Longbench').astype(float)
    variants = {'settings': settings, 'settings, roofline': settings + [roofline],
                'settings, workload': ['is_longbench'] + settings,
                'settings, workload, roofline': ['is_longbench'] + settings + [roofline]}

    def score(columns, seed):
        forest = RandomForestRegressor(random_state=42, n_jobs=-1)
        return cross_val_score(forest, g[columns], g.duration, cv=KFold(3, shuffle=True, random_state=seed), scoring='r2').mean()
    return dict(configurations=len(g), r2_seed_42={k: score(c, 42) for k, c in variants.items()},
                r2_median_of_30_splits={k: np.median([score(c, s) for s in range(30)]) for k, c in variants.items()})


# ---------------------------------------------------------------- study C
def r2(columns, y):
    x = np.column_stack([np.ones(len(y)), *columns])
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def study_c(single):
    batches = pd.read_csv(f'{BENCHMARK}/multi_model_per_dataset_batched.csv')
    answers = pd.read_csv(f'{BENCHMARK}/multi_model_per_prompt_batched.csv')
    explained = {}
    for llm, g in single.groupby('model_label'):
        b = batches[(batches.model_label == llm) & (batches.batch_size == 32)]
        explained[llm] = dict(prompts=len(g), one_by_one_output=r2([g.output_tokens], g.gpu_energy_j),
                              batches_output=r2([b.mean_output_tokens], b.gpu_j_per_request),
                              batches_input_and_output=r2([b.mean_input_tokens, b.mean_output_tokens], b.gpu_j_per_request))
    length = answers.pivot_table(index='dataset', columns='model_label', values='output_tokens')
    ratio = length.max(axis=1) / length.min(axis=1)
    return dict(r2=explained, longest_against_shortest_llm=dict(min=ratio.min(), max=ratio.max()))


# ---------------------------------------------------------------- study D
def load_stage1():
    d = pd.read_csv(f'{HERE}/../stage1-qwen3-14b-knobs/stage1_master_table.csv', keep_default_na=False)
    d = d[d.status == 'ok'].copy()
    for c in (PER_TOKEN, PER_REQUEST, CUT, TIME_PER_TOKEN, ACCURACY):
        d[c] = pd.to_numeric(d[c])
    d['endless'] = d[CUT].fillna(0) > 0       # at least one answer reached the token limit
    return d


def comparable(d, reference, config, workload):
    """Runs of a configuration, each with the median reference run of the same kind (with or without an endless answer)."""
    ref = d[(d.config_id == reference) & (d.dataset == workload)].groupby('endless')[PER_TOKEN].median()
    runs = d[(d.config_id == config) & (d.dataset == workload) & d.endless.isin(ref.index)]
    return runs[PER_TOKEN].to_numpy(), runs.endless.map(ref).to_numpy(float)


def single_settings(d, reference, workloads):
    """Figure 2: change (%) in energy per output token when one setting differs from the reference."""
    values = d.groupby('config_id')[SETTINGS].first().astype(str)
    rows = []
    for config in d[d.config_role.str.startswith('ofat_')].config_id.unique():
        differs = tuple((s, values.loc[config, s]) for s in SETTINGS if values.loc[config, s] != values.loc[reference, s])
        for w in workloads:
            run, ref = comparable(d, reference, config, w)
            rows.append(dict(config_id=config, label=LABELS.get(differs, str(differs)), workload=w,
                             change=100 * np.median(run / ref - 1) if len(run) else np.nan))
    return pd.DataFrame(rows)


def pareto_size(table):
    """Number of rows that no other row beats (all columns: lower is better)."""
    m = table.to_numpy()
    return sum(not any((o <= r).all() and (o < r).any() for o in m) for r in m)


def study_d(d):
    main = sorted(d[d.eval_split == 'train_lodo'].dataset.unique())
    held = sorted(set(d.dataset) - set(main))
    med = {c: d.groupby(['config_id', 'dataset'])[c].median().unstack() for c in (PER_TOKEN, PER_REQUEST, TIME_PER_TOKEN, ACCURACY)}
    reference = d[d.config_role == 'baseline'].config_id.iloc[0]
    complete = med[PER_TOKEN][main].dropna().index
    selected = med[PER_TOKEN].loc[complete, main].mean(axis=1).idxmin()
    less = lambda new, old: 100 * (1 - new / old)
    out = dict(measurements=len(d), pairs=len(d.groupby(['config_id', 'dataset'])), reference=reference, selected=selected)

    # Table 6 and the gain of the best configuration per workload, known only afterwards
    out['table_6'] = {}
    for split, workloads in (('main', main), ('held out', held)):
        for column in (PER_TOKEN, PER_REQUEST):
            t = med[column][workloads]
            best = t.min()
            out['table_6'][f'{split}, {column}'] = dict(
                reference=t.loc[reference].mean(), selected=t.loc[selected].mean(), best_per_workload=best.mean(),
                saving_selected=less(t.loc[selected].mean(), t.loc[reference].mean()),
                further_saving_of_means=less(best.mean(), t.loc[selected].mean()),
                further_saving_per_workload=less(best, t.loc[selected]).mean())

    # repeats and endless answers
    g = d.groupby(['config_id', 'dataset'])
    rep = pd.DataFrame(dict(n=g.size(), cv=100 * g[PER_TOKEN].std() / g[PER_TOKEN].mean(), counts=g[CUT].nunique())).query('n > 1')
    human = d[(d.config_id == reference) & (d.dataset == 'humaneval')].groupby('endless')[PER_TOKEN].median()
    out['repeats'] = dict(pairs=len(rep), median_cv=rep.cv.median(), cv_at_most_5=(rep.cv <= 5).sum(), cv_above_10=(rep.cv > 10).sum(),
                          cv_above_10_and_other_number_of_endless_answers=((rep.cv > 10) & (rep.counts > 1)).sum(),
                          humaneval_reference_without=human[False], humaneval_reference_with=human[True])

    # saving when only runs of the same kind are compared
    pairs = {w: comparable(d, reference, selected, w) for w in main}
    pairs = {w: p for w, p in pairs.items() if len(p[0])}
    mean = lambda values: np.mean(list(values))
    out['saving_of_comparable_runs'] = dict(
        workloads=len(pairs), comparable=less(mean(np.median(a) for a, _ in pairs.values()), mean(np.median(b) for _, b in pairs.values())),
        all_runs=less(med[PER_TOKEN].loc[selected, list(pairs)].mean(), med[PER_TOKEN].loc[reference, list(pairs)].mean()))

    # Figure 2
    single = single_settings(d, reference, main)
    out['figure_2'] = dict(points=len(single), left_out=single.change.isna().sum(),
                           change=single.groupby('label').change.agg(['median', 'min', 'max']).sort_values('median').to_dict('index'))

    # close to the default of vLLM: the reference with 128 parallel requests, without the shared-prefix workload
    near = single[single.label == '128 parallel requests'].config_id.iloc[0]
    eight = [w for w in main if w != SHARED]
    t = med[PER_TOKEN][eight]
    out['close_to_vllm_default'] = dict(configuration=near, saving=less(t.loc[selected].mean(), t.loc[near].mean()),
                                        per_workload=less(t.loc[selected], t.loc[near]).to_dict())

    # accuracy of the selected configuration, in points
    metric = d.groupby('dataset').q14_task_metric_name.first()
    text = metric[metric == 'rougeL_f1'].index
    right = metric.index.difference(text)
    change = 100 * (med[ACCURACY].loc[selected] - med[ACCURACY].loc[reference])
    low, high = stats.t.interval(0.95, len(right) - 1, loc=change[right].mean(), scale=stats.sem(change[right]))
    noise = 100 * med[ACCURACY][right].std().mean()         # between configurations, 100 prompts per workload
    out['accuracy'] = dict(right_or_wrong=change[right].mean(), interval_95=[low, high], rouge_l=change[text].mean(),
                           per_workload=change.to_dict(), prompts_needed_for_one_point=100 * (1.96 * np.sqrt(2) * noise) ** 2)

    # Pareto front of the configurations that ran all nine main workloads
    means = pd.DataFrame({c: med[c].loc[complete, main].mean(axis=1) for c in (PER_TOKEN, TIME_PER_TOKEN, ACCURACY)})
    means[ACCURACY] *= -1
    out['pareto'] = dict(configurations=len(means), energy_and_time=pareto_size(means[[PER_TOKEN, TIME_PER_TOKEN]]),
                         energy_time_and_accuracy=pareto_size(means))

    # attention kernels
    kernel = {k: single[single.label == k].config_id.iloc[0] for k in ('FlashInfer', 'Triton attention')}
    ratio = lambda c: 100 * (med[c].loc[kernel['FlashInfer'], main] / med[c].loc[kernel['Triton attention'], main] - 1).median()
    out['flashinfer_against_triton'] = dict(time_per_token=ratio(TIME_PER_TOKEN), energy_per_token=ratio(PER_TOKEN))
    return out, single


# ---------------------------------------------------------------- study E
def study_e(d):
    """H1 for whole workloads. Without input features, the prediction is the geometric mean energy of the
    other workloads with the same configuration. The other rows come from roofline_stage1.py."""
    g = d.groupby(['config_id', 'dataset'])[PER_REQUEST].median().reset_index()
    settings = {}
    for w in sorted(g.dataset.unique()):
        errors = []
        for _, row in g[g.dataset == w].iterrows():
            others = g[(g.config_id == row.config_id) & (g.dataset != w)][PER_REQUEST]
            if len(others):
                errors.append(abs(np.exp(np.log(others).mean()) / row[PER_REQUEST] - 1))
        settings[w] = 100 * np.median(errors)
    with open(f'{HERE}/roofline_stage1.json') as f:
        roofline = json.load(f)
    e = pd.DataFrame(dict(settings=settings, **{k: roofline[k]['per_workload'] for k in ('none', 'decider', 'true')}))
    out = dict(mean_error=e.mean().to_dict(), per_workload=e.to_dict('index'),
               input_length_better=(e.none < e.settings).sum(), wilcoxon_p=stats.wilcoxon(e.settings, e.none).pvalue)
    return out, e


# ---------------------------------------------------------------- study F
def prompt_errors(g):
    """Error (%) of every prompt when its whole dataset is left out. Same models as in length_to_energy.py."""
    g = g.reset_index(drop=True)
    features = [c for c in g if c.startswith(('mf_', 'dec_', 'nv_'))] + ['raw_prompt_tokens', 'chars_per_token', 'unique_token_ratio']
    cheap = [c for c in features if not c.startswith('dec_')]
    energy, tokens_out, tokens_in = (g[c].to_numpy(float) for c in ('gpu_energy_j', 'output_tokens', 'prompt_tokens'))
    pred = {k: np.zeros(len(g)) for k in ('no features', 'all features', 'without Decider', 'true length')}
    for name in g.dataset.unique():
        test = (g.dataset == name).to_numpy()
        train = ~test
        # energy = c0 + c1 * output tokens + c2 * input tokens, fitted on relative errors
        x = np.c_[np.ones(len(g)), tokens_out, tokens_in]
        coef = np.linalg.lstsq(x[train] / energy[train][:, None], np.ones(train.sum()), rcond=None)[0]
        pred['no features'][test] = np.median(energy[train])
        pred['true length'][test] = x[test] @ coef
        for key, columns in (('all features', features), ('without Decider', cheap)):
            model = HistGradientBoostingRegressor(loss='absolute_error', max_iter=150, learning_rate=0.06, random_state=0)
            length = np.exp(model.fit(g.loc[train, columns], np.log(tokens_out[train])).predict(g.loc[test, columns]))
            pred[key][test] = np.c_[np.ones(test.sum()), length, tokens_in[test]] @ coef
    return pd.DataFrame({k: 100 * np.abs(p / energy - 1) for k, p in pred.items()}).assign(dataset=g.dataset)


def holm(p):
    """Holm correction for several tests."""
    adjusted, highest = np.empty(len(p)), 0
    for rank, i in enumerate(np.argsort(p)):
        highest = max(highest, (len(p) - rank) * p[i])
        adjusted[i] = min(highest, 1)
    return adjusted


def study_f(single):
    out = {}
    for llm, g in single.groupby('model_label'):
        errors = prompt_errors(g)
        by_dataset = errors.groupby('dataset').median()
        test = {k: dict(better_datasets=(by_dataset[k] < by_dataset['no features']).sum(),
                        wilcoxon_p=stats.wilcoxon(by_dataset[k], by_dataset['no features']).pvalue) for k in ('all features', 'without Decider')}
        out[llm] = dict(prompts=len(errors), datasets=len(by_dataset), median_error=errors.drop(columns='dataset').median().to_dict(), **test)
    for k in ('all features', 'without Decider'):
        for llm, p in zip(out, holm([out[m][k]['wilcoxon_p'] for m in out])):
            out[llm][k]['wilcoxon_p_holm'] = p
    return out


# ---------------------------------------------------------------- figures
BLUE, GREY = '#0072B2', '#4D4D4D'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 8.4, 'axes.labelsize': 8.4, 'xtick.labelsize': 7.8, 'ytick.labelsize': 7.8, 'legend.fontsize': 7.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'savefig.bbox': 'tight', 'savefig.dpi': 300})


def figure_2(t):
    order = list(t.groupby('label').change.median().sort_values().index)
    fig, ax = plt.subplots(figsize=(5.9, 3.45))
    ax.axvspan(-10, 10, color='#EDEDED', lw=0, zorder=0)
    ax.axvline(0, color='#7F7F7F', lw=1.2, zorder=1)
    for x in (-50, 50, 100, 150, 200):
        ax.axvline(x, color='#D9D9D9', lw=0.6, zorder=0)
    for i, label in enumerate(order):
        y, v = len(order) - 1 - i, t[t.label == label].change.dropna().to_numpy()
        clear = abs(np.median(v)) > 10
        ax.scatter(v, [y] * len(v), s=13, color=BLUE if clear else '#8C8C8C', alpha=0.42, lw=0, zorder=2)
        ax.scatter([np.median(v)], [y], marker='D', s=38, color=BLUE if clear else GREY, lw=0, zorder=3)
    shared = t[(t.label == 'Prefix caching on') & (t.workload == SHARED)].change.iloc[0]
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


def figure_4(e):
    names = {'settings': 'Engine settings only', 'none': 'Input length and typical\noutput length',
             'decider': 'Input length and output\nlength estimated by Decider',
             'true': 'Input length and true output\nlength (known after the run)'}
    fig, ax = plt.subplots(figsize=(5.85, 2.35))
    for x in range(25, 251, 25):
        ax.axvline(x, color='#D9D9D9', lw=0.6, zorder=0)
    for i, key in enumerate(names):
        y, v = len(names) - 1 - i, e[key].to_numpy()
        ax.scatter(v, [y] * len(v), s=15, color=BLUE, alpha=0.42, lw=0, zorder=2, label=None if i else 'One unseen workload')
        ax.scatter([v.mean()], [y], marker='D', s=46, color=BLUE, lw=0, zorder=3, label=None if i else f'Average of {len(v)} workloads')
        ax.text(v.mean(), y + 0.27, f'{v.mean():.0f}%', ha='center', va='bottom')
    ax.set_yticks(range(len(names)), list(names.values())[::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 262)
    ax.set_ylim(-0.55, 3.75)
    ax.set_xticks(range(0, 251, 50))
    ax.set_xlabel('Median error of predicted energy per request (%, lower is better)')
    ax.legend(loc='lower right', bbox_to_anchor=(0.985, 0.03), frameon=True, facecolor='white', edgecolor='none',
              framealpha=1, handletextpad=0.4, borderpad=0.25, borderaxespad=0).set_zorder(1)
    fig.savefig(f'{HERE}/term_report_fig4.png')
    plt.close(fig)


# ---------------------------------------------------------------- run everything
def plain(x):
    """Rounded Python numbers for the JSON file."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    if isinstance(x, (int, np.integer)):
        return int(x)
    return float(f'{x:.4g}') if isinstance(x, (float, np.floating)) else x


if __name__ == '__main__':
    stage1 = load_stage1()
    prompts = pd.read_csv(f'{BENCHMARK}/multi_model_per_prompt_b1.csv')      # seven LLMs, prompts one by one
    prompts = prompts[prompts.gpu_energy_j > 0]
    d_values, fig2_points = study_d(stage1)
    e_values, fig4_points = study_e(stage1)
    figure_2(fig2_points)
    figure_4(fig4_points)
    result = plain(dict(study_A=study_a(), study_C=study_c(prompts), study_D=d_values, study_E=e_values, study_F=study_f(prompts)))
    with open(f'{HERE}/term_report_checks.json', 'w') as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
