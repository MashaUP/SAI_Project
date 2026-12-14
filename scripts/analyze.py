"""
Every table and figure of the report, from the evaluation CSVs in results/ and the TensorBoard logs
in runs/. Run it from the repository root once the evaluations are done:

    python scripts/analyze.py                      # everything, written to results/analysis/
    python scripts/analyze.py --reference e1       # full model the ablations are compared with
    python scripts/analyze.py --no-training        # skip the TensorBoard part (no runs/ folder)
    python scripts/analyze.py --budget 32          # same analysis with a 32-decision limit -> results/analysis_budget32/

Inputs
  results/<tag>_<setting>.csv   policy of runs/<tag> and the semantic baseline (scripts/eval_suite.py)
  results/<tag>_z<f>_<setting>.csv   the same policy with features zeroed at test time (zprior, zsem)
  results/baselines.csv, comm_*.csv, no_claims.csv   baseline-only files
  runs/<tag>/tb/events.*        training logs; the files of a resumed run are merged

Outputs (results/analysis/)
  summary.md                    all tables in Markdown plus the key paired comparisons
  tables/<name>.md, .tex        one file per table; LaTeX uses booktabs
  figures/<name>.pdf, .png      vector PDF for LaTeX, PNG for Markdown
  figures.tex                   figure environments with captions, for \\input in the report
  data/*.csv                    tidy data behind the figures (episodes, paired tests, training curves)

Statistics. Every planner runs the same episodes (same seed = same building, target and start
poses), so comparisons are paired by episode. For steps and SPL: mean difference per episode, 95%
bootstrap interval (percentile, 10,000 resamples) and a two-sided sign-flip permutation test on the
same mean (20,000 permutations), so interval and p-value always agree. For success: exact McNemar
test. p-values are Holm-corrected inside each family of comparisons (ablations vs the full model,
policies vs the semantic frontier, semantics checks, claims on vs off). A single mean carries a 95% t
interval, a success rate a Wilson interval. Failed episodes count with the step limit (128 decisions,
or --budget) and SPL 0.

Step budget. The policy has no notion of time, so stopping an episode at L decisions changes nothing
before L: an episode is a success within L if and only if it succeeded in at most L steps. --budget L
therefore recomputes every result for a tighter limit from the same files (checked against a real
evaluation with --max-steps 32: 100 of 100 episodes identical).

Semantics checks. Two test-time interventions on models trained with semantic features: zeroing the
features (files <tag>_zprior_*, <tag>_zsem_*, compared with <tag> on the same episodes) and shuffling
the room labels (settings shuffled / n2_shuffled, compared with ideal / n2 for the same planner: the
episodes are the same, only the room labels change).
The intervals are not adjusted for multiple comparisons, the p-values are. Wilcoxon signed-rank
p-values are also written to data/paired.csv. Random draws use a fixed seed.
"""
import argparse
import csv
import glob
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_suite import SETTINGS  # noqa: E402  one source of truth for the evaluation settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT_WIDTH = 6.3  # inches, A4 with 2.5 cm margins

# ----------------------------------------------------------------------------------------------
# Methods and settings
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Method:
    label: str        # tables and legends
    short: str        # compact axis labels
    color: str
    marker: str
    experiment: str


# Colors follow the method in every figure. Policies use the first categorical slots (validated
# order, adjacent pairs pass the colorblind checks), baselines stay gray so the learned models stand out.
METHODS = {
    'e1_pc': Method('Full model (RTX 5070 run)', 'Full', '#257de0', 'o', 'E1'),
    'e2a': Method('No prior', 'No prior', '#f47230', 's', 'E2a'),
    'e2b': Method('No prior, no rooms', 'No prior, no rooms', '#00b894', '^', 'E2b'),
    'e4': Method('Plain SAC critic', 'Plain critic', '#f2a600', 'D', 'E4'),
    'e1': Method('Full model (Colab run)', 'Full (Colab)', '#008a17', 'v', 'E1'),
    'semantic': Method('Semantic frontier', 'Semantic frontier', '#5c5c5c', 'p', 'baseline'),
    'nearest': Method('Nearest frontier', 'Nearest frontier', '#a0a0a0', 'h', 'baseline'),
    'semantic_noclaims': Method('Semantic frontier, no claims', 'Semantic, no claims', '#5c5c5c', 'p', 'baseline'),
    'nearest_noclaims': Method('Nearest frontier, no claims', 'Nearest, no claims', '#a0a0a0', 'h', 'baseline'),
}
SPARE = [('#6a4ce2', '8'), ('#ee7fac', '<'), ('#ec4647', '>')]  # runs not listed above
# test-time variants of a trained model: <tag>_z<what>, features zeroed at evaluation
TEST_VARIANTS = {'zprior': ('prior zeroed at test', '#ee7fac', '<'),
                 'zsem': ('prior and rooms zeroed at test', '#ec4647', '>'),
                 'zroom': ('rooms zeroed at test', '#9c6b30', 'p')}
ABLATIONS = ['e2a', 'e2b', 'e4']
BASELINES = ['semantic', 'nearest']

# How each run was trained, for the training table (edit if a run is redone elsewhere)
RUN_INFO = {
    'e1': 'Colab T4, batch 256',
    'e1_pc': 'RTX 5070 Laptop, batch 128',
    'e2a': 'RTX 5070 Laptop, batch 128',
    'e2b': 'RTX 5070 Laptop, batch 128',
    'e4': 'RTX 5070 Laptop, batch 128',
}

SETTING_LABEL = {
    'ideal': 'Ideal, 4 robots',
    'n2': '2 robots',
    'n8': '8 robots',
    'range20': '20 m comm. range',
    'drop05_delay2': '50% drops, 2-step delay',
    'noise_fusion': 'Noisy semantics, fusion',
    'noise_nofusion': 'Noisy semantics, no fusion',
    'comm_noise': 'Drops, delay and noise',
    'shuffled': 'Shuffled room labels, 4 robots',
    'n2_shuffled': 'Shuffled room labels, 2 robots',
}
SHUFFLED = {'shuffled': 'ideal', 'n2_shuffled': 'n2'}  # shuffled setting -> the same episodes, true labels
TEAM_SETTINGS = {2: 'n2', 4: 'ideal', 8: 'n8'}
METRIC = {'success': 'Success rate', 'spl': 'SPL', 'steps': 'Steps to find the target'}


def test_variant(name):
    """(base tag, variant) for a test-time variant such as e1_pc_zsem, else None."""
    m = re.fullmatch(r'(.+)_(' + '|'.join(TEST_VARIANTS) + ')', name)
    return (m.group(1), m.group(2)) if m else None


def method(name):
    if name not in METHODS:
        tv = test_variant(name)
        if tv and tv[0] in METHODS:
            what, color, marker = TEST_VARIANTS[tv[1]]
            base = METHODS[tv[0]]
            METHODS[name] = Method(f'{base.label}, {what}', f'{base.short}, {what}', color, marker,
                                   f'{base.experiment}, test')
        else:
            color, marker = SPARE[len([m for m in METHODS if m not in METHODS_BUILTIN]) % len(SPARE)]
            METHODS[name] = Method(name, name, color, marker, name)
    return METHODS[name]


METHODS_BUILTIN = set(METHODS)

# ----------------------------------------------------------------------------------------------
# Loading the evaluation results
# ----------------------------------------------------------------------------------------------

FLAG_TO_FIELD = {'--n-agents': ('n_agents', int), '--comm-range': ('comm_range', float),
                 '--comm-drop': ('comm_drop', float), '--comm-delay': ('comm_delay', int),
                 '--room-noise': ('room_noise', float), '--obj-fn': ('obj_fn', float), '--obj-fp': ('obj_fp', float)}
DEFAULT_PARAMS = {'n_agents': 4, 'comm_range': None, 'comm_drop': 0.0, 'comm_delay': 0, 'room_noise': 0.0,
                  'obj_fn': 0.0, 'obj_fp': 0.0, 'semantic_fusion': True, 'fov': 120.0, 'sensor_range': 10.0,
                  'room_shuffle': False, 'max_steps': 128}
BOOLEAN_FLAGS = {'--no-fusion': ('semantic_fusion', False), '--shuffle-rooms': ('room_shuffle', True)}


def setting_params(cli):
    """Episode parameters of an eval_suite setting, from its evaluate.py arguments."""
    params = dict(DEFAULT_PARAMS)
    i = 0
    while i < len(cli):
        if cli[i] in BOOLEAN_FLAGS:
            field, value = BOOLEAN_FLAGS[cli[i]]
            params[field] = value
            i += 1
            continue
        field, cast = FLAG_TO_FIELD[cli[i]]
        params[field] = cast(cli[i + 1])
        i += 2
    return params


SETTING_PARAMS = {name: setting_params(cli) for name, (_, cli) in SETTINGS.items()}


def row_params(row):
    num = lambda k, cast=float: cast(float(row[k])) if row.get(k, '') not in ('', 'None') else None
    return {'n_agents': num('n_agents', int), 'comm_range': num('comm_range'), 'comm_drop': num('comm_drop'),
            'comm_delay': num('comm_delay', int), 'room_noise': num('room_noise'), 'obj_fn': num('obj_fn'),
            'obj_fp': num('obj_fp'), 'semantic_fusion': row.get('semantic_fusion', 'True') == 'True',
            'fov': num('fov'), 'sensor_range': num('sensor_range'),
            # columns added on 14 December; older files are unshuffled runs with the 128-step limit
            'room_shuffle': row.get('room_shuffle', 'False') == 'True',
            'max_steps': num('max_steps', int) or 128}


def setting_of(row):
    p = row_params(row)
    for name, ref in SETTING_PARAMS.items():
        if all(p[k] == ref[k] or (isinstance(ref[k], float) and p[k] is not None and abs(p[k] - ref[k]) < 1e-9)
               for k in ref):
            return name
    return None


NUMERIC = ('success', 'spl', 'steps', 'makespan_dist', 'total_dist', 'reach_dist', 'optimal_dist',
           'first_seen_step', 'explored_rate', 'belief_divergence', 'cells_sent', 'messages_sent')


class Results:
    """Episodes indexed by method, setting and source file: data[(method, setting)][source][map] = row."""

    def __init__(self, results_dir, budget=None):
        self.data = {}
        self.tags = []
        self.skipped = []
        self.unknown_setting = 0
        self.budget = budget
        files = []
        for path in sorted(glob.glob(os.path.join(results_dir, '*.csv'))):
            with open(path, newline='') as f:
                rows = list(csv.DictReader(f))
            if rows and 'planner' in rows[0]:
                files.append((os.path.basename(path)[:-4], rows))
        # baseline-only files first: they hold the reference copy of the baseline episodes
        files.sort(key=lambda f: any(r['planner'] == 'policy' for r in f[1]))
        for stem, rows in files:
            self.load(stem, rows)
        self.check_duplicates()

    @staticmethod
    def tag_of(stem):
        for name in sorted(SETTINGS, key=len, reverse=True):
            if stem.endswith('_' + name) and len(stem) > len(name) + 1:
                return stem[:-len(name) - 1]
        return None

    def load(self, stem, rows):
        tag = self.tag_of(stem) if any(r['planner'] == 'policy' for r in rows) else None
        if tag and tag not in self.tags:
            self.tags.append(tag)
        for r in rows:
            planner = r['planner']
            if planner == 'policy':
                if tag is None:
                    self.skipped.append(stem)
                    continue
                name = tag
            else:
                name = planner + ('_noclaims' if stem.startswith('no_claims') else '')
            setting = setting_of(r)
            if setting is None:
                self.unknown_setting += 1
                continue
            row = {k: float(r[k]) if r.get(k, '') not in ('', 'None') else np.nan for k in NUMERIC}
            if self.budget:
                # exact: the trajectory before the limit does not depend on the limit
                if not (row['success'] > 0.5 and row['steps'] <= self.budget):
                    row['success'], row['spl'] = 0.0, 0.0
                row['steps'] = min(row['steps'], self.budget)
            self.data.setdefault((name, setting), {}).setdefault(stem, {})[int(r['map'])] = row

    def check_duplicates(self):
        """The same baseline episode stored in several files must be identical (same platform)."""
        self.conflicts = []
        for (name, setting), by_source in self.data.items():
            sources = list(by_source)
            for other in sources[1:]:
                a, b = by_source[sources[0]], by_source[other]
                common = set(a) & set(b)
                diff = [m for m in common if any(a[m][k] != b[m][k] for k in ('success', 'steps', 'spl'))]
                if diff:
                    self.conflicts.append((name, setting, sources[0], other, len(diff), len(common)))

    def get(self, name, setting, prefer=None):
        """Episodes {map: row} of a method in a setting; prefer a given source file when it has them."""
        by_source = self.data.get((name, setting))
        if not by_source:
            return {}
        if prefer in by_source:
            return by_source[prefer]
        return next(iter(by_source.values()))

    def source(self, name, setting):
        by_source = self.data.get((name, setting))
        return next(iter(by_source)) if by_source else None

    def has(self, name, setting):
        return bool(self.data.get((name, setting)))

    def policies(self):
        return [t for t in self.tags if any(self.has(t, s) for s in SETTINGS)]


# ----------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float(np.mean(x)) if n else np.nan, np.nan
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(half)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def describe(episodes):
    """Mean of every metric with its 95% interval."""
    rows = list(episodes.values())
    if not rows:
        return None
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    succ = col('success')
    out = {'n': len(rows), 'success': wilson(int(succ.sum()), len(succ))}
    for k in ('spl', 'steps', 'total_dist', 'explored_rate'):
        out[k] = mean_ci(col(k))
    out['median_steps'] = float(np.median(col('steps')))
    out['q_steps'] = (float(np.percentile(col('steps'), 25)), float(np.percentile(col('steps'), 75)))
    return out


def wilcoxon_p(d):
    d = np.asarray(d, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def mcnemar_p(a, b):
    """Exact McNemar test on paired successes."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    if only_a + only_b == 0:
        return 1.0
    return float(stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)


N_BOOT = 10_000
N_PERM = 20_000


def mean_difference(d, seed=0):
    """Mean of paired differences: 95% percentile bootstrap interval and two-sided sign-flip permutation p."""
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    mean = float(d.mean())
    boot = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    flips = rng.choice([-1.0, 1.0], size=(N_PERM, len(d))) @ np.abs(d) / len(d)
    p = (np.sum(np.abs(flips) >= abs(mean) - 1e-12) + 1) / (N_PERM + 1)
    return mean, float(lo), float(hi), float(min(1.0, p))


def paired(ep_a, ep_b):
    """a - b per episode, on the maps both have."""
    common = sorted(set(ep_a) & set(ep_b))
    if len(common) < 2:
        return None
    out = {'n': len(common)}
    for k in ('steps', 'spl', 'total_dist'):
        d = np.array([ep_a[m][k] - ep_b[m][k] for m in common])
        mean, lo, hi, p = mean_difference(d)
        out[k] = {'mean': mean, 'lo': lo, 'hi': hi, 'p': p, 'p_wilcoxon': wilcoxon_p(d),
                  'less': float(np.mean(d < 0)), 'equal': float(np.mean(d == 0)), 'more': float(np.mean(d > 0))}
    sa = np.array([ep_a[m]['success'] for m in common]) > 0.5
    sb = np.array([ep_b[m]['success'] for m in common]) > 0.5
    out['success'] = {'mean': float(sa.mean() - sb.mean()), 'p': mcnemar_p(sa, sb),
                      'only_a': int(np.sum(sa & ~sb)), 'only_b': int(np.sum(~sa & sb))}
    return out


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


# ----------------------------------------------------------------------------------------------
# Number formatting and table output
# ----------------------------------------------------------------------------------------------


def f_pm(mean_half, d):
    mean, half = mean_half
    return f'{mean:.{d}f} ± {half:.{d}f}' if np.isfinite(half) else f'{mean:.{d}f}'


def f_rate(w):
    p, lo, hi = w
    return f'{100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]'


def signed(x, d):
    text = f'{x:+.{d}f}'
    return text[1:] if float(text) == 0 else text  # no "-0.0" or "+0.0"


def f_diff(c, d):
    return f'{signed(c["mean"], d)} [{signed(c["lo"], d)}, {signed(c["hi"], d)}]'


def lower_first(text):
    return text[:1].lower() + text[1:]


def f_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


TEX_PREAMBLE = '\\usepackage{booktabs, graphicx, makecell, adjustbox}'


def tex_cell(text):
    text = str(text).replace('\\', '\\textbackslash{}')
    text = text.replace('%', '\\%').replace('_', '\\_').replace('&', '\\&').replace('#', '\\#')
    text = text.replace('±', '$\\pm$').replace('<0.001', '$<$0.001').replace('Δ', '$\\Delta$').replace('α', '$\\alpha$')
    text = re.sub(r'(?<![\w$])([+-])(?=\d)', lambda m: '$' + m.group(1) + '$', text)  # signs of numbers
    return text


def tex_body_cell(text, align):
    """A value with an interval goes on two lines, the interval smaller, so wide tables fit the page."""
    m = re.fullmatch(r'(\S+) (\[.+\])', str(text))
    if m:
        return f'\\makecell[{align}]{{{tex_cell(m.group(1))}\\\\\\scriptsize {tex_cell(m.group(2))}}}'
    return tex_cell(text)


def tex_header_cell(text, align):
    parts = str(text).split('\n')
    if len(parts) == 1:
        return tex_cell(text)
    return f'\\makecell[{align}]{{' + '\\\\{}'.join(tex_cell(p) for p in parts) + '}'  # {}: "[" is not a \\\\ option


class Tables:
    def __init__(self, out_dir):
        self.dir = os.path.join(out_dir, 'tables')
        os.makedirs(self.dir, exist_ok=True)
        self.markdown = []
        self.names = []

    def write(self, name, caption, header, rows, note='', groups=None):
        """groups: list of (title, rows) to print rows in labelled blocks; otherwise rows is used."""
        blocks = groups or [(None, rows)]
        md = [f'### {caption}', '', '| ' + ' | '.join(h.replace('\n', ' ') for h in header) + ' |',
              '|' + '---|' * len(header)]
        for title, block in blocks:
            if title:
                md.append(f'| **{title}** |' + ' |' * (len(header) - 1))
            md += ['| ' + ' | '.join(map(str, r)) + ' |' for r in block]
        if note:
            md += ['', note]
        md_text = '\n'.join(md) + '\n'
        with open(os.path.join(self.dir, name + '.md'), 'w', encoding='utf-8') as f:
            f.write(md_text)
        self.markdown.append(md_text)
        self.names.append(name)

        body = [r for _, block in blocks for r in block]
        number = re.compile(r'[<+-]?[\d.,]+%?( ± [\d.,]+)?( / [\d.,]+)*%?( \[.*\])?')
        is_text = lambda j: sum(not number.fullmatch(str(r[j])) for r in body if str(r[j]) not in ('', '-')) > len(body) / 2
        align = 'l' + ''.join('l' if is_text(j) else 'r' for j in range(1, len(header)))
        tex = ['\\begin{table}[htbp]', '  \\centering', '  \\footnotesize', '  \\setlength{\\tabcolsep}{4pt}',
               f'  \\caption{{{tex_cell(caption)}}}', f'  \\label{{tab:{name}}}',
               '  \\begin{adjustbox}{max width=\\linewidth}', f'  \\begin{{tabular}}{{{align}}}', '    \\toprule',
               '    ' + ' & '.join(tex_header_cell(h, a) for h, a in zip(header, align)) + ' \\\\', '    \\midrule']
        for i, (title, block) in enumerate(blocks):
            if title:
                if i:
                    tex.append('    \\midrule')
                tex.append(f'    \\multicolumn{{{len(header)}}}{{l}}{{\\textit{{{tex_cell(title)}}}}} \\\\')
            tex += ['    ' + ' & '.join(tex_body_cell(c, a) for c, a in zip(r, align)) + ' \\\\' for r in block]
        tex += ['    \\bottomrule', '  \\end{tabular}', '  \\end{adjustbox}']
        if note:
            tex.append(f'  \\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {tex_cell(note)}}}')
        tex.append('\\end{table}')
        with open(os.path.join(self.dir, name + '.tex'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(tex) + '\n')
        print(f'  table  {name}')


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------

INK = '#191919'
INK_2 = '#5f5f5f'
RULE = '#c8c8c8'
GRID = '#ececec'


def setup_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'axes.titlepad': 6, 'axes.labelsize': 8, 'axes.labelcolor': INK_2,
        'axes.edgecolor': RULE, 'axes.linewidth': 0.7, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': 0.7, 'grid.linestyle': '-',
        'xtick.color': INK_2, 'ytick.color': INK_2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.major.size': 2.5, 'ytick.major.size': 0,
        'text.color': INK, 'legend.frameon': False, 'legend.fontsize': 7.5, 'legend.handlelength': 1.8,
        'lines.linewidth': 1.6, 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round',
        'savefig.dpi': 220, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    return plt


class Figures:
    def __init__(self, out_dir):
        self.plt = setup_matplotlib()
        self.dir = os.path.join(out_dir, 'figures')
        os.makedirs(self.dir, exist_ok=True)
        self.entries = []

    def save(self, fig, name, caption):
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(self.dir, f'{name}.{ext}'))
        self.plt.close(fig)
        self.entries.append((name, caption))
        print(f'  figure {name}')

    def write_tex(self, out_dir, table_names):
        """figures.tex (figure environments) and appendix.tex (every table and figure), paths via \\analysisdir."""
        head = ['% Generated by scripts/analyze.py.', f'% Preamble: {TEX_PREAMBLE}',
                '% Paths are relative to \\analysisdir (default analysis/): \\newcommand{\\analysisdir}{path/to/analysis/}',
                '\\providecommand{\\analysisdir}{analysis/}', '']
        figs = []
        for name, caption in self.entries:
            figs += ['\\begin{figure}[htbp]', '  \\centering',
                     f'  \\includegraphics[width=\\linewidth]{{\\analysisdir figures/{name}.pdf}}',
                     f'  \\caption{{{tex_cell(caption)}}}', f'  \\label{{fig:{name}}}', '\\end{figure}', '']
        with open(os.path.join(out_dir, 'figures.tex'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(head + figs))
        tables = [f'\\input{{\\analysisdir tables/{t}}}' for t in table_names]
        with open(os.path.join(out_dir, 'appendix.tex'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(head + tables + ['\\clearpage', ''] + figs))


def interval_marks(ax, y, mean, lo, hi, m, horizontal=True, hollow=False, size=5.5, zorder=3):
    """A point with its 95% interval: 2 px line in the method color, marker with a white ring."""
    face = 'white' if hollow else m.color
    if horizontal:
        ax.plot([lo, hi], [y, y], color=m.color, lw=1.6, solid_capstyle='round', zorder=zorder)
        ax.plot([mean], [y], marker=m.marker, ms=size, mfc=face, mec='white' if not hollow else m.color,
                mew=1.0 if not hollow else 1.4, color=m.color, zorder=zorder + 1, ls='none')
    else:
        ax.plot([y, y], [lo, hi], color=m.color, lw=1.6, solid_capstyle='round', zorder=zorder)
        ax.plot([y], [mean], marker=m.marker, ms=size, mfc=face, mec='white' if not hollow else m.color,
                mew=1.0 if not hollow else 1.4, color=m.color, zorder=zorder + 1, ls='none')


def zero_line(ax, horizontal=True):
    (ax.axvline if horizontal else ax.axhline)(0, color='#8c8c8c', lw=0.9, zorder=1)


def legend_handles(names, line=False):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=METHODS[n].color, marker=METHODS[n].marker, ms=5, mec='white', mew=0.8,
                   lw=1.6 if line else 0, label=METHODS[n].short) for n in names]


def row_axis(axes, labels, headers=()):
    """Categorical y axis shared by a row of panels, top to bottom; header rows in bold."""
    from matplotlib.ticker import MaxNLocator
    ax = axes[0]
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    for a in axes:
        a.grid(axis='y', visible=False)
        a.grid(axis='x', visible=True)
        a.xaxis.set_major_locator(MaxNLocator(5))
    for a in axes[1:]:
        a.tick_params(axis='y', length=0)
    for tick, text in zip(ax.get_yticklabels(), labels):
        if text in headers:
            tick.set_fontweight('bold')
            tick.set_color(INK)


# ----------------------------------------------------------------------------------------------
# The analysis
# ----------------------------------------------------------------------------------------------


class Analysis:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.limit = args.budget or 128
        self.res = Results(args.results, budget=args.budget)
        self.tables = Tables(self.out)
        self.figs = Figures(self.out)
        self.paired_rows = []  # every paired test, for data/paired.csv
        self.cmp = {}
        all_policies = self.res.policies()
        for t in sorted(all_policies, key=lambda t: test_variant(t) is not None):  # bases before variants
            method(t)
        # test-time variants (features zeroed at evaluation) are analysed apart from trained models
        self.variants = [t for t in all_policies if test_variant(t)]
        self.policies = [t for t in all_policies if t not in self.variants]
        self.ref = args.reference or ('e1_pc' if self.res.has('e1_pc', 'ideal') else 'e1')
        self.ablations = [t for t in ABLATIONS if t in self.policies and t != self.ref]
        others = [t for t in self.policies if t not in ABLATIONS and t not in ('e1', 'e1_pc')]
        self.ablations += others  # any new run is treated as a variant of the full model
        self.main = [t for t in [self.ref] + self.ablations if t in self.policies]
        self.full = [t for t in ('e1_pc', 'e1') if t in self.policies]
        if self.ref in self.full:
            self.full = [self.ref] + [t for t in self.full if t != self.ref]

    # -- paired comparisons --------------------------------------------------------------------

    def compare(self, a, b, setting):
        """Paired a - b; a baseline is taken from the policy's own file when possible (same platform)."""
        src = self.res.source(a, setting) if a in self.policies else None
        return paired(self.res.get(a, setting, prefer=src), self.res.get(b, setting, prefer=src))

    def semantics_comparisons(self):
        """Test-time checks: (kind, method, setting) -> paired comparison.
        zeroed: variant - its trained model, same setting. shuffled: shuffled labels - true labels,
        same planner and same episodes."""
        out = {}
        for v in self.variants:
            base = test_variant(v)[0]
            for setting in SETTINGS:
                if self.res.has(v, setting) and self.res.has(base, setting):
                    out[('zeroed', v, setting)] = paired(self.res.get(v, setting), self.res.get(base, setting))
        for name in self.policies + BASELINES:
            for shuffled, normal in SHUFFLED.items():
                if self.res.has(name, shuffled) and self.res.has(name, normal):
                    out[('shuffled', name, normal)] = paired(self.res.get(name, shuffled), self.res.get(name, normal))
        return out

    def compute_comparisons(self):
        """Every paired comparison once, Holm-corrected per family and per metric."""
        fam = {'ablation': {}, 'policy_vs_semantic': {}, 'claims': {}, 'semantics': self.semantics_comparisons()}
        for setting in SETTINGS:
            for name in self.ablations:
                if self.res.has(name, setting) and self.res.has(self.ref, setting):
                    fam['ablation'][(name, setting)] = self.compare(name, self.ref, setting)
            for name in self.policies:
                if self.res.has(name, setting) and self.res.has('semantic', setting):
                    fam['policy_vs_semantic'][(name, setting)] = self.compare(name, 'semantic', setting)
            for name in BASELINES:
                if self.res.has(name + '_noclaims', setting) and self.res.has(name, setting):
                    fam['claims'][(name, setting)] = paired(self.res.get(name + '_noclaims', setting),
                                                            self.res.get(name, setting))
        for family, comps in fam.items():
            comps = {k: c for k, c in comps.items() if c}
            fam[family] = comps
            for k in ('steps', 'spl', 'success'):
                keys = list(comps)
                for key, p in zip(keys, holm([comps[key][k]['p'] for key in keys]) if keys else []):
                    comps[key][k]['p_holm'] = float(p)
            for key, c in comps.items():
                if family == 'semantics':
                    kind, name, setting = key
                    a = name if kind == 'zeroed' else f'{name} (shuffled labels)'
                    b = test_variant(name)[0] if kind == 'zeroed' else name
                else:
                    name, setting = key
                    a = name + '_noclaims' if family == 'claims' else name
                    b = {'ablation': self.ref, 'policy_vs_semantic': 'semantic', 'claims': name}[family]
                for k in ('steps', 'spl', 'success'):
                    self.paired_rows.append({
                        'family': family, 'a': a, 'b': b, 'setting': setting, 'metric': k, 'n': c['n'],
                        'mean_diff': c[k]['mean'], 'ci_low': c[k].get('lo', ''), 'ci_high': c[k].get('hi', ''),
                        'p': c[k]['p'], 'p_holm': c[k]['p_holm'], 'p_wilcoxon': c[k].get('p_wilcoxon', ''),
                        'share_a_lower': c[k].get('less', ''), 'share_equal': c[k].get('equal', ''),
                        'share_a_higher': c[k].get('more', '')})
        self.cmp = fam

    def key_comparisons(self):
        """One line per headline comparison, for summary.md."""
        lines = []
        for (name, setting), c in self.cmp['ablation'].items():
            lines.append(f'{METHODS[name].label} vs {lower_first(METHODS[self.ref].label)}, {SETTING_LABEL[setting]}: '
                         f'steps {f_diff(c["steps"], 1)} (p {f_p(c["steps"]["p_holm"])}), '
                         f'SPL {f_diff(c["spl"], 3)} (p {f_p(c["spl"]["p_holm"])})')
        for (kind, name, setting), c in self.cmp['semantics'].items():
            what = (lower_first(METHODS[name].label) + ' vs trained features' if kind == 'zeroed'
                    else f'{METHODS[name].label}, shuffled room labels vs true labels')
            lines.append(f'{what[:1].upper() + what[1:]}, {SETTING_LABEL[setting]}: steps {f_diff(c["steps"], 1)} '
                         f'(p {f_p(c["steps"]["p_holm"])}), SPL {f_diff(c["spl"], 3)} (p {f_p(c["spl"]["p_holm"])}), '
                         f'success {signed(100 * c["success"]["mean"], 0)} pp')
        for (name, setting), c in self.cmp['policy_vs_semantic'].items():
            if name in self.full:
                s = c['steps']
                lines.append(f'{METHODS[name].label} vs semantic frontier, {SETTING_LABEL[setting]}: steps '
                             f'{f_diff(s, 1)} (p {f_p(s["p_holm"])}, fewer steps in {100 * s["less"]:.0f}% of '
                             f'episodes), SPL {f_diff(c["spl"], 3)} (p {f_p(c["spl"]["p_holm"])})')
        return lines

    # -- tables ---------------------------------------------------------------------------------

    def table_overview(self):
        header = ['Method', 'Exp.', 'Success\n[95% CI]', 'SPL', 'Steps', 'Median steps\n[IQR]', 'Team\ndistance (m)']
        rows = []
        order = self.main + [t for t in self.full if t not in self.main] + BASELINES
        for name in order:
            d = describe(self.res.get(name, 'ideal'))
            if d is None:
                continue
            m = METHODS[name]
            rows.append([m.label, m.experiment if m.experiment != 'baseline' else '-', f_rate(d['success']),
                         f_pm(d['spl'], 3), f_pm(d['steps'], 1),
                         f'{d["median_steps"]:.0f} [{d["q_steps"][0]:.0f}, {d["q_steps"][1]:.0f}]',
                         f_pm(d['total_dist'], 0)])
        if rows:
            self.tables.write('overview_ideal', 'Test results, 4 robots, ideal channel (100 test maps)', header, rows,
                              note='Mean ± half-width of the 95% t interval. Steps: decisions until a robot reaches '
                                   f'the target ({self.limit} when it fails). Team distance: path length summed over robots.')

    def table_ablations(self):
        if not self.cmp['ablation']:
            print('  (no ablation results yet: table ablations skipped)')
            return
        header = ['Method', 'Success', 'SPL', 'Steps', 'Δ steps vs full\n[95% CI]', 'p', 'Δ SPL vs full\n[95% CI]', 'p']
        groups = []
        for setting in SETTINGS:
            if not any((n, setting) in self.cmp['ablation'] for n in self.ablations):
                continue
            rows = []
            for name in [self.ref] + self.ablations:
                d = describe(self.res.get(name, setting))
                if d is None:
                    continue
                cells = [METHODS[name].label, f'{100 * d["success"][0]:.0f}%', f'{d["spl"][0]:.3f}', f'{d["steps"][0]:.1f}']
                c = self.cmp['ablation'].get((name, setting))
                if name == self.ref:
                    rows.append(cells + ['reference', '', '', ''])
                elif c:
                    rows.append(cells + [f_diff(c['steps'], 1), f_p(c['steps']['p_holm']), f_diff(c['spl'], 3),
                                         f_p(c['spl']['p_holm'])])
            groups.append((SETTING_LABEL[setting], rows))
        self.tables.write('ablations', f'Ablations against the {lower_first(METHODS[self.ref].label)}, paired by episode',
                          header, None, groups=groups,
                          note='Δ = ablation - full model on the same episode; negative steps and positive SPL favour '
                               'the ablation. 95% bootstrap interval; p: sign-flip permutation test on the mean, '
                               'Holm-corrected over all ablation comparisons. All models are trained with 4 robots, '
                               'an ideal channel and noise-free semantics; every other setting is zero-shot.')

    def table_policy_vs_semantic(self):
        if not self.cmp['policy_vs_semantic']:
            return
        header = ['Exp.', 'Setting', 'Δ steps\n[95% CI]', 'p', 'Fewer / equal /\nmore steps', 'Δ SPL\n[95% CI]', 'p',
                  'Δ success\n(pp)']
        groups = {}
        for name in self.main + [t for t in self.full if t not in self.main]:
            for setting in SETTINGS:
                c = self.cmp['policy_vs_semantic'].get((name, setting))
                if not c:
                    continue
                s = c['steps']
                groups.setdefault(METHODS[name].label, []).append(
                    [METHODS[name].experiment, SETTING_LABEL[setting], f_diff(s, 1), f_p(s['p_holm']),
                     f'{100 * s["less"]:.0f} / {100 * s["equal"]:.0f} / {100 * s["more"]:.0f}%', f_diff(c['spl'], 3),
                     f_p(c['spl']['p_holm']), signed(100 * c['success']['mean'], 0)])
        self.tables.write('policy_vs_semantic', 'Learned policies against the semantic frontier baseline, paired by '
                          'episode', header, None, groups=list(groups.items()),
                          note='Δ = policy - semantic frontier on the same episode, 95% bootstrap interval. p: '
                               'sign-flip permutation test on the mean, Holm-corrected over all policy vs semantic '
                               'comparisons. Fewer / equal / more: share of episodes in which the policy needs fewer, '
                               'as many or more steps.')

    def table_semantics_check(self):
        comps = self.cmp.get('semantics', {})
        if not comps:
            return
        header = ['Planner', 'Change at test time', 'Robots', 'Steps\nbefore', 'Steps\nafter', 'Δ steps\n[95% CI]', 'p',
                  'Δ SPL\n[95% CI]', 'p', 'Δ success\n(pp)']
        zeroed, shuffled = [], []
        for (kind, name, setting), c in comps.items():
            if kind == 'zeroed':
                base, what = test_variant(name)
                before, after = self.res.get(base, setting), self.res.get(name, setting)
                planner, change = METHODS[base].label, TEST_VARIANTS[what][0].replace(' at test', '')
            else:
                shuffled_setting = next(k for k, v in SHUFFLED.items() if v == setting)
                before, after = self.res.get(name, setting), self.res.get(name, shuffled_setting)
                planner, change = METHODS[name].label, 'room labels shuffled'
            row = [planner, change, str(SETTING_PARAMS[setting]['n_agents']), f'{describe(before)["steps"][0]:.1f}',
                   f'{describe(after)["steps"][0]:.1f}', f_diff(c['steps'], 1), f_p(c['steps']['p_holm']),
                   f_diff(c['spl'], 3), f_p(c['spl']['p_holm']), signed(100 * c['success']['mean'], 0)]
            (zeroed if kind == 'zeroed' else shuffled).append(row)
        groups = [(t, r) for t, r in (('Semantic features zeroed at test, same trained model', zeroed),
                                      ('Room labels shuffled at test, same episodes', shuffled)) if r]
        self.tables.write('semantics_check', 'Does the policy use the semantics? Test-time checks, paired by episode',
                          header, None, groups=groups,
                          note='Δ = after - before on the same episode, 95% bootstrap interval; p: sign-flip permutation '
                               'test, Holm-corrected over the table. Zeroed: the prior (relevance, semantic utility) and, '
                               'with rooms, the room one-hot are set to zero for a model trained with them. Shuffled: every '
                               'non-corridor room type is replaced by another one, so objects are no longer in the rooms '
                               'the prior expects; building, objects, target and start poses are unchanged.')

    def table_success_budget(self, budgets=(16, 24, 32, 48, 64, 128)):
        """Success rate if the episode limit were L decisions, for several L (exact, see the docstring)."""
        if self.args.budget:
            return
        names = self.main + [t for t in self.full if t not in self.main] + BASELINES
        header = ['Method'] + [f'{b} steps' for b in budgets]
        groups = []
        for setting in ('ideal', 'n2', 'n8'):
            rows = []
            for name in names:
                eps = list(self.res.get(name, setting).values())
                if not eps:
                    continue
                ok = lambda b: np.mean([e['success'] > 0.5 and e['steps'] <= b for e in eps])
                rows.append([METHODS[name].label] + [f'{100 * ok(b):.0f}%' for b in budgets])
            if rows:
                groups.append((SETTING_LABEL[setting], rows))
        if groups:
            self.tables.write('success_budget', 'Success rate for tighter step limits', header, None, groups=groups,
                              note='Share of the 100 test episodes solved within L decisions. The policy has no notion '
                                   'of time, so this equals an evaluation with --max-steps L (checked on 100 episodes). '
                                   'Every table and figure can be redone for one limit with analyze.py --budget L.')

    def table_team_size(self):
        names = [n for n in self.main + BASELINES if any(self.res.has(n, s) for s in TEAM_SETTINGS.values())]
        if not names:
            return
        header = ['Method'] + [f'SPL\n{n} robots' for n in TEAM_SETTINGS] + [f'Steps\n{n} robots' for n in TEAM_SETTINGS]
        rows = []
        for name in names:
            spl, steps = [], []
            for setting in TEAM_SETTINGS.values():
                d = describe(self.res.get(name, setting))
                spl.append(f'{d["spl"][0]:.3f}' if d else '-')
                steps.append(f'{d["steps"][0]:.1f}' if d else '-')
            rows.append([METHODS[name].label] + spl + steps)
        self.tables.write('team_size', 'Team size: trained with 4 robots, tested with 2, 4 and 8', header, rows,
                          note='Mean over the 100 test maps. The 95% intervals are in data/summary_by_setting.csv.')

    def table_robustness(self):
        header = ['Setting', 'Policy\nsuccess', 'Policy\nSPL', 'Policy\nsteps', 'Semantic\nsuccess', 'Semantic\nSPL',
                  'Semantic\nsteps', 'Δ steps\n[95% CI]', 'p']
        groups = []
        for name in self.full:
            rows = []
            for setting in SETTINGS:
                c = self.cmp['policy_vs_semantic'].get((name, setting))
                if not c:
                    continue
                p_ = describe(self.res.get(name, setting))
                s_ = describe(self.res.get('semantic', setting, prefer=self.res.source(name, setting)))
                rows.append([SETTING_LABEL[setting], f'{100 * p_["success"][0]:.0f}%', f'{p_["spl"][0]:.3f}',
                             f'{p_["steps"][0]:.1f}', f'{100 * s_["success"][0]:.0f}%', f'{s_["spl"][0]:.3f}',
                             f'{s_["steps"][0]:.1f}', f_diff(c['steps'], 1), f_p(c['steps']['p_holm'])])
            if len(rows) > 3:
                groups.append((METHODS[name].label, rows))
        if groups:
            self.tables.write('robustness', 'Full model and semantic frontier in every test setting', header, None,
                              groups=groups, note='Policies trained with 4 robots, ideal channel and noise-free '
                                                  'semantics; every other setting is zero-shot. Δ = policy - semantic '
                                                  'frontier, same test as in the policy vs semantic table.')

    def table_baselines(self):
        header = ['Planner', 'Robots', 'Success', 'SPL', 'Steps', 'Δ steps without\nclaims [95% CI]', 'p']
        rows = []
        for setting in ('n2', 'ideal', 'n8'):
            for name in BASELINES:
                d = describe(self.res.get(name, setting))
                if d is None:
                    continue
                c = self.cmp['claims'].get((name, setting))
                rows.append([METHODS[name].label, str(SETTING_PARAMS[setting]['n_agents']),
                             f'{100 * d["success"][0]:.0f}%', f_pm(d['spl'], 3), f_pm(d['steps'], 1),
                             f_diff(c['steps'], 1) if c else '-', f_p(c['steps']['p_holm']) if c else ''])
        if rows:
            self.tables.write('baselines', 'Frontier baselines, ideal channel', header, rows,
                              note='Frontier claims stop two robots from heading to the same frontier. Δ = run '
                                   'without claims - run with claims on the same episode (positive: claims help), '
                                   'permutation test, Holm-corrected.')

    def table_training(self, runs):
        if not runs:
            return
        header = ['Run', 'Exp.', 'Hardware', 'Episodes', 'Sessions', 'Hours', 's / update', 'GPU mem.\n(GB)',
                  'Success\nlast 512 ep.', 'SPL\nlast 512 ep.', 'Steps\nlast 512 ep.']
        rows = []
        for tag, r in runs.items():
            m = method(tag)
            rows.append([tag, m.experiment, RUN_INFO.get(tag, '-'), f'{r["episodes"]:,}', str(r['sessions']),
                         f'{r["hours"]:.1f}', f'{r["update_s"]:.2f}' if np.isfinite(r['update_s']) else '-',
                         f'{r["gpu_gb"]:.1f}' if np.isfinite(r['gpu_gb']) else '-',
                         f'{100 * r["final"]["success"]:.0f}%', f'{r["final"]["spl"]:.3f}', f'{r["final"]["steps"]:.1f}'])
        self.tables.write('training', 'Training runs', header, rows,
                          note='Hours: sum of the training sessions in the TensorBoard logs (restarts excluded). '
                               'Last 512 episodes: training episodes with exploration, not the test maps.')

    # -- figures --------------------------------------------------------------------------------

    def fig_overview(self):
        """Ideal setting: success, SPL and steps of every method with 95% intervals."""
        names = [n for n in self.main + BASELINES if self.res.has(n, 'ideal')]
        if len(names) < 2:
            return
        plt = self.figs.plt
        fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 0.32 * len(names) + 0.9), sharey=True)
        labels = [METHODS[n].short for n in names]
        for ax, key in zip(axes, ('success', 'spl', 'steps')):
            for i, n in enumerate(names):
                d = describe(self.res.get(n, 'ideal'))
                if key == 'success':
                    p, lo, hi = d['success']
                else:
                    p, half = d[key]
                    lo, hi = p - half, p + half
                interval_marks(ax, i, p, lo, hi, METHODS[n])
            ax.set_title(METRIC[key] if key != 'steps' else 'Steps')
        axes[0].set_xlim(min(0.8, axes[0].get_xlim()[0]), 1.01)
        row_axis(axes, labels)
        axes[2].set_xlabel('decisions (lower is better)')
        axes[1].set_xlabel('higher is better')
        axes[0].set_xlabel('share of episodes')
        fig.tight_layout(w_pad=1.2)
        self.figs.save(fig, 'overview_ideal', 'Test results with 4 robots and an ideal channel on the 100 test maps: '
                       'success rate (Wilson interval), SPL and steps to find the target (t interval), 95% intervals.')

    def forest(self, items, title_steps, title_spl, name, caption, headers_key):
        """Paired differences (steps, SPL) as a forest plot; items: (row label, method, comparison) or headers."""
        if not any(isinstance(i, tuple) for i in items):
            return
        plt = self.figs.plt
        labels = [i if isinstance(i, str) else i[0] for i in items]
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.24 * len(items) + 0.9), sharey=True)
        for ax, key, title in zip(axes, ('steps', 'spl'), (title_steps, title_spl)):
            zero_line(ax)
            for y, it in enumerate(items):
                if isinstance(it, tuple):
                    c = it[2][key]
                    interval_marks(ax, y, c['mean'], c['lo'], c['hi'], METHODS[it[1]])
            ax.set_title(title)
            lim = max(abs(v) for it in items if isinstance(it, tuple) for v in (it[2][key]['lo'], it[2][key]['hi']))
            ax.set_xlim(-1.08 * lim, 1.08 * lim)
        row_axis(axes, labels, headers=headers_key)
        fig.tight_layout(w_pad=1.5)
        self.figs.save(fig, name, caption)

    def fig_ablation_paired(self, settings=None, name='ablation_paired', extra=''):
        items = []
        for setting in settings or SETTINGS:
            block = [(METHODS[n].short, n, self.cmp['ablation'][(n, setting)]) for n in self.ablations
                     if (n, setting) in self.cmp['ablation']]
            if block:
                items.append(SETTING_LABEL[setting])
                items += block
        self.forest(items, 'Δ steps (ablation - full)', 'Δ SPL (ablation - full)', name,
                    f'Ablations against the {lower_first(METHODS[self.ref].label)}: mean paired difference per '
                    'episode with 95% bootstrap interval. Left of zero in steps and right of zero in SPL favour the '
                    'ablation. Only the ideal 4-robot setting was seen in training.' + extra, list(SETTING_LABEL.values()))

    def fig_semantics_check(self):
        comps = self.cmp.get('semantics', {})
        if not comps:
            return
        items = []
        zeroed = [(k, c) for k, c in comps.items() if k[0] == 'zeroed']
        shuffled = [(k, c) for k, c in comps.items() if k[0] == 'shuffled']
        headers = ['Features zeroed at test (full model)', 'Room labels shuffled at test']
        if zeroed:
            items.append(headers[0])
            for (_, name, setting), c in zeroed:
                what = TEST_VARIANTS[test_variant(name)[1]][0].replace(' zeroed at test', '')
                items.append((f'{what}, {SETTING_PARAMS[setting]["n_agents"]} robots', name, c))
        if shuffled:
            items.append(headers[1])
            for (_, name, setting), c in shuffled:
                items.append((f'{METHODS[name].short}, {SETTING_PARAMS[setting]["n_agents"]} robots', name, c))
        self.forest(items, 'Δ steps (after - before)', 'Δ SPL (after - before)', 'semantics_check',
                    'Does the policy use the semantics? Mean paired difference per episode with 95% bootstrap interval '
                    'when the semantic features are zeroed (top) or the room labels are shuffled (bottom) at test time. '
                    'Right of zero in steps and left of zero in SPL mean that the change hurts, i.e. the planner was '
                    'using that information.', headers)

    def fig_team_size(self):
        names = [n for n in self.main + BASELINES if sum(self.res.has(n, s) for s in TEAM_SETTINGS.values()) >= 2]
        if not names:
            return
        plt = self.figs.plt
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5))
        xs = list(TEAM_SETTINGS)
        dodge = np.linspace(-0.16, 0.16, len(names))
        for ax, key in zip(axes, ('spl', 'steps')):
            for off, n in zip(dodge, names):
                pts = []
                for i, (team, setting) in enumerate(TEAM_SETTINGS.items()):
                    d = describe(self.res.get(n, setting))
                    if d:
                        pts.append((i + off, d[key][0], d[key][1]))
                if not pts:
                    continue
                x, y, h = map(np.array, zip(*pts))
                m = METHODS[n]
                ax.plot(x, y, color=m.color, lw=1.6, zorder=2)
                for xi, yi, hi in zip(x, y, h):
                    interval_marks(ax, xi, yi, yi - hi, yi + hi, m, horizontal=False, zorder=3)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([f'{t} robots' for t in xs])
            ax.grid(axis='x', visible=False)
            ax.set_title('SPL (higher is better)' if key == 'spl' else 'Steps (lower is better)')
        fig.legend(handles=legend_handles(names, line=True), loc='upper center', ncol=min(len(names), 6),
                   bbox_to_anchor=(0.5, 1.07))
        fig.tight_layout(w_pad=2)
        self.figs.save(fig, 'team_size', 'Team size generalization: every policy is trained with 4 robots and tested '
                       'zero-shot with 2 and 8. Means over the 100 test maps with 95% intervals.')

    def fig_robustness(self):
        settings = [s for s in SETTINGS if self.res.has('semantic', s) and any(self.res.has(t, s) for t in self.full)]
        full = [t for t in self.full if sum(self.res.has(t, s) for s in settings) > 3]
        if not full:
            return
        plt = self.figs.plt
        names = full + ['semantic']
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.3 * len(settings) + 1.1), sharey=True)
        offs = np.linspace(-0.22, 0.22, len(names))
        for y, s in enumerate(settings):
            for off, n in zip(offs, names):
                prefer = self.res.source(full[0], s)
                d = describe(self.res.get(n, s, prefer=prefer))
                if d:
                    interval_marks(axes[0], y + off, d['spl'][0], d['spl'][0] - d['spl'][1], d['spl'][0] + d['spl'][1],
                                   METHODS[n], size=4.8)
            for off, n in zip(offs[:len(full)], full):
                c = self.cmp['policy_vs_semantic'].get((n, s))
                if c:
                    interval_marks(axes[1], y + off, c['steps']['mean'], c['steps']['lo'], c['steps']['hi'],
                                   METHODS[n], size=4.8)
        zero_line(axes[1])
        axes[0].set_title('SPL (higher is better)')
        axes[1].set_title('Δ steps, policy - semantic frontier')
        row_axis(axes, [SETTING_LABEL[s] for s in settings])
        fig.legend(handles=legend_handles(names), loc='upper center', ncol=len(names), bbox_to_anchor=(0.5, 1.04))
        fig.tight_layout(w_pad=1.5)
        self.figs.save(fig, 'robustness', 'Full model and semantic frontier in every test setting. Left: SPL with 95% '
                       'interval. Right: paired difference in steps (negative: the policy finds the target sooner). '
                       'Only the ideal 4-robot setting was seen in training.')

    def fig_steps_ecdf(self):
        settings = [st for st in ('ideal', 'n2', 'n8') if sum(self.res.has(n, st) for n in self.main + BASELINES) >= 2]
        if not settings:
            return
        plt = self.figs.plt
        fig, axes = plt.subplots(1, len(settings), figsize=(TEXT_WIDTH, 2.5), sharey=True, squeeze=False)
        shown = []
        for ax, setting in zip(axes[0], settings):
            names = [n for n in self.main + BASELINES if self.res.has(n, setting)]
            xmax = 0
            for n in names:
                eps = list(self.res.get(n, setting).values())
                solved = np.sort([e['steps'] for e in eps if e['success'] > 0.5])
                if not len(solved):
                    continue
                y = np.arange(1, len(solved) + 1) / len(eps)
                xmax = max(xmax, np.percentile(solved, 98))
                m = METHODS[n]
                ax.step(np.r_[0, solved], np.r_[0, y], where='post', color=m.color, lw=1.6)
                ax.plot(solved[-1], y[-1], marker=m.marker, ms=5, color=m.color, mec='white', mew=0.8)
                if n not in shown:
                    shown.append(n)
            ax.set_xlim(0, min(self.limit, xmax * 1.05))
            ax.set_ylim(0, 1.02)
            ax.set_title(SETTING_LABEL[setting])
            ax.set_xlabel('step limit (decisions)')
        axes[0][0].set_ylabel('share of episodes solved')
        fig.legend(handles=legend_handles(shown, line=True), loc='upper center', ncol=min(len(shown), 6),
                   bbox_to_anchor=(0.5, 1.09))
        fig.tight_layout(w_pad=1.2)
        self.figs.save(fig, 'steps_ecdf', 'Success rate as a function of the step limit: share of the 100 test episodes '
                       'solved within a given number of decisions (equivalent to evaluating with that limit). Curves '
                       f'that stay below 1 have episodes not solved within {self.limit} decisions.')

    def fig_episode_scatter(self):
        settings = [s for s in ('ideal', 'n2', 'n8') if self.res.has(self.ref, s) and self.res.has('semantic', s)]
        if not settings:
            return
        plt = self.figs.plt
        fig, axes = plt.subplots(1, len(settings), figsize=(TEXT_WIDTH, TEXT_WIDTH / len(settings) * 0.95 + 0.3),
                                 squeeze=False)
        rng = np.random.default_rng(0)
        m = METHODS[self.ref]
        ticks = [t for t in (2, 4, 8, 16, 32, 64, 128) if t <= self.limit]
        for ax, s in zip(axes[0], settings):
            src = self.res.source(self.ref, s)
            a, b = self.res.get(self.ref, s), self.res.get('semantic', s, prefer=src)
            common = sorted(set(a) & set(b))
            x = np.array([b[k]['steps'] for k in common], dtype=float)
            y = np.array([a[k]['steps'] for k in common], dtype=float)
            jit = lambda v: v * np.exp(rng.uniform(-0.06, 0.06, len(v)))  # ties stay visible on a log axis
            top = self.limit * 1.25
            ax.plot([1, top], [1, top], color='#8c8c8c', lw=0.9, zorder=1)
            ax.scatter(jit(x), jit(y), s=16, color=m.color, edgecolors='white', linewidths=0.6, alpha=0.85, zorder=3)
            ax.set_xscale('log', base=2)
            ax.set_yscale('log', base=2)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(plt.FixedLocator(ticks))
                axis.set_major_formatter(plt.FixedFormatter([str(t) for t in ticks]))
                axis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(1.6, top)
            ax.set_ylim(1.6, top)
            ax.set_aspect('equal')
            ax.set_title(SETTING_LABEL[s])
            ax.set_xlabel('semantic frontier, steps')
            faster, slower = np.mean(y < x), np.mean(y > x)
            ax.text(0.04, 0.96, f'policy faster: {100 * faster:.0f}%\npolicy slower: {100 * slower:.0f}%',
                    transform=ax.transAxes, va='top', ha='left', fontsize=7, color=INK_2)
        axes[0][0].set_ylabel(f'{m.short} policy, steps')
        fig.tight_layout(w_pad=1.2)
        self.figs.save(fig, 'episode_scatter', f'Steps per test episode, {m.label.lower()} against the semantic '
                       'frontier on the same episode (log scale, small jitter so ties stay visible). Points below the '
                       f'diagonal are episodes the policy solves sooner; {self.limit} steps is a failure.')

    def fig_baselines(self):
        rows = []
        for setting in ('n2', 'ideal'):
            for name in BASELINES:
                for variant in (name, name + '_noclaims'):
                    if self.res.has(variant, setting):
                        rows.append((setting, variant))
        if len({v for _, v in rows}) < 2:
            return
        plt = self.figs.plt
        labels = [f'{METHODS[v].short}, {SETTING_PARAMS[s]["n_agents"]} robots' for s, v in rows]
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.3 * len(rows) + 0.9), sharey=True)
        for ax, key in zip(axes, ('spl', 'steps')):
            for y, (s, v) in enumerate(rows):
                d = describe(self.res.get(v, s))
                interval_marks(ax, y, d[key][0], d[key][0] - d[key][1], d[key][0] + d[key][1], METHODS[v],
                               hollow=v.endswith('_noclaims'))
            ax.set_title('SPL (higher is better)' if key == 'spl' else 'Steps (lower is better)')
        row_axis(axes, labels)
        fig.tight_layout(w_pad=1.5)
        self.figs.save(fig, 'baselines', 'Frontier baselines with an ideal channel, means with 95% intervals. Hollow '
                       'markers: frontier claims disabled.')

    # -- training -------------------------------------------------------------------------------

    def load_training(self):
        if self.args.no_training:
            return {}
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        except ImportError:
            print('  (tensorboard not installed: training part skipped)')
            return {}
        runs = {}
        for tb in sorted(glob.glob(os.path.join(self.args.runs, '*', 'tb'))):
            tag = os.path.basename(os.path.dirname(tb))
            if tag == 'smoke' or tag.startswith('bench'):
                continue
            files = []
            for path in glob.glob(os.path.join(tb, 'events.out.tfevents.*')):
                ea = EventAccumulator(path, size_guidance={'scalars': 0})
                ea.Reload()
                tags = ea.Tags().get('scalars', [])
                if 'Perf/spl' not in tags:
                    continue
                series = {t: [(e.step, e.value, e.wall_time) for e in ea.Scalars(t)] for t in tags}
                files.append(series)
            if not files:
                continue
            # a resumed run restarts from its last checkpoint: later files win where they overlap
            files.sort(key=lambda s: s['Perf/spl'][0][2])
            merged, sessions_h = {}, 0.0
            for series in files:
                first = series['Perf/spl'][0][0]
                wall = [w for _, _, w in series['Perf/spl']]
                sessions_h += (max(wall) - min(wall)) / 3600
                for t, pts in series.items():
                    keep = [p for p in merged.get(t, []) if p[0] < first]
                    merged[t] = keep + pts
            curves = {t: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) for t, pts in merged.items()}
            steps, _ = curves['Perf/spl']
            last = steps.max()
            window = lambda t: curves[t][1][curves[t][0] > last - 512] if t in curves else np.array([np.nan])
            get = lambda t, f: float(f(curves[t][1])) if t in curves and len(curves[t][1]) else np.nan
            runs[tag] = {'curves': curves, 'episodes': int(last), 'sessions': len(files), 'hours': sessions_h,
                         'update_s': get('Speed/update_seconds', np.mean), 'gpu_gb': get('Speed/gpu_reserved_gb', np.max),
                         'final': {k: float(np.mean(window(f'Perf/{k}'))) for k in ('success', 'spl', 'steps')}}
        order = ['e1_pc', 'e2a', 'e2b', 'e4', 'e1']
        return dict(sorted(runs.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order)))

    @staticmethod
    def smooth(y, k=8):
        if len(y) < k:
            return y
        c = np.convolve(y, np.ones(k) / k, mode='valid')
        return np.r_[np.cumsum(y[:k - 1]) / np.arange(1, k), c]  # trailing mean, defined from the first point

    def fig_training(self, runs, names, fname, caption, panels):
        names = [n for n in names if n in runs]
        if not names:
            return
        plt = self.figs.plt
        ncols = 2
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_WIDTH, 2.1 * nrows + 0.35), sharex=True, squeeze=False)
        for ax, (tag, title) in zip(axes.flat, panels):
            for n in names:
                if tag not in runs[n]['curves']:
                    continue
                x, y = runs[n]['curves'][tag]
                m = method(n)
                marks = np.unique(np.searchsorted(x, np.arange(x[0], x[-1] + 1, 450)))  # one marker per ~450 episodes
                ax.plot(x, self.smooth(y), color=m.color, lw=1.5, marker=m.marker, ms=3.8, mec='white', mew=0.6,
                        markevery=list(marks))
            ax.set_title(title)
            if tag == 'Perf/steps':
                ax.set_yscale('log', base=2)
                ticks = [8, 12, 16, 24, 32, 48, 64, 96, 128]
                ax.yaxis.set_major_locator(plt.FixedLocator(ticks))
                ax.yaxis.set_major_formatter(plt.FixedFormatter([str(t) for t in ticks]))
                ax.yaxis.set_minor_locator(plt.NullLocator())
        for ax in axes.flat[len(panels):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel('training episodes')
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:,.0f}'))
        fig.legend(handles=legend_handles(names, line=True), loc='upper center', ncol=len(names),
                   bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(h_pad=1.0, w_pad=1.5)
        self.figs.save(fig, fname, caption)

    def training_figures(self, runs):
        panels = [('Perf/success', 'Success rate'), ('Perf/spl', 'SPL'), ('Perf/steps', 'Steps per episode (log scale)'),
                  ('Losses/Entropy', 'Policy entropy')]
        names = [self.ref] + [t for t in ABLATIONS if t != self.ref]
        names += [t for t in runs if t not in names and t not in ('e1', 'e1_pc')]
        smooth_note = ('Each point is the mean of 32 training episodes; lines are a trailing mean over 8 points '
                       '(about 256 episodes). Training episodes use random maps and sampled actions.')
        self.fig_training(runs, names, 'training_curves',
                          'Training curves of the full model and of the ablations (4 robots). ' + smooth_note, panels)
        if 'e1' in runs and 'e1_pc' in runs:
            self.fig_training(runs, ['e1_pc', 'e1'], 'training_replicates',
                              'Two independent trainings of the full model: Colab T4 with batch 256 and RTX 5070 with '
                              'batch 128. ' + smooth_note, panels[1:3])

    # -- outputs --------------------------------------------------------------------------------

    def write_data(self, runs):
        data_dir = os.path.join(self.out, 'data')
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, 'episodes.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['method', 'setting', 'source', 'map'] + list(NUMERIC))
            for (name, setting), by_source in sorted(self.res.data.items()):
                for src, eps in by_source.items():
                    for k, r in sorted(eps.items()):
                        w.writerow([name, setting, src, k] + [r[c] for c in NUMERIC])
        with open(os.path.join(data_dir, 'summary_by_setting.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['method', 'setting', 'n', 'success', 'success_low', 'success_high', 'spl', 'spl_ci',
                        'steps', 'steps_ci', 'median_steps', 'total_dist', 'total_dist_ci'])
            for (name, setting) in sorted(self.res.data):
                d = describe(self.res.get(name, setting))
                w.writerow([name, setting, d['n'], *d['success'], *d['spl'], *d['steps'], d['median_steps'],
                            *d['total_dist']])
        if self.paired_rows:
            with open(os.path.join(data_dir, 'paired.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(self.paired_rows[0]))
                w.writeheader()
                w.writerows(self.paired_rows)
        if runs:
            with open(os.path.join(data_dir, 'training_curves.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['run', 'tag', 'episode', 'value'])
                for tag, r in runs.items():
                    for name, (x, y) in sorted(r['curves'].items()):
                        for xi, yi in zip(x, y):
                            w.writerow([tag, name, int(xi), float(yi)])

    def write_summary(self):
        lines = ['# Analysis', '', 'Generated by `python scripts/analyze.py` from `results/*.csv` and `runs/*/tb`. '
                 'Tables are also in `tables/` (Markdown and LaTeX), figures in `figures/` (PDF and PNG).', '']
        if self.args.budget:
            lines += [f'**Step limit {self.args.budget}**: every episode not solved within {self.args.budget} decisions '
                      f'counts as a failure (steps = {self.args.budget}, SPL = 0). Same evaluation files as '
                      '`results/analysis/`, see the step-budget note in `scripts/analyze.py`.', '']
        if self.res.conflicts:
            lines += ['## Warnings', '']
            for name, setting, a, b, n, total in self.res.conflicts:
                lines.append(f'- {name}, {setting}: {n} of {total} episodes differ between `{a}.csv` and `{b}.csv` '
                             '(different platforms?). Paired tests use the baseline rows of the policy\'s own file.')
            lines.append('')
        key = self.key_comparisons()
        if key:
            lines += ['## Key paired comparisons', '', 'Mean difference per episode [95% bootstrap CI], Holm-corrected '
                      'permutation p.', '']
            lines += [f'- {k}' for k in key] + ['']
        lines += ['## Tables', ''] + self.tables.markdown
        lines += ['## Figures', '']
        for name, caption in self.figs.entries:
            lines += [f'**{name}**. {caption}', '', f'![{name}](figures/{name}.png)', '']
        with open(os.path.join(self.out, 'summary.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

    def run(self):
        os.makedirs(self.out, exist_ok=True)
        print(f'policies found: {", ".join(self.policies) or "none"}; reference full model: {self.ref}')
        for name, setting, a, b, n, total in self.res.conflicts:
            print(f'WARNING {name}/{setting}: {n}/{total} episodes differ between {a}.csv and {b}.csv')
        sizes = {k: len(self.res.get(*k)) for k in self.res.data}
        full_n = max(sizes.values(), default=0)
        for (name, setting), n in sorted(sizes.items()):
            if n < full_n:
                print(f'WARNING {name}/{setting}: only {n} of {full_n} episodes (evaluation still running?)')
        if self.res.skipped:
            print(f'WARNING policy rows without a run tag ignored in: {", ".join(sorted(set(self.res.skipped)))}')
        if self.res.unknown_setting:
            print(f'note: {self.res.unknown_setting} rows from settings outside eval_suite.SETTINGS were ignored')
        if self.args.budget:
            print(f'step limit {self.args.budget}: every episode is cut at {self.args.budget} decisions')
        self.compute_comparisons()
        self.table_overview()
        self.table_ablations()
        self.table_policy_vs_semantic()
        self.table_semantics_check()
        self.table_success_budget()
        self.table_team_size()
        self.table_robustness()
        self.table_baselines()
        runs = {} if self.args.budget else self.load_training()  # training logs do not depend on the limit
        self.table_training(runs)
        self.fig_overview()
        self.fig_ablation_paired()
        self.fig_ablation_paired(('ideal', 'n2', 'n8', 'noise_nofusion', 'comm_noise'), 'ablation_paired_main',
                                 ' Five of the test settings; all of them are in the ablation_paired figure.')
        self.fig_semantics_check()
        self.fig_team_size()
        self.fig_robustness()
        self.fig_steps_ecdf()
        self.fig_episode_scatter()
        self.fig_baselines()
        self.training_figures(runs)
        self.figs.write_tex(self.out, self.tables.names)
        self.write_data(runs)
        self.write_summary()
        print(f'done: {os.path.relpath(os.path.join(self.out, "summary.md"), ROOT)}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default=os.path.join(ROOT, 'results'), help='folder with the evaluation CSVs')
    p.add_argument('--runs', default=os.path.join(ROOT, 'runs'), help='folder with runs/<tag>/tb')
    p.add_argument('--out', help='output folder (default results/analysis, or results/analysis_budget<L>)')
    p.add_argument('--reference', help='full model the ablations are compared with (default e1_pc, else e1)')
    p.add_argument('--no-training', action='store_true', help='skip the TensorBoard logs')
    p.add_argument('--budget', type=int, help='step limit L: every episode not solved within L decisions is a failure')
    args = p.parse_args()
    if args.out is None:
        args.out = os.path.join(ROOT, 'results', f'analysis_budget{args.budget}' if args.budget else 'analysis')
    return args


if __name__ == '__main__':
    Analysis(parse_args()).run()
