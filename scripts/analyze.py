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
  results/<tag>_s<k>_<setting>.csv   the same configuration trained with --seed k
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

Second seeds. A run trained again with train.py --seed k is <tag>_s<k> (results/<tag>_s<k>_<setting>.csv,
runs/<tag>_s<k>/tb). The main tables and figures stay those of the first seed (<tag>); the seeds_* tables and
figures redo the paired comparisons for every seed and pool them: per episode, the difference is averaged over
the seeds before the bootstrap and the permutation test (Holm per family, as above). That interval covers the
test episodes only. Two seeds cannot estimate the training variance, so the per-seed columns show whether
the trainings agree.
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

# How each run was trained, for the training table (edit if a run is redone elsewhere). Workers: parallel
# rollout processes; same episodes and updates, only the delay between learner and collected episodes changes.
RUN_INFO = {
    'e1': 'Colab T4, batch 256, 2 workers',
    'e1_pc': 'RTX 5070 Laptop, batch 128, 4 workers',
    'e2a': 'RTX 5070 Laptop, batch 128, 4 workers',
    'e2b': 'RTX 5070 Laptop, batch 128, 4 workers',
    'e4': 'RTX 5070 Laptop, batch 128, 4 workers',
    'e1_pc_s1': 'RTX 5070 Laptop, batch 128, 8 workers',
    'e2a_s1': 'RTX 5070 Laptop, batch 128, 8 workers',
    'e2b_s1': 'RTX 5070 Laptop, batch 128, 8 workers',
    'e4_s1': 'RTX 5070 Laptop, batch 128, 8 workers',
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


def seed_of(name):
    """(run, training seed) of a run tag: e2a_s1 -> ('e2a', 1); the first seed has no suffix."""
    m = re.fullmatch(r'(.+)_s(\d+)', name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def known(name):
    """A listed method, or another seed of one (labels and colors can be derived)."""
    return name in METHODS or seed_of(name)[0] in METHODS


def method(name):
    if name not in METHODS:
        tv = test_variant(name)
        base, seed = seed_of(name)
        if tv and known(tv[0]):
            what, color, marker = TEST_VARIANTS[tv[1]]
            b = method(tv[0])
            METHODS[name] = Method(f'{b.label}, {what}', f'{b.short}, {what}', color, marker, f'{b.experiment}, test')
        elif seed and base in METHODS:
            # another seed of a listed run: same color and marker, the seed tells them apart
            b = METHODS[base]
            METHODS[name] = Method(f'{b.label}, seed {seed}', f'{b.short}, seed {seed}', b.color, b.marker, b.experiment)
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


def paired_pooled(pairs):
    """a - b per episode averaged over training seeds, pairs = [(episodes a, episodes b) per seed], on the maps
    every seed has. Same bootstrap and permutation test as paired(); the interval covers the test episodes only."""
    common = sorted(set.intersection(*[set(a) & set(b) for a, b in pairs]))
    if len(common) < 2:
        return None
    out = {'n': len(common), 'seeds': len(pairs)}
    for k in ('steps', 'spl', 'total_dist', 'success'):
        d = np.mean([[a[m][k] - b[m][k] for m in common] for a, b in pairs], axis=0)
        mean, lo, hi, p = mean_difference(d)
        out[k] = {'mean': mean, 'lo': lo, 'hi': hi, 'p': p, 'p_wilcoxon': wilcoxon_p(d),
                  'less': float(np.mean(d < 0)), 'equal': float(np.mean(d == 0)), 'more': float(np.mean(d > 0))}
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
    text = text.replace('±', '$\\pm$').replace('<0.001', '$<$0.001').replace('Δ', '$\\Delta$')
    text = text.replace('α', '$\\alpha$').replace('≤', '$\\leq$')
    text = re.sub(r'(?<![\w$])([+-])(?=\d)', lambda m: '$' + m.group(1) + '$', text)  # signs of numbers
    return text


INTERVAL = re.compile(r'(\S+) (\[.+\])')  # "value [low, high]": printed on two lines in LaTeX


def tex_body_cell(text, align):
    """A value with an interval goes on two lines, the interval smaller, so wide tables fit the page."""
    m = INTERVAL.fullmatch(str(text))
    if m:
        return f'\\makecell[{align}]{{{tex_cell(m.group(1))}\\\\\\scriptsize {tex_cell(m.group(2))}}}'
    return tex_cell(text)


def tex_header_cell(text, align):
    parts = str(text).split('\n')
    if len(parts) == 1:
        return tex_cell(text)
    return f'\\makecell[{align}]{{' + '\\\\{}'.join(tex_cell(p) for p in parts) + '}'  # {}: "[" is not a \\\\ option


def tex_chunks(blocks, max_lines):
    """Split (title, rows) blocks into pieces of at most max_lines table lines (a row with an interval takes two):
    a LaTeX float taller than the page is cut. A block stays whole when it fits in a piece of its own."""
    height = lambda r: 2 if any(INTERVAL.fullmatch(str(c)) for c in r) else 1
    chunks, current, used = [], [], 0
    for title, rows in blocks:
        rows = list(rows)
        head = 1 if title else 0
        if current and used + head + sum(map(height, rows)) > max_lines >= head + sum(map(height, rows)):
            chunks.append(current)
            current, used = [], 0
        while rows:
            take, n = 0, 0
            while take < len(rows) and used + head + n + height(rows[take]) <= max_lines:
                n += height(rows[take])
                take += 1
            if take == 0 and current:
                chunks.append(current)
                current, used = [], 0
                continue
            take, n = max(take, 1), max(n, height(rows[0]))
            current.append((title, rows[:take]))
            used += head + n
            rows = rows[take:]
            if rows:
                chunks.append(current)
                current, used = [], 0
    if current:
        chunks.append(current)
    return chunks


class Tables:
    MAX_TEX_LINES = 46  # table lines per LaTeX float at \footnotesize on A4; longer tables continue in a new float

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
        tex = []
        chunks = tex_chunks(blocks, self.MAX_TEX_LINES)
        for k, chunk in enumerate(chunks):
            cap, label = (caption, name) if k == 0 else (f'{caption} (continued)', f'{name}-{k + 1}')
            tex += ['\\begin{table}[htbp]', '  \\centering', '  \\footnotesize', '  \\setlength{\\tabcolsep}{4pt}',
                    f'  \\caption{{{tex_cell(cap)}}}', f'  \\label{{tab:{label}}}',
                    '  \\begin{adjustbox}{max width=\\linewidth}', f'  \\begin{{tabular}}{{{align}}}', '    \\toprule',
                    '    ' + ' & '.join(tex_header_cell(h, a) for h, a in zip(header, align)) + ' \\\\', '    \\midrule']
            for i, (title, block) in enumerate(chunk):
                if title:
                    if i:
                        tex.append('    \\midrule')
                    tex.append(f'    \\multicolumn{{{len(header)}}}{{l}}{{\\textit{{{tex_cell(title)}}}}} \\\\')
                tex += ['    ' + ' & '.join(tex_body_cell(c, a) for c, a in zip(r, align)) + ' \\\\' for r in block]
            tex += ['    \\bottomrule', '  \\end{tabular}', '  \\end{adjustbox}']
            if note and k == len(chunks) - 1:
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
        # no creation date in the PDF: an unchanged figure gives an unchanged file, so git shows only real changes
        fig.savefig(os.path.join(self.dir, f'{name}.pdf'), metadata={'CreationDate': None})
        fig.savefig(os.path.join(self.dir, f'{name}.png'))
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
                     # a tall figure is scaled to fit the page together with its caption
                     f'  \\includegraphics[width=\\linewidth,height=0.8\\textheight,keepaspectratio]'
                     f'{{\\analysisdir figures/{name}.pdf}}',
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
        self.seed_cmp = {}
        all_policies = self.res.policies()
        for t in sorted(all_policies, key=lambda t: (test_variant(t) is not None, seed_of(t)[1])):  # bases first
            method(t)
        # test-time variants (features zeroed at evaluation) are analysed apart from trained models
        variants = [t for t in all_policies if test_variant(t)]
        trained = [t for t in all_policies if t not in variants]
        # other training seeds (<tag>_s<k>) too: every main table and figure is the first seed's
        self.seed_tags = {}
        for t in trained:
            base, seed = seed_of(t)
            self.seed_tags.setdefault(base, {})[seed] = t
        self.policies = [t for t in trained if seed_of(t)[1] == 0]
        self.variants = [v for v in variants if seed_of(test_variant(v)[0])[1] == 0]
        self.ref = args.reference or ('e1_pc' if self.res.has('e1_pc', 'ideal') else 'e1')
        self.ablations = [t for t in ABLATIONS if t in self.policies and t != self.ref]
        others = [t for t in self.policies if t not in ABLATIONS and t not in ('e1', 'e1_pc', self.ref)]
        self.ablations += others  # any new run is treated as a variant of the full model
        self.main = [t for t in [self.ref] + self.ablations if t in self.policies]
        self.full = [t for t in ('e1_pc', 'e1') if t in self.policies]
        if self.ref in self.full:
            self.full = [self.ref] + [t for t in self.full if t != self.ref]
        # configurations trained with more than one seed, in the order of the main tables
        self.multi_seed = [t for t in self.main if len(self.seed_tags.get(t, {})) > 1]
        self.seed_list = sorted({s for t in self.multi_seed for s in self.seed_tags[t]})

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

    def seed_pairs(self, kind, name, setting):
        """[(seed, episodes a, episodes b)] of one comparison, for every seed that has both sides. name: the
        first-seed tag (for zeroed, its test variant). Seed k of a pair always meets seed k of the other run."""
        base, what = test_variant(name) if kind == 'zeroed' else (name, None)
        out = []
        for seed, tag in sorted(self.seed_tags.get(base, {}).items()):
            if kind == 'ablation':
                ref = self.seed_tags.get(self.ref, {}).get(seed)
                a, b = self.res.get(tag, setting), self.res.get(ref, setting) if ref else {}
            elif kind == 'policy_vs_semantic':
                a = self.res.get(tag, setting)
                b = self.res.get('semantic', setting, prefer=self.res.source(tag, setting))
            elif kind == 'shuffled':
                shuffled = next(k for k, v in SHUFFLED.items() if v == setting)
                a, b = self.res.get(tag, shuffled), self.res.get(tag, setting)
            else:
                a, b = self.res.get(f'{tag}_{what}', setting), self.res.get(tag, setting)
            if a and b:
                out.append((seed, a, b))
        return out

    def compute_seed_comparisons(self):
        """The paired comparisons of the first seed, redone for every seed of the configurations trained more
        than once, plus the pooled one (per-episode difference averaged over the seeds). Holm per family and
        per view (seed k or pooled), like the first-seed families."""
        multi = set(self.multi_seed)
        keys = []
        for setting in SETTINGS:
            if self.ref in multi:
                keys += [('ablation', n, setting) for n in self.ablations if n in multi]
            keys += [('policy_vs_semantic', n, setting) for n in self.main if n in multi]
        keys += [('shuffled', n, normal) for n in self.main if n in multi for normal in SHUFFLED.values()]
        keys += [('zeroed', v, s) for v in self.variants if test_variant(v)[0] in multi for s in SETTINGS]
        out = {}
        for key in keys:
            pairs = self.seed_pairs(*key)
            if len(pairs) < 2:
                continue
            c = {seed: paired(a, b) for seed, a, b in pairs}
            c['pooled'] = paired_pooled([(a, b) for _, a, b in pairs])
            out[key] = {v: x for v, x in c.items() if x}
        family = {'ablation': 'ablation', 'policy_vs_semantic': 'policy_vs_semantic', 'shuffled': 'semantics',
                  'zeroed': 'semantics'}
        views = self.seed_list + ['pooled']
        for fam in ('ablation', 'policy_vs_semantic', 'semantics'):
            for view in views:
                ks = [k for k in out if family[k[0]] == fam and view in out[k]]
                for metric in ('steps', 'spl', 'success'):
                    for k, p in zip(ks, holm([out[k][view][metric]['p'] for k in ks]) if ks else []):
                        out[k][view][metric]['p_holm'] = float(p)
                if view == 0:
                    continue  # the first seed's rows are already in data/paired.csv, Holm-corrected in its family
                for kind, name, setting in ks:
                    c = out[(kind, name, setting)][view]
                    if kind == 'zeroed':
                        a, b = name, test_variant(name)[0]
                    else:
                        a, b = {'ablation': (name, self.ref), 'policy_vs_semantic': (name, 'semantic'),
                                'shuffled': (f'{name} (shuffled labels)', name)}[kind]
                    for k in ('steps', 'spl', 'success'):
                        self.paired_rows.append({
                            'family': f'{fam} ({"seeds pooled" if view == "pooled" else f"seed {view}"})', 'a': a,
                            'b': b, 'setting': setting, 'metric': k, 'n': c['n'], 'mean_diff': c[k]['mean'],
                            'ci_low': c[k].get('lo', ''), 'ci_high': c[k].get('hi', ''), 'p': c[k]['p'],
                            'p_holm': c[k]['p_holm'], 'p_wilcoxon': c[k].get('p_wilcoxon', ''),
                            'share_a_lower': c[k].get('less', ''), 'share_equal': c[k].get('equal', ''),
                            'share_a_higher': c[k].get('more', '')})
        self.seed_cmp = out

    def seed_key_comparisons(self):
        """Headline comparisons for every seed and pooled, for summary.md."""
        lines = []
        what = {'ablation': lambda n: f'{METHODS[n].label} vs {lower_first(METHODS[self.ref].label)}',
                'policy_vs_semantic': lambda n: f'{METHODS[n].label} vs semantic frontier',
                'shuffled': lambda n: f'{METHODS[n].label}, shuffled room labels vs true labels',
                'zeroed': lambda n: f'{METHODS[test_variant(n)[0]].label}, '
                                    f'{TEST_VARIANTS[test_variant(n)[1]][0]} vs trained features'}
        for (kind, name, setting), c in self.seed_cmp.items():
            if setting not in ('ideal', 'n2', 'n8') or 'pooled' not in c:
                continue
            per_seed = ', '.join(f'seed {s} {signed(c[s]["steps"]["mean"], 1)}' for s in self.seed_list if s in c)
            p = c['pooled']
            lines.append(f'{what[kind](name)}, {SETTING_LABEL[setting]}: steps {per_seed}; pooled '
                         f'{f_diff(p["steps"], 1)} (p {f_p(p["steps"]["p_holm"])}), SPL pooled {f_diff(p["spl"], 3)} '
                         f'(p {f_p(p["spl"]["p_holm"])})')
        return lines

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

    # -- second seeds ---------------------------------------------------------------------------

    def seed_cells(self, c, metric, d):
        """Per-seed Δ with interval, then the pooled Δ with interval and Holm p."""
        cells = [f_diff(c[s][metric], d) if s in c else '-' for s in self.seed_list]
        p = c.get('pooled')
        return cells + ([f_diff(p[metric], d), f_p(p[metric]['p_holm'])] if p else ['-', ''])

    def seed_header(self, what):
        return ([f'Δ steps {what}\nseed {s} [95% CI]' for s in self.seed_list]
                + [f'Δ steps {what}\npooled [95% CI]', 'p', f'Δ SPL {what}\npooled [95% CI]', 'p'])

    SEED_NOTE = ('Seed k of one configuration is compared with seed k of the other on the same episodes. Pooled: '
                 'the per-episode difference averaged over the seeds, 95% bootstrap interval over the test episodes '
                 'and sign-flip permutation p, Holm-corrected over the pooled comparisons of the same family. '
                 'The interval does not include training variance (two seeds cannot estimate it): agreement between '
                 'the per-seed columns is the check for that.')

    def table_seeds_results(self):
        if not self.multi_seed:
            return
        short = 32 if self.limit > 32 else None  # with --budget 32 or less the success column already is that
        seeds = self.seed_list
        header = (['Method'] + [f'Success\nseed {s}' for s in seeds]
                  + ([f'Solved in ≤{short}\nsteps, seed {s}' for s in seeds] if short else [])
                  + [f'SPL\nseed {s}' for s in seeds] + [f'Steps\nseed {s}' for s in seeds])
        groups = []
        for setting in ('ideal', 'n2', 'n8'):
            rows = []
            for base in self.multi_seed:
                eps = [self.res.get(self.seed_tags[base][s], setting) if s in self.seed_tags[base] else {} for s in seeds]
                if not any(eps):
                    continue
                ds = [describe(e) for e in eps]
                solved = [np.mean([r['success'] > 0.5 and r['steps'] <= short for r in e.values()]) if e else None
                          for e in eps] if short else []
                rows.append([METHODS[base].label]
                            + [f'{100 * d["success"][0]:.0f}%' if d else '-' for d in ds]
                            + [f'{100 * v:.0f}%' if v is not None else '-' for v in solved]
                            + [f'{d["spl"][0]:.3f}' if d else '-' for d in ds]
                            + [f'{d["steps"][0]:.1f}' if d else '-' for d in ds])
            if rows:
                groups.append((SETTING_LABEL[setting], rows))
        if groups:
            self.tables.write('seeds_results', 'Second training seed: test results of every seed', header, None,
                              groups=groups,
                              note='Means over the 100 test maps. Seed 0 is the run of the main tables, seed 1 the same '
                                   'configuration trained again with --seed 1 (other initialization, sampling and '
                                   'training buildings).'
                                   + (f' Solved in ≤{short} steps: success with a {short}-decision limit.' if short else ''))

    def table_seeds_ablations(self):
        comps = {k: c for k, c in self.seed_cmp.items() if k[0] == 'ablation'}
        if not comps:
            return
        groups = []
        for setting in SETTINGS:
            rows = [[METHODS[n].label] + self.seed_cells(comps[('ablation', n, setting)], 'steps', 1)
                    + self.seed_cells(comps[('ablation', n, setting)], 'spl', 3)[-2:]
                    for n in self.ablations if ('ablation', n, setting) in comps]
            if rows:
                groups.append((SETTING_LABEL[setting], rows))
        self.tables.write('seeds_ablations', 'Ablations against the full model, per training seed and pooled',
                          ['Ablation'] + self.seed_header('vs full'), None, groups=groups,
                          note='Δ = ablation - full model on the same episode (negative steps, positive SPL favour the '
                               'ablation). ' + self.SEED_NOTE)

    def table_seeds_policy_vs_semantic(self):
        comps = {k: c for k, c in self.seed_cmp.items() if k[0] == 'policy_vs_semantic'}
        if not comps:
            return
        groups = []
        for n in self.multi_seed:
            rows = [[SETTING_LABEL[s]] + self.seed_cells(comps[('policy_vs_semantic', n, s)], 'steps', 1)
                    + self.seed_cells(comps[('policy_vs_semantic', n, s)], 'spl', 3)[-2:]
                    for s in SETTINGS if ('policy_vs_semantic', n, s) in comps]
            if rows:
                groups.append((METHODS[n].label, rows))
        self.tables.write('seeds_policy_vs_semantic', 'Learned policies against the semantic frontier, per training seed '
                          'and pooled', ['Setting'] + self.seed_header('vs semantic'), None, groups=groups,
                          note='Δ = policy - semantic frontier on the same episode (negative steps: the policy finds the '
                               'target sooner). The baseline has no training seed: every seed meets the same baseline '
                               'episodes. ' + self.SEED_NOTE)

    def table_seeds_semantics(self):
        comps = {k: c for k, c in self.seed_cmp.items() if k[0] in ('zeroed', 'shuffled')}
        if not comps:
            return
        zeroed, shuffled = [], []
        for (kind, name, setting), c in comps.items():
            robots = str(SETTING_PARAMS[setting]['n_agents'])
            if kind == 'zeroed':
                base, what = test_variant(name)
                label = [METHODS[base].label, TEST_VARIANTS[what][0].replace(' at test', ''), robots]
            else:
                label = [METHODS[name].label, 'room labels shuffled', robots]
            (zeroed if kind == 'zeroed' else shuffled).append(
                label + self.seed_cells(c, 'steps', 1) + self.seed_cells(c, 'spl', 3)[-2:])
        groups = [(t, r) for t, r in (('Semantic features zeroed at test, same trained model', zeroed),
                                      ('Room labels shuffled at test, same episodes', shuffled)) if r]
        self.tables.write('seeds_semantics', 'Does the policy use the semantics? Test-time checks per training seed and '
                          'pooled', ['Planner', 'Change at test time', 'Robots'] + self.seed_header('after - before'),
                          None, groups=groups,
                          note='Δ = after - before on the same episode (positive steps, negative SPL: the change hurts, '
                               'so the policy was using that information). ' + self.SEED_NOTE)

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

    def seeds_forest(self, items, name, caption, headers, title_steps, title_spl):
        """forest() with one interval per training seed on each row: filled marker seed 0, hollow the others."""
        if not any(isinstance(i, tuple) for i in items):
            return
        from matplotlib.lines import Line2D
        plt = self.figs.plt
        labels = [i if isinstance(i, str) else i[0] for i in items]
        offs = np.linspace(-0.17, 0.17, len(self.seed_list)) if len(self.seed_list) > 1 else [0.0]
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.3 * len(items) + 1.0), sharey=True)
        for ax, key, title in zip(axes, ('steps', 'spl'), (title_steps, title_spl)):
            zero_line(ax)
            lim = 0.0
            for y, it in enumerate(items):
                if not isinstance(it, tuple):
                    continue
                _, m_name, c = it
                for off, s in zip(offs, self.seed_list):
                    if s in c:
                        cs = c[s][key]
                        # the white ring of a filled marker hides part of it: draw it a little larger
                        interval_marks(ax, y + off, cs['mean'], cs['lo'], cs['hi'], METHODS[m_name], hollow=s > 0,
                                       size=4.6 if s else 5.4)
                        lim = max(lim, abs(cs['lo']), abs(cs['hi']))
            ax.set_title(title)
            ax.set_xlim(-1.08 * lim, 1.08 * lim)
        row_axis(axes, labels, headers=headers)
        handles = [Line2D([], [], color=INK_2, marker='o', ms=5, mfc=INK_2 if s == 0 else 'white', mec=INK_2,
                          mew=1.0 if s == 0 else 1.4, lw=1.6, label=f'seed {s}') for s in self.seed_list]
        fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(w_pad=1.5)
        self.figs.save(fig, name, caption)

    def fig_seeds(self):
        """Per-seed paired differences: ablations, policy vs semantic frontier, semantics checks."""
        cmp = self.seed_cmp
        main_settings = ('ideal', 'n2', 'n8', 'noise_nofusion', 'comm_noise')
        items = []
        for setting in main_settings:
            block = [(METHODS[n].short, n, cmp[('ablation', n, setting)]) for n in self.ablations
                     if ('ablation', n, setting) in cmp]
            if block:
                items += [SETTING_LABEL[setting]] + block
        self.seeds_forest(items, 'seeds_ablation', 'Ablations against the full model for each training seed: seed k of '
                          'the ablation against seed k of the full model on the same episodes, mean paired difference '
                          'with 95% bootstrap interval. Left of zero in steps and right of zero in SPL favour the '
                          'ablation. Five of the test settings; all of them are in the seeds_ablations table.',
                          list(SETTING_LABEL.values()), 'Δ steps (ablation - full)', 'Δ SPL (ablation - full)')
        items = []
        for setting in ('ideal', 'n2', 'n8'):
            block = [(METHODS[n].short, n, cmp[('policy_vs_semantic', n, setting)]) for n in self.multi_seed
                     if ('policy_vs_semantic', n, setting) in cmp]
            if block:
                items += [SETTING_LABEL[setting]] + block
        self.seeds_forest(items, 'seeds_policy_vs_semantic', 'Learned policies against the semantic frontier for each '
                          'training seed, mean paired difference per episode with 95% bootstrap interval. Left of zero '
                          'in steps and right of zero in SPL: the policy is better.', list(SETTING_LABEL.values()),
                          'Δ steps (policy - semantic)', 'Δ SPL (policy - semantic)')
        headers = ['Features zeroed at test', 'Room labels shuffled at test']
        zeroed = [((f'{METHODS[test_variant(n)[0]].short}, {TEST_VARIANTS[test_variant(n)[1]][0].replace(" zeroed at test", "")}'
                    f', {SETTING_PARAMS[s]["n_agents"]} robots'), test_variant(n)[0], c)
                  for (k, n, s), c in cmp.items() if k == 'zeroed']
        shuffled = [(f'{METHODS[n].short}, {SETTING_PARAMS[s]["n_agents"]} robots', n, c)
                    for (k, n, s), c in cmp.items() if k == 'shuffled']
        items = ([headers[0]] + zeroed if zeroed else []) + ([headers[1]] + shuffled if shuffled else [])
        self.seeds_forest(items, 'seeds_semantics', 'Does the policy use the semantics? Test-time checks for each '
                          'training seed, mean paired difference per episode (after - before) with 95% bootstrap '
                          'interval. Right of zero in steps and left of zero in SPL: the change hurts, so the policy '
                          'was using that information.', headers, 'Δ steps (after - before)', 'Δ SPL (after - before)')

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
        rank = lambda tag: (order.index(seed_of(tag)[0]) if seed_of(tag)[0] in order else len(order), seed_of(tag)[1])
        return dict(sorted(runs.items(), key=lambda kv: rank(kv[0])))  # every seed right after its first seed

    @staticmethod
    def smooth(y, k=8):
        if len(y) < k:
            return y
        c = np.convolve(y, np.ones(k) / k, mode='valid')
        return np.r_[np.cumsum(y[:k - 1]) / np.arange(1, k), c]  # trailing mean, defined from the first point

    def steps_log_axis(self, ax):
        plt = self.figs.plt
        ax.set_yscale('log', base=2)
        ticks = [8, 12, 16, 24, 32, 48, 64, 96, 128]
        ax.yaxis.set_major_locator(plt.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(plt.FixedFormatter([str(t) for t in ticks]))
        ax.yaxis.set_minor_locator(plt.NullLocator())

    def fig_training_seeds(self, runs, caption_note):
        """One panel per configuration trained more than once: steps per training episode of every seed."""
        from matplotlib.lines import Line2D
        bases = [b for b in self.multi_seed if sum(t in runs for t in self.seed_tags[b].values()) > 1]
        if not bases:
            return
        plt = self.figs.plt
        styles = ['-', (0, (3.5, 2)), ':', '-.']
        ncols = 2
        nrows = int(np.ceil(len(bases) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_WIDTH, 2.0 * nrows + 0.35), sharex=True, sharey=True,
                                 squeeze=False)
        for ax, b in zip(axes.flat, bases):
            for s, tag in sorted(self.seed_tags[b].items()):
                if tag in runs and 'Perf/steps' in runs[tag]['curves']:
                    x, y = runs[tag]['curves']['Perf/steps']
                    ax.plot(x, self.smooth(y), color=METHODS[b].color, lw=1.5, ls=styles[s % len(styles)])
            ax.set_title(METHODS[b].label)
            self.steps_log_axis(ax)
        for ax in axes.flat[len(bases):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel('training episodes')
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:,.0f}'))
        for ax in axes[:, 0]:
            ax.set_ylabel('steps per episode')
        handles = [Line2D([], [], color=INK_2, lw=1.5, ls=styles[s % len(styles)], label=f'seed {s}')
                   for s in self.seed_list]
        fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(h_pad=1.0, w_pad=1.5)
        self.figs.save(fig, 'training_seeds', 'Training curves of every configuration for each training seed (steps '
                       'per training episode, log scale). Seed 0 is the run of the main figures. ' + caption_note)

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
                self.steps_log_axis(ax)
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
        names += [t for t in runs if t not in names and t not in ('e1', 'e1_pc') and seed_of(t)[1] == 0]
        smooth_note = ('Each point is the mean of 32 training episodes; lines are a trailing mean over 8 points '
                       '(about 256 episodes). Training episodes use random maps and sampled actions.')
        self.fig_training(runs, names, 'training_curves',
                          'Training curves of the full model and of the ablations (4 robots). ' + smooth_note, panels)
        if 'e1' in runs and 'e1_pc' in runs:
            self.fig_training(runs, ['e1_pc', 'e1'], 'training_replicates',
                              'Two independent trainings of the full model: Colab T4 with batch 256 and RTX 5070 with '
                              'batch 128. ' + smooth_note, panels[1:3])
        self.fig_training_seeds(runs, smooth_note)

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
        seed_key = self.seed_key_comparisons()
        if seed_key:
            lines += ['## Second training seed', '', 'Mean paired difference in steps for each seed, then the pooled '
                      'difference (per-episode difference averaged over the seeds) [95% bootstrap CI over the test '
                      'episodes], Holm-corrected permutation p. Ideal channel, 2, 4 and 8 robots.', '']
            lines += [f'- {k}' for k in seed_key] + ['']
        lines += ['## Tables', ''] + self.tables.markdown
        lines += ['## Figures', '']
        for name, caption in self.figs.entries:
            lines += [f'**{name}**. {caption}', '', f'![{name}](figures/{name}.png)', '']
        with open(os.path.join(self.out, 'summary.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

    def run(self):
        os.makedirs(self.out, exist_ok=True)
        print(f'policies found: {", ".join(self.policies) or "none"}; reference full model: {self.ref}')
        if self.multi_seed:
            print('trained with more than one seed: ' + ', '.join(
                f'{t} (seeds {", ".join(map(str, sorted(self.seed_tags[t])))})' for t in self.multi_seed))
        lone = [tag for base, seeds in self.seed_tags.items() for s, tag in seeds.items() if s and base not in self.policies]
        if lone:
            print(f'WARNING other seeds without their first seed are ignored: {", ".join(lone)}')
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
        self.compute_seed_comparisons()
        self.table_overview()
        self.table_ablations()
        self.table_policy_vs_semantic()
        self.table_semantics_check()
        self.table_success_budget()
        self.table_team_size()
        self.table_robustness()
        self.table_baselines()
        self.table_seeds_results()
        self.table_seeds_ablations()
        self.table_seeds_policy_vs_semantic()
        self.table_seeds_semantics()
        runs = {} if self.args.budget else self.load_training()  # training logs do not depend on the limit
        self.table_training(runs)
        self.fig_overview()
        self.fig_ablation_paired()
        self.fig_ablation_paired(('ideal', 'n2', 'n8', 'noise_nofusion', 'comm_noise'), 'ablation_paired_main',
                                 ' Five of the test settings; all of them are in the ablation_paired figure.')
        self.fig_semantics_check()
        self.fig_seeds()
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
