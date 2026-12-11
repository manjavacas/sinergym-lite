"""Compare the results of several runs: metrics, time series and training curves.

Usage:
    uv run python scripts/plot_stats.py                              # all runs in out/results
    uv run python scripts/plot_stats.py rbc ppo sac --reference rbc  # selected runs
    uv run python scripts/plot_stats.py out/tuning/<study>           # runs in another folder
    uv run python scripts/plot_stats.py rbc ppo --start 2023-01-10 --end 2023-01-16

Runs are given by name (folders of --results-dir), by folder, or by a folder of runs (all
the runs it contains).

Figures (written to out/plots/):
    comparison.png     energy, comfort, reward, COP and electricity savings of each run
                       with respect to the reference run (table: comparison.csv)
    timeseries.png     outdoor temperature, HVAC electricity and comfort violation of each
                       run, per day (per hour for short periods), and the distribution of
                       the air temperature of the zones
    training.png       evaluations made during the training of the RL runs

The time series are those of episode.csv (first evaluation episode); the metrics are those
of summary.json (mean over the evaluation episodes). Each run keeps its colour in all the
figures. Runs are compared only over the same period: a warning is printed when their
periods differ.

scripts/plot_control.py shows one run in detail with the style, the run data (Run) and the
figure helpers of this module.
"""

import argparse
import os
from typing import List, Optional, Sequence

import matplotlib

if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
    matplotlib.use('Agg')  # no display: write files only

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from sinergym_lite.utils.constants import OUTPUT_DIR  # noqa: E402
from sinergym_lite.utils.evaluation import (  # noqa: E402
    RESULTS_DIR,
    ZONES,
    comfort_bounds,
    load_run,
    print_header,
)
from sinergym_lite.utils.logger import success, warning  # noqa: E402

# ----------------------------------- Style ----------------------------------- #

# Categorical colours, assigned to runs (and zones) in this order
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT_SECONDARY = '#191919', '#666666'
GRID, BAND, NEUTRAL = '#e6e6e6', '#efefef', '#8c8c8c'
# Sequential ramp (valve opening)
SEQUENTIAL = LinearSegmentedColormap.from_list('open', ['#f4f8fd', '#84b9f3', '#1757ac'])

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': GRID,
    'axes.labelcolor': TEXT_SECONDARY,
    'axes.titlecolor': TEXT,
    'axes.titlesize': 10,
    'axes.titlelocation': 'left',
    'axes.labelsize': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.axisbelow': True,
    'grid.color': GRID,
    'grid.linewidth': 0.8,
    'xtick.color': TEXT_SECONDARY,
    'ytick.color': TEXT_SECONDARY,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'lines.linewidth': 1.5,
    'lines.solid_capstyle': 'round',
    'lines.solid_joinstyle': 'round',
    'legend.frameon': False,
    'legend.fontsize': 8,
    'font.size': 9,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


# ----------------------------------- Runs ----------------------------------- #


class Run:
    """Results of one run: episode data, metrics and, for RL runs, training logs.

    Attributes:
        dir (str): Folder of the run.
        name (str): Name of the run (folder name).
        color (str): Colour of the run in the figures.
        data (pd.DataFrame): ``episode.csv``, indexed by the date and time at the end of
            each simulation step.
        summary (dict): ``summary.json``.
        step_hours (float): Simulation step [h].
        evaluations (Optional[pd.DataFrame]): ``evaluations.csv`` (runs of ``rl.py``), or
            None if the run has no evaluations made during training.
        progress (Optional[pd.DataFrame]): ``progress.csv`` (runs of ``rl.py``).
    """

    def __init__(self, run_dir: str, color: str = SERIES[0]):
        """Read the files of a run.

        Args:
            run_dir (str): Folder of the run.
            color (str): Colour of the run in the figures. Defaults to the first colour of
                ``SERIES``.
        """
        self.dir = run_dir
        self.name = os.path.basename(os.path.normpath(run_dir))
        self.color = color
        self.data, self.summary = load_run(run_dir)
        self.step_hours = self.summary['simulation_step_s'] / 3600
        evaluations = self._read_csv('evaluations.csv')
        self.evaluations = evaluations if evaluations is not None and len(evaluations) else None
        self.progress = self._read_csv('progress.csv')

    def _read_csv(self, file_name: str) -> Optional[pd.DataFrame]:
        """Read a CSV file of the run folder, if it exists.

        Args:
            file_name (str): File name, e.g. ``'evaluations.csv'``.

        Returns:
            Optional[pd.DataFrame]: Content of the file, or None if it does not exist.
        """
        path = os.path.join(self.dir, file_name)
        return pd.read_csv(path) if os.path.isfile(path) else None

    @property
    def has_training(self) -> bool:
        """Whether the run has evaluations made during training (runs of ``rl.py``).

        Returns:
            bool: True if ``evaluations.csv`` has at least one row.
        """
        return self.evaluations is not None

    def period(self) -> tuple:
        """Period of the episode data.

        Returns:
            tuple: ``start`` and ``end`` of ``summary.json`` (text dates).
        """
        return self.summary['start'], self.summary['end']

    def training_reward(self) -> Optional[pd.Series]:
        """Mean reward of the last 100 training episodes, logged by stable-baselines3.

        Returns:
            Optional[pd.Series]: ``rollout/ep_rew_mean`` indexed by training episodes, or
            None if the run has no training logs.
        """
        key = 'rollout/ep_rew_mean'
        evals = self.evaluations
        if evals is None or self.progress is None or key not in self.progress:
            return None
        steps_per_episode = (evals['training_timesteps'] / evals['training_episodes']).iloc[0]
        progress = self.progress.dropna(subset=[key])
        episodes = progress['time/total_timesteps'] / steps_per_episode
        return pd.Series(progress[key].to_numpy(), index=episodes.to_numpy())

    def window(self, start=None, end=None) -> pd.DataFrame:
        """Episode data of the simulation steps whose middle lies between two dates.

        A step that ends at midnight belongs to the day before.

        Args:
            start (Optional[str]): First date. Defaults to None (start of the data).
            end (Optional[str]): Last date, included. Defaults to None (end of the data).

        Returns:
            pd.DataFrame: Rows of ``data``, indexed by the end of each step.
        """
        middle = self.data.index - pd.Timedelta(hours=self.step_hours / 2)
        rows = pd.Series(np.arange(len(middle)), index=middle).loc[start:end]
        return self.data.iloc[rows.to_numpy()]

    def violation(self) -> pd.DataFrame:
        """Comfort violation of each zone and simulation step.

        Returns:
            pd.DataFrame: Distance to the comfort range of the reward × step length [Kh],
            one column per zone of ``ZONES``.
        """
        values = self.data[[f'{z}_air_temperature' for z in ZONES]].to_numpy()
        low, high = comfort_bounds(self.data)
        distance = np.maximum(low - values, 0) + np.maximum(values - high, 0)
        return pd.DataFrame(distance * self.step_hours, index=self.data.index, columns=ZONES)

    def resample(self, freq: str, start=None, end=None) -> pd.DataFrame:
        """Outdoor temperature, HVAC electricity and comfort violation per period.

        Args:
            freq (str): pandas frequency (``'D'`` or ``'h'``).
            start (Optional[str]): First date of the data. Defaults to None (first row).
            end (Optional[str]): Last date of the data. Defaults to None (last row).

        Returns:
            pd.DataFrame: Columns ``outdoor`` [C], ``electricity`` [kWh] and ``violation``
            (sum over the zones) [Kh].
        """
        data = self.window(start, end)
        frame = pd.DataFrame({
            'outdoor': data['outdoor_temperature'],
            'electricity': data['hvac_electricity_demand_rate'] * self.step_hours / 1000,
            'violation': self.violation().loc[data.index].sum(axis=1),
        })
        # Index at the middle of each step, so that a step belongs to the right period
        frame = frame.set_axis(frame.index - pd.Timedelta(hours=self.step_hours / 2))
        return frame.resample(freq).agg(
            {'outdoor': 'mean', 'electricity': 'sum', 'violation': 'sum'}
        )


def run_folders(names: Sequence[str], results_dir: str = RESULTS_DIR) -> List[str]:
    """Folders of runs given by name, by folder or by a folder of runs.

    A name is looked up in ``results_dir``; a folder without ``summary.json`` is replaced
    by the run folders it contains, sorted by name. Folders without ``episode.csv`` and
    ``summary.json`` are skipped with a warning.

    Args:
        names (Sequence[str]): Run names, run folders or folders of runs.
        results_dir (str): Folder of the runs given by name. Defaults to ``RESULTS_DIR``.

    Returns:
        List[str]: Run folders.
    """
    folders = []
    for name in names:
        folder = name if os.path.isdir(name) else os.path.join(results_dir, name)
        if os.path.isdir(folder) and not os.path.isfile(os.path.join(folder, 'summary.json')):
            folders.extend(sorted(
                os.path.join(folder, n) for n in os.listdir(folder)
                if os.path.isfile(os.path.join(folder, n, 'summary.json'))
            ))
        else:
            folders.append(folder)
    runs = []
    for folder in folders:
        if all(os.path.isfile(os.path.join(folder, f)) for f in ('episode.csv', 'summary.json')):
            runs.append(folder)
        else:
            warning(f'Skipping {folder}: no episode.csv and summary.json.')
    return runs


# -------------------------------- Figure helpers -------------------------------- #


def fixed_comfort_range(data: pd.DataFrame) -> Optional[tuple]:
    """Comfort range of a run, if it is the same for all the zones and steps.

    Args:
        data (pd.DataFrame): Episode data.

    Returns:
        Optional[tuple]: ``(low, high)`` [C], or None if the range changes.
    """
    low, high = comfort_bounds(data)
    if low.size and np.ptp(low) == 0 and np.ptp(high) == 0:
        return float(low.flat[0]), float(high.flat[0])
    return None


def format_dates(ax: plt.Axes) -> None:
    """Set concise date labels on the x axis.

    Args:
        ax (plt.Axes): Axes with dates on the x axis.
    """
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def legend_above(fig: plt.Figure, handles: list, labels: List[str], y: float = 1.0) -> None:
    """Add a figure legend above the axes.

    Args:
        fig (plt.Figure): Figure.
        handles (list): Legend handles.
        labels (List[str]): Labels of the handles.
        y (float): Vertical position of the bottom of the legend, in figure coordinates.
            Defaults to 1.0 (above the axes).
    """
    fig.legend(handles, labels, loc='lower center', ncol=min(len(handles), 8),
               bbox_to_anchor=(0.5, y))


def legend_below(fig: plt.Figure, handles: list, labels: List[str]) -> None:
    """Add a figure legend below the axes.

    Args:
        fig (plt.Figure): Figure.
        handles (list): Legend handles.
        labels (List[str]): Labels of the handles.
    """
    fig.legend(handles, labels, loc='upper center', ncol=min(len(handles), 8),
               bbox_to_anchor=(0.5, 0))


def line_handle(color: str, **kwargs) -> plt.Line2D:
    """Legend handle of a line.

    Args:
        color (str): Line colour.
        **kwargs: Other ``Line2D`` arguments (``linestyle``, ``marker``...).

    Returns:
        plt.Line2D: Handle.
    """
    return plt.Line2D([], [], color=color, linewidth=kwargs.pop('linewidth', 2), **kwargs)


# ------------------------------ Comparison figures ------------------------------ #

# Metrics of the comparison figure: (key, title, label of the values, number format)
METRICS = [
    ('hvac_electricity_kWh', 'HVAC electricity', 'Electricity [kWh]', '{:,.0f}'),
    ('violation_Kh', 'Comfort violation', 'Violation [Kh]', '{:,.0f}'),
    ('comfort_%_per_zone', 'Time in comfort range (mean over the zones)', 'Time [%]', '{:.1f}'),
    ('reward', 'Cumulative reward', 'Reward', '{:,.0f}'),
    ('seasonal_COP', 'Seasonal COP', 'COP [-]', '{:.2f}'),
    ('electricity_savings_%', 'Electricity savings vs {reference}', 'Savings [%]', '{:+.1f}'),
]

# Metrics of the training figure: (column of evaluations.csv or 'training', title, label of
# the values)
TRAINING_METRICS = [
    ('reward', 'Evaluation reward', 'Reward'),
    ('hvac_electricity_kWh', 'Evaluation: HVAC electricity', 'Electricity [kWh]'),
    ('violation_Kh', 'Evaluation: comfort violation', 'Violation [Kh]'),
    ('comfort_%_per_zone', 'Evaluation: time in comfort range', 'Time [%]'),
]
TRAINING_CURVE = ('training', 'Training episode reward (mean of the last 100)', 'Reward')


def find_runs(names: List[str], results_dir: str, reference: str) -> List[str]:
    """Run folders to compare.

    At most ``len(SERIES)`` runs are returned.

    Args:
        names (List[str]): Run names (in ``results_dir``), run folders or folders of runs
            (see :func:`run_folders`). Empty: all the runs of ``results_dir``,
            sorted by name with the reference first.
        results_dir (str): Folder of the runs given by name.
        reference (str): Name of the reference run.

    Returns:
        List[str]: Run folders.
    """
    if names:
        folders = run_folders(names, results_dir)
    else:
        folders = run_folders([results_dir], results_dir) if os.path.isdir(results_dir) else []
        folders.sort(key=lambda f: os.path.basename(f) != reference)
    if len(folders) > len(SERIES):
        warning(f'Only the first {len(SERIES)} runs are plotted.')
    return folders[: len(SERIES)]


def plot_comparison(runs: List[Run], reference: Run, output: str) -> None:
    """Write ``comparison.png`` and ``comparison.csv``: main metrics of each run.

    The electricity savings are computed with respect to ``reference``.

    Args:
        runs (List[Run]): Runs.
        reference (Run): Reference run of the savings.
        output (str): Folder of the figures.
    """
    ref_energy = reference.summary['hvac_electricity_kWh']
    table = pd.DataFrame([r.summary for r in runs]).set_index('name')
    table['electricity_savings_%'] = (ref_energy - table['hvac_electricity_kWh']) / ref_energy * 100
    table.to_csv(os.path.join(output, 'comparison.csv'))

    fig, axes = plt.subplots(2, 3, figsize=(12, 1.6 + 0.9 * len(runs)), layout='constrained')
    y = np.arange(len(runs))
    for ax, (key, title, label, fmt) in zip(axes.flat, METRICS):
        values = table[key].astype(float).fillna(0).to_numpy()
        bars = ax.barh(y, values, height=0.55, color=[r.color for r in runs])
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=3,
                     color=TEXT, fontsize=8)
        ax.set_title(title.format(reference=reference.name))
        ax.set_xlabel(label)
        ax.set_ylabel('Run')
        ax.set_yticks(y, [r.name for r in runs], color=TEXT)
        ax.invert_yaxis()
        ax.grid(axis='y', visible=False)
        ax.axvline(0, color=NEUTRAL, linewidth=0.8)
        ax.margins(x=0.25)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}' if abs(v) >= 100
                                                   else f'{v:g}'))
    fig.suptitle('Comparison of runs', x=0.01, ha='left', color=TEXT, fontweight='bold')
    fig.savefig(os.path.join(output, 'comparison.png'))


def plot_timeseries(runs: List[Run], output: str, start=None, end=None) -> None:
    """Write ``timeseries.png``: outdoor temperature, electricity and comfort violation per day
    (per hour for periods of up to 7 days), and the distribution of the zone temperatures.

    Args:
        runs (List[Run]): Runs; the outdoor temperature is the one of the first run.
        output (str): Folder of the figures.
        start (Optional[str]): First date. Defaults to None (start of the data).
        end (Optional[str]): Last date. Defaults to None (end of the data).
    """
    span = runs[0].window(start, end).index
    hourly = len(span) > 0 and (span[-1] - span[0]) <= pd.Timedelta(days=7)
    freq, unit = ('h', 'hour') if hourly else ('D', 'day')
    series = {r.name: r.resample(freq, start, end) for r in runs}

    fig = plt.figure(figsize=(12, 11.5), layout='constrained')
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.2, 1.6], hspace=0.04)
    axes = top.subplots(3, 1, sharex=True, height_ratios=[1, 1.4, 1.4])
    axes[0].plot(series[runs[0].name]['outdoor'], color=NEUTRAL)
    for run in runs:
        frame = series[run.name]
        axes[1].plot(frame['electricity'], color=run.color)
        axes[2].plot(frame['violation'], color=run.color)
    titles = [f'Outdoor temperature, mean per {unit}', f'HVAC electricity per {unit}',
              f'Comfort violation per {unit}, sum over the {len(ZONES)} zones']
    labels = ['Temperature [C]', 'Electricity [kWh]', 'Violation [Kh]']
    for ax, title, label in zip(axes, titles, labels):
        ax.set_title(title)
        ax.set_ylabel(label)
        ax.set_xlabel('Date and time' if hourly else 'Date')
        ax.tick_params(labelbottom=True)
    format_dates(axes[-1])
    plot_temperature_distribution(bottom.subplots(), runs, start, end)
    legend_above(fig, [line_handle(r.color) for r in runs], [r.name for r in runs])
    fig.savefig(os.path.join(output, 'timeseries.png'))


def plot_temperature_distribution(ax: plt.Axes, runs: List[Run], start=None, end=None,
                                  bin_width: float = 0.25) -> None:
    """Draw the distribution of the air temperature of the zones of each run.

    Every zone and simulation step of the period counts once (no mean over the zones), so
    the time each zone spends outside its comfort range is visible; the legend gives that
    time below and above the range. With the same fixed comfort range in all the runs, the
    x axis is the air temperature and the range is shaded; otherwise (random setpoints) it
    is the distance to the centre of the range of each zone and step.

    Args:
        ax (plt.Axes): Axes.
        runs (List[Run]): Runs.
        start (Optional[str]): First date. Defaults to None (start of the data).
        end (Optional[str]): Last date. Defaults to None (end of the data).
        bin_width (float): Width of the bins [C]. Defaults to 0.25.
    """
    bands = {fixed_comfort_range(r.data) for r in runs}
    band = bands.pop() if len(bands) == 1 else None
    samples, widths = {}, set()
    for run in runs:
        data = run.window(start, end)
        temps = data[[f'{z}_air_temperature' for z in ZONES]].to_numpy()
        low, high = comfort_bounds(data)
        values = temps if band is not None else temps - (low + high) / 2
        samples[run.name] = (values.ravel(), 100 * np.mean(temps < low),
                             100 * np.mean(temps > high))
        widths.update(np.unique(np.round(high - low, 6)).tolist())

    first = min(np.floor(v.min() / bin_width) for v, _, _ in samples.values()) * bin_width
    last = max(np.ceil(v.max() / bin_width) for v, _, _ in samples.values()) * bin_width
    edges = np.arange(first, last + bin_width / 2, bin_width)
    if len(edges) < 2:
        edges = np.array([first, first + bin_width])
    for run in runs:
        values, below, above = samples[run.name]
        share = 100 * np.histogram(values, edges)[0] / max(values.size, 1)
        used = np.flatnonzero(share)  # bins between the lowest and the highest value
        first_bin, last_bin = (used[0], used[-1] + 1) if used.size else (0, len(share))
        ax.stairs(share[first_bin:last_bin], edges[first_bin:last_bin + 1], color=run.color,
                  linewidth=1.5, label=f'{run.name}: {below:.1f} % below, {above:.1f} % above')
    if band is not None:
        ax.axvspan(*band, color=BAND, zorder=0, linewidth=0)
        ax.set_xlabel('Air temperature [C]')
    else:
        if len(widths) == 1:
            half = widths.pop() / 2
            ax.axvspan(-half, half, color=BAND, zorder=0, linewidth=0)
        ax.set_xlabel('Air temperature minus the centre of the comfort range [C]')
    ax.set_ylabel(f'Time per {bin_width:g} C bin [%]')
    ax.set_title(f'Distribution of the air temperature of the {len(ZONES)} zones (every zone '
                 'and step), comfort range shaded; time outside the range in the legend')
    ax.legend(loc='upper right')


def plot_training(runs: List[Run], reference: Run, output: str) -> None:
    """Write ``training.png``: metrics of the evaluations made during training.

    Only runs with ``evaluations.csv`` (runs of ``rl.py``) are drawn; nothing is written if
    there are none. The metric of the reference run is drawn as a horizontal line when it
    is not an RL run and covers the same period.

    Args:
        runs (List[Run]): Runs.
        reference (Run): Reference run.
        output (str): Folder of the figures.
    """
    rl_runs = [r for r in runs if r.has_training]
    if not rl_runs:
        return
    panels = list(TRAINING_METRICS)
    curves = {r.name: r.training_reward() for r in rl_runs}
    if any(c is not None for c in curves.values()):
        panels.append(TRAINING_CURVE)

    columns = 3
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.3 * rows), sharex=True,
                             layout='constrained', squeeze=False)
    same_period = all(r.period() == reference.period() for r in rl_runs)
    for ax, (key, title, label) in zip(axes.flat, panels):
        for run in rl_runs:
            evals = run.evaluations
            if evals is not None and key in evals:
                ax.plot(evals['training_episodes'], evals[key], color=run.color,
                        marker='o', markersize=5, markeredgecolor='white', markeredgewidth=1)
            elif key == 'training' and curves[run.name] is not None:
                ax.plot(curves[run.name], color=run.color)
        if key in reference.summary and reference not in rl_runs and same_period:
            ax.axhline(reference.summary[key], color=NEUTRAL, linewidth=1)
            ax.annotate(reference.name, (0, reference.summary[key]),
                        xycoords=('axes fraction', 'data'), xytext=(2, 3),
                        textcoords='offset points', ha='left', color=TEXT_SECONDARY,
                        fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(label)
        ax.set_xlabel('Training episodes')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(labelbottom=True)
    for ax in axes.flat[len(panels):]:
        ax.remove()
    legend_above(fig, [line_handle(r.color) for r in rl_runs], [r.name for r in rl_runs])
    fig.savefig(os.path.join(output, 'training.png'))


def main() -> None:
    """Read the command-line arguments and write the figures of the selected runs.

    Raises:
        SystemExit: If no run is found.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('runs', nargs='*',
                        help='run names, run folders or folders of runs (default: all runs)')
    parser.add_argument('--results-dir', default=RESULTS_DIR, help='folder of the runs')
    parser.add_argument('--output', default=os.path.join(OUTPUT_DIR, 'plots'),
                        help='folder of the figures')
    parser.add_argument('--reference', default='rbc',
                        help='run used for the savings (default: rbc, or the first run)')
    parser.add_argument('--start', help='first date of the time series, e.g. 2023-01-10')
    parser.add_argument('--end', help='last date of the time series, e.g. 2023-01-17')
    parser.add_argument('--show', action='store_true', help='open the figures')
    args = parser.parse_args()

    folders = find_runs(args.runs, args.results_dir, args.reference)
    if not folders:
        raise SystemExit(f'No runs found in {args.results_dir}.')
    runs = [Run(folder, color) for folder, color in zip(folders, SERIES)]
    reference = next((r for r in runs if r.name == args.reference), runs[0])
    os.makedirs(args.output, exist_ok=True)
    print_header('Figures', {
        'runs': ', '.join(r.name for r in runs),
        'reference': reference.name,
        'output': args.output,
    })

    periods = {r.name: r.period() for r in runs}
    if len(set(periods.values())) > 1:
        warning('The runs cover different periods, their totals are not comparable:')
        for name, (first, last) in periods.items():
            warning(f'  {name}: {first} - {last}')
    end = f'{args.end} 23:59:59' if args.end else None

    plot_comparison(runs, reference, args.output)
    plot_timeseries(runs, args.output, args.start, end)
    plot_training(runs, reference, args.output)

    success(f'Figures saved in {args.output}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
