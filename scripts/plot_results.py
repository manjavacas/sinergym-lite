"""Plot and compare the results saved in out/results.

Usage:
    uv run python scripts/plot_results.py                    # all runs
    uv run python scripts/plot_results.py rbc ppo random     # selected runs
    uv run python scripts/plot_results.py rbc ppo --detail ppo --start 2023-01-10 --end 2023-01-17

Figures (written to out/plots/):
    comparison.png     energy, comfort, reward, COP and electricity savings of each run
                       with respect to the reference run (table: comparison.csv)
    timeseries.png     outdoor temperature, HVAC electricity, mean zone temperature and
                       comfort violation of each run, per day (per hour for short periods)
    training.png       evaluations made during the training of the RL runs
    detail_<run>.png   zone and water temperatures, electric power and valve states of each
                       run, per simulation step (daily means for periods over 14 days)

The time series are those of episode.csv (first evaluation episode); the metrics are those
of summary.json (mean over the evaluation episodes).

Each run keeps its colour in all the figures. Runs are compared only over the same
period: a warning is printed when their periods differ.
"""

import argparse
import os
from typing import List, Optional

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

# Metrics of the comparison figure: (key, title, number format)
METRICS = [
    ('hvac_electricity_kWh', 'HVAC electricity [kWh]', '{:,.0f}'),
    ('violation_Kh', 'Comfort violation [Kh]', '{:,.0f}'),
    ('comfort_%_per_zone', 'Time in comfort range [%]', '{:.1f}'),
    ('reward', 'Cumulative reward', '{:,.0f}'),
    ('seasonal_COP', 'Seasonal COP', '{:.2f}'),
    ('electricity_savings_%', 'Electricity savings vs {reference} [%]', '{:+.1f}'),
]

# Metrics of the evaluations during training: (column, title)
TRAINING_METRICS = [
    ('reward', 'Evaluation reward'),
    ('hvac_electricity_kWh', 'HVAC electricity [kWh]'),
    ('violation_Kh', 'Comfort violation [Kh]'),
    ('comfort_%_per_zone', 'Time in comfort range [%]'),
]


# ----------------------------------- Data ----------------------------------- #


class Run:
    """Results of one run: episode data, metrics and, for RL runs, training logs."""

    def __init__(self, run_dir: str, color: str):
        """Read the files of a run.

        Args:
            run_dir (str): Folder of the run.
            color (str): Colour of the run in all the figures.
        """
        self.dir = run_dir
        self.name = os.path.basename(os.path.normpath(run_dir))
        self.color = color
        self.data, self.summary = load_run(run_dir)
        self.step_hours = self.summary['simulation_step_s'] / 3600
        self.evaluations = self._read_csv('evaluations.csv')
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

    def period(self) -> tuple:
        """Period of the episode data.

        Returns:
            tuple: ``start`` and ``end`` of ``summary.json`` (text dates).
        """
        return self.summary['start'], self.summary['end']

    def resample(self, freq: str, start=None, end=None) -> pd.DataFrame:
        """Outdoor temperature, HVAC electricity, zone temperature and violation per period.

        Args:
            freq (str): pandas frequency (``'D'`` or ``'h'``).
            start (Optional[str]): First date of the data. Defaults to None (first row).
            end (Optional[str]): Last date of the data. Defaults to None (last row).

        Returns:
            pd.DataFrame: Columns ``outdoor``, ``electricity`` [kWh], ``zone_T`` [C] and
            ``violation`` [Kh].
        """
        data = self.data.loc[start:end]
        # Index at the middle of each step, so that a step belongs to the right period
        data = data.set_axis(data.index - pd.Timedelta(hours=self.step_hours / 2))
        temps = data[[f'{z}_air_temperature' for z in ZONES]]
        low, high = comfort_bounds(data)
        values = temps.to_numpy()
        violation = (np.maximum(low - values, 0) + np.maximum(values - high, 0)).sum(axis=1)
        frame = pd.DataFrame({
            'outdoor': data['outdoor_temperature'],
            'electricity': data['hvac_electricity_demand_rate'] * self.step_hours / 1000,
            'zone_T': temps.mean(axis=1),
            'violation': violation * self.step_hours,
        })
        return frame.resample(freq).agg(
            {'outdoor': 'mean', 'electricity': 'sum', 'zone_T': 'mean', 'violation': 'sum'}
        )


def find_runs(names: List[str], results_dir: str, reference: Optional[str]) -> List[str]:
    """Run folders to plot.

    Folders without ``episode.csv`` and ``summary.json`` are skipped with a warning, and at
    most ``len(SERIES)`` runs are returned.

    Args:
        names (List[str]): Run names (in ``results_dir``) or folders. Empty: all the runs
            of ``results_dir``, sorted by name with the reference first.
        results_dir (str): Folder of the runs.
        reference (Optional[str]): Reference run.

    Returns:
        List[str]: Run folders.
    """
    if names:
        folders = [n if os.path.isdir(n) else os.path.join(results_dir, n) for n in names]
    else:
        folders = sorted(
            os.path.join(results_dir, n)
            for n in (os.listdir(results_dir) if os.path.isdir(results_dir) else [])
        )
        folders.sort(key=lambda f: os.path.basename(f) != reference)
    runs = []
    for folder in folders:
        if all(os.path.isfile(os.path.join(folder, f)) for f in ('episode.csv', 'summary.json')):
            runs.append(folder)
        else:
            warning(f'Skipping {folder}: no episode.csv and summary.json.')
    if len(runs) > len(SERIES):
        warning(f'Only the first {len(SERIES)} runs are plotted.')
    return runs[: len(SERIES)]


# --------------------------------- Figures --------------------------------- #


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


def legend_above(fig: plt.Figure, runs: List[Run], y: float = 1.0) -> None:
    """Add a figure legend with one entry per run.

    Args:
        fig (plt.Figure): Figure.
        runs (List[Run]): Runs, in legend order.
        y (float): Vertical position of the bottom of the legend, in figure coordinates.
            Defaults to 1.0 (above the axes).
    """
    handles = [plt.Line2D([], [], color=r.color, linewidth=2) for r in runs]
    fig.legend(handles, [r.name for r in runs], loc='lower center', ncol=min(len(runs), 8),
               bbox_to_anchor=(0.5, y))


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
    for ax, (key, title, fmt) in zip(axes.flat, METRICS):
        values = table[key].astype(float).fillna(0).to_numpy()
        bars = ax.barh(y, values, height=0.55, color=[r.color for r in runs])
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=3,
                     color=TEXT, fontsize=8)
        ax.set_title(title.format(reference=reference.name))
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
    """Write ``timeseries.png``: outdoor temperature, electricity, zone temperature and
    comfort violation per day (per hour for periods of up to 7 days).

    Args:
        runs (List[Run]): Runs; the outdoor temperature is the one of the first run.
        output (str): Folder of the figures.
        start (Optional[str]): First date. Defaults to None (start of the data).
        end (Optional[str]): Last date. Defaults to None (end of the data).
    """
    band = fixed_comfort_range(runs[0].data)
    span = runs[0].data.loc[start:end].index
    hourly = len(span) > 0 and (span[-1] - span[0]) <= pd.Timedelta(days=7)
    freq, unit = ('h', 'hour') if hourly else ('D', 'day')
    series = {r.name: r.resample(freq, start, end) for r in runs}

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True, layout='constrained',
                             height_ratios=[1, 1.4, 1.4, 1.4])
    axes[0].plot(series[runs[0].name]['outdoor'], color=NEUTRAL)
    axes[0].set_title(f'Outdoor temperature [C], mean per {unit}')
    for run in runs:
        frame = series[run.name]
        axes[1].plot(frame['electricity'], color=run.color)
        axes[2].plot(frame['zone_T'], color=run.color)
        axes[3].plot(frame['violation'], color=run.color)
    axes[1].set_title(f'HVAC electricity [kWh per {unit}]')
    if band is not None:
        axes[2].axhspan(*band, color=BAND, zorder=0, linewidth=0)
        axes[2].set_title(f'Mean zone air temperature [C], comfort range shaded, mean per {unit}')
    else:
        axes[2].set_title(f'Mean zone air temperature [C], mean per {unit}')
    axes[3].set_title(f'Comfort violation [Kh per {unit}]')
    format_dates(axes[-1])
    legend_above(fig, runs)
    fig.savefig(os.path.join(output, 'timeseries.png'))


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
    rl_runs = [r for r in runs if r.evaluations is not None and len(r.evaluations)]
    if not rl_runs:
        return
    panels = list(TRAINING_METRICS)
    if any(r.progress is not None and 'rollout/ep_rew_mean' in r.progress for r in rl_runs):
        panels.append(('rollout/ep_rew_mean', 'Training episode reward (mean of the last 100)'))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4),
                             layout='constrained', squeeze=False)
    for ax, (key, title) in zip(axes[0], panels):
        for run in rl_runs:
            evals = run.evaluations
            if key in evals:
                ax.plot(evals['training_episodes'], evals[key], color=run.color,
                        marker='o', markersize=5, markeredgecolor='white', markeredgewidth=1)
            elif run.progress is not None and key in run.progress:
                steps_per_episode = (evals['training_timesteps'] / evals['training_episodes']).iloc[0]
                progress = run.progress.dropna(subset=[key])
                ax.plot(progress['time/total_timesteps'] / steps_per_episode, progress[key],
                        color=run.color)
        same_period = all(r.period() == reference.period() for r in rl_runs)
        if key in reference.summary and reference not in rl_runs and same_period:
            ax.axhline(reference.summary[key], color=NEUTRAL, linewidth=1)
            ax.annotate(reference.name, (1, reference.summary[key]), xycoords=('axes fraction', 'data'),
                        xytext=(-2, 3), textcoords='offset points', ha='right', color=TEXT_SECONDARY,
                        fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('Training episodes')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    legend_above(fig, rl_runs)
    fig.savefig(os.path.join(output, 'training.png'))


def plot_detail(run: Run, output: str, start=None, end=None) -> None:
    """Write ``detail_<run>.png``: temperatures, electric power and valve states of a run.

    Values per simulation step, or daily means for periods over 14 days.

    Args:
        run (Run): Run.
        output (str): Folder of the figures.
        start (Optional[str]): First date. Defaults to None (start of the data).
        end (Optional[str]): Last date. Defaults to None (end of the data).
    """
    data = run.data.loc[start:end]
    daily = len(data) > 0 and (data.index[-1] - data.index[0]) > pd.Timedelta(days=14)
    if daily:
        data = data.set_axis(data.index - pd.Timedelta(hours=run.step_hours / 2))
        data = data.resample('D').mean()
        edges = np.append(data.index, data.index[-1] + pd.Timedelta(days=1))
        suffix, drawstyle = ' (daily mean)', 'default'
    else:
        step = pd.Timedelta(hours=run.step_hours)
        edges = np.append(data.index - step, data.index[-1])
        suffix, drawstyle = '', 'steps-pre'

    fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True, layout='constrained',
                             height_ratios=[2.2, 1, 1.6, 1.2, 1.2])
    ax = axes[0]
    band = fixed_comfort_range(run.data)
    low, high = comfort_bounds(data)
    for i, (zone, color) in enumerate(zip(ZONES, SERIES)):
        ax.plot(data[f'{zone}_air_temperature'], color=color, label=zone)
        if band is None:  # comfort range of each zone: centre as a thin dashed line
            ax.plot(data.index, (low[:, i] + high[:, i]) / 2, color=color, linewidth=0.8,
                    linestyle='--', drawstyle=drawstyle)
    if band is not None:
        ax.axhspan(*band, color=BAND, zorder=0, linewidth=0)
        ax.set_title(f'Zone air temperature [C], comfort range shaded{suffix}')
    else:
        ax.set_title(f'Zone air temperature [C], centre of the comfort range dashed{suffix}')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=len(ZONES))

    axes[1].plot(data['outdoor_temperature'], color=NEUTRAL)
    axes[1].set_title(f'Outdoor temperature [C]{suffix}')

    ax = axes[2]
    ax.plot(data['supply_water_setpoint'], color=SERIES[0], drawstyle=drawstyle,
            label='supply setpoint (action)')
    ax.plot(data['heat_pump_supply_temperature'], color=SERIES[1], label='heat pump outlet')
    if 'buffer_tank_temperature' in data:
        ax.plot(data['buffer_tank_temperature'], color=SERIES[2], label='buffer tank (mean)')
    ax.set_title(f'Water temperature [C]{suffix}')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=3)

    axes[3].plot(data['hvac_electricity_demand_rate'] / 1000, color=SERIES[0], drawstyle=drawstyle)
    axes[3].set_title(f'HVAC electric power [kW]{suffix}')

    ax = axes[4]
    valves = data[[f'{z}_valve' for z in ZONES]].to_numpy().T
    mesh = ax.pcolormesh(mdates.date2num(edges), np.arange(len(ZONES) + 1), valves,
                         cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(ZONES)) + 0.5, ZONES)
    ax.invert_yaxis()
    ax.grid(False)
    ax.set_title('Fraction of the day with the valve open' if daily else 'Valve open (dark) / closed')
    if daily:
        fig.colorbar(mesh, ax=ax, fraction=0.02, pad=0.01)
    ax.xaxis_date()
    format_dates(ax)
    fig.suptitle(run.name, x=0.01, ha='left', color=TEXT, fontweight='bold')
    fig.savefig(os.path.join(output, f'detail_{run.name}.png'))


# ----------------------------------- Main ----------------------------------- #


def main() -> None:
    """Read the command-line arguments and write the figures of the selected runs.

    Raises:
        SystemExit: If no run is found.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('runs', nargs='*', help='run names or folders (default: all runs)')
    parser.add_argument('--results-dir', default=RESULTS_DIR, help='folder of the runs')
    parser.add_argument('--output', default=os.path.join(OUTPUT_DIR, 'plots'),
                        help='folder of the figures')
    parser.add_argument('--reference', default='rbc',
                        help='run used for the savings (default: rbc, or the first run)')
    parser.add_argument('--detail', nargs='*', default=None,
                        help='runs with a detail figure (default: all; no names: none)')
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
    detail = args.detail if args.detail is not None else [r.name for r in runs]
    for run in runs:
        if run.name in detail:
            plot_detail(run, args.output, args.start, end)

    success(f'Figures saved in {args.output}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
