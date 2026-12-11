"""Show one run in detail: training curves and the control of the building over the episode.

Usage:
    uv run python scripts/plot_control.py ppo                          # whole episode
    uv run python scripts/plot_control.py ppo --start 2023-01-15 --end 2023-01-21
    uv run python scripts/plot_control.py ppo --reference rbc-continuous
    uv run python scripts/plot_control.py out/tuning/<study>/trial-3 --no-reference

The run is given by name (folder of --results-dir) or by folder. The reference run (default:
rbc, if it exists) is drawn in grey when it covers the same period.

Figures (written to out/plots/<run>/):
    training.png    evaluations made during training (runs of rl.py): reward per heating
                    season (mean and standard deviation over the evaluation episodes, with
                    the evaluation of the saved best_model and the mean training reward),
                    HVAC electricity and comfort violation
    episode.png     first evaluation episode (episode.csv), per day (per hour for periods
                    of up to 7 days): air temperature of each zone (mean, and band from
                    the minimum to the maximum; grid, with the comfort violation and the
                    time below the comfort range of the run and the reference run in the
                    titles), outdoor temperature, water temperatures (supply setpoint and
                    buffer tank), HVAC electricity and fraction of the time each valve is
                    open

episode.png covers the whole episode (the heating season) unless --start or --end is given.
scripts/plot_stats.py compares runs.
"""

import argparse
import os
from typing import Dict, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from plot_stats import (
    BAND,
    NEUTRAL,
    SEQUENTIAL,
    SERIES,
    TEXT,
    TEXT_SECONDARY,
    Run,
    format_dates,
    legend_below,
    line_handle,
    run_folders,
)

from sinergym_lite.utils.constants import OUTPUT_DIR
from sinergym_lite.utils.evaluation import RESULTS_DIR, ZONES, comfort_bounds, print_header
from sinergym_lite.utils.logger import console, success, warning

# Panels of the training figure: (column of evaluations.csv or 'training', title, label of
# the values)
TRAINING_PANELS = [
    ('reward', 'Evaluation reward per heating season', 'Reward'),
    ('training', 'Training reward per heating season (mean of the last 100 episodes)',
     'Reward'),
    ('hvac_electricity_kWh', 'Evaluation: HVAC electricity', 'Electricity [kWh]'),
    ('violation_Kh', 'Evaluation: comfort violation', 'Violation [Kh]'),
]
# Grid of the zone temperatures: zones in reading order, then the outdoor temperature
GRID_COLUMNS = 3
REFERENCE_COLOR = NEUTRAL


# ----------------------------------- Data ----------------------------------- #


def aggregate(run: Run, freq: str, start=None, end=None) -> Dict[str, pd.DataFrame]:
    """Statistics of the episode data of a run per period.

    Args:
        run (Run): Run.
        freq (str): pandas frequency (``'D'`` or ``'h'``).
        start (Optional[str]): First date. Defaults to None (start of the data).
        end (Optional[str]): Last date. Defaults to None (end of the data).

    Returns:
        Dict[str, pd.DataFrame]: ``mean``, ``min``, ``max`` and ``sum`` of each column per
        period, indexed by the start of the period. The columns are those of
        ``episode.csv`` plus ``electricity`` [kWh], ``<zone>_violation`` [Kh],
        ``<zone>_below`` (1 for the steps below the comfort range), ``<zone>_low`` and
        ``<zone>_high`` (comfort range) [C].
    """
    data = run.window(start, end).copy()
    data['electricity'] = data['hvac_electricity_demand_rate'] * run.step_hours / 1000
    violation = run.violation().loc[data.index]
    low, high = comfort_bounds(data)
    for i, zone in enumerate(ZONES):
        data[f'{zone}_violation'] = violation[zone]
        data[f'{zone}_below'] = (data[f'{zone}_air_temperature'] < low[:, i]).astype(float)
        data[f'{zone}_low'] = low[:, i]
        data[f'{zone}_high'] = high[:, i]
    # Index at the middle of each step, so that a step belongs to the right period
    groups = data.set_axis(data.index - pd.Timedelta(hours=run.step_hours / 2)).resample(freq)
    return {how: getattr(groups, how)() for how in ('mean', 'min', 'max', 'sum')}


def find_reference(name: Optional[str], results_dir: str, run: Run) -> Optional[Run]:
    """Reference run drawn with a run.

    Args:
        name (Optional[str]): Name or folder of the reference run; None for ``rbc``, used
            only if it exists.
        results_dir (str): Folder of the runs given by name.
        run (Run): Run shown in detail.

    Returns:
        Optional[Run]: Reference run, or None if it does not exist, is the same run or
        covers another period (with a warning when it was given explicitly).
    """
    explicit = name is not None
    name = name or 'rbc'
    folder = name if os.path.isdir(name) else os.path.join(results_dir, name)
    if not os.path.isfile(os.path.join(folder, 'summary.json')):
        if explicit:
            warning(f'Reference run {name} not found.')
        return None
    reference = Run(folder, REFERENCE_COLOR)
    if os.path.abspath(reference.dir) == os.path.abspath(run.dir):
        return None
    if reference.period() != run.period():
        warning(f'Reference run {reference.name} covers another period: not drawn.')
        return None
    return reference


# --------------------------------- Figures --------------------------------- #


def plot_training(run: Run, reference: Optional[Run], output: str) -> bool:
    """Write ``training.png``: evaluations made during the training of an RL run.

    The evaluation with the highest mean reward (the agent saved as ``best_model``) is
    circled, and the metric of the reference run is drawn as a horizontal line. Another
    panel shows the mean reward of the last 100 training episodes (stochastic policy, other
    weather), when stable-baselines3 logged it.

    Args:
        run (Run): Run of ``rl.py``.
        reference (Optional[Run]): Reference run, or None.
        output (str): Folder of the figures.

    Returns:
        bool: Whether the figure was written (False for runs without training logs).
    """
    evals = run.evaluations
    if evals is None:
        return False
    episodes = evals['training_episodes']
    best = int(evals['reward'].idxmax())
    training = run.training_reward()
    panels = [p for p in TRAINING_PANELS if p[0] != 'training' or training is not None]

    columns = 2
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.3 * rows), sharex=True,
                             layout='constrained', squeeze=False)
    for ax, (key, title, label) in zip(axes.flat, panels):
        ax.set_title(title)
        ax.set_ylabel(label)
        ax.set_xlabel('Training episodes')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(labelbottom=True)
        if key == 'training':
            ax.plot(training, color=run.color)
            continue
        if key == 'reward' and 'reward_std' in evals:
            ax.fill_between(episodes, evals[key] - evals['reward_std'],
                            evals[key] + evals['reward_std'], color=run.color, alpha=0.15,
                            linewidth=0)
        ax.plot(episodes, evals[key], color=run.color, marker='o', markersize=5,
                markeredgecolor='white', markeredgewidth=1)
        ax.plot(episodes[best], evals[key][best], marker='o', markersize=11,
                markerfacecolor='none', markeredgecolor=TEXT, markeredgewidth=1.2)
        if reference is not None and key in reference.summary:
            ax.axhline(reference.summary[key], color=REFERENCE_COLOR, linewidth=1)
            ax.annotate(reference.name, (0, reference.summary[key]),
                        xycoords=('axes fraction', 'data'), xytext=(2, 3),
                        textcoords='offset points', ha='left', color=TEXT_SECONDARY,
                        fontsize=8)
    for ax in axes.flat[len(panels):]:
        ax.remove()

    handles = [line_handle(run.color, marker='o', markersize=5, markeredgecolor='white'),
               Patch(color=run.color, alpha=0.15, linewidth=0),
               line_handle('none', marker='o', markersize=9, markerfacecolor='none',
                           markeredgecolor=TEXT)]
    labels = ['evaluation (mean over the evaluation episodes)', '± standard deviation',
              'best_model']
    if reference is not None:
        handles.append(line_handle(REFERENCE_COLOR, linewidth=1))
        labels.append(reference.name)
    legend_below(fig, handles, labels)
    algorithm = run.summary.get('algorithm')
    fig.suptitle(f'{run.name}: training' + (f' ({algorithm})' if algorithm else ''), x=0.01,
                 ha='left', color=TEXT, fontweight='bold')
    fig.savefig(os.path.join(output, 'training.png'))
    return True


def plot_episode(run: Run, reference: Optional[Run], output: str, start=None,
                 end=None) -> str:
    """Write ``episode.png``: control of the building by a run over its whole episode.

    The data is grouped per day (per hour for periods of up to 7 days). The panel of each
    zone draws the mean air temperature of each day and a band from its minimum to its
    maximum, so that the time spent outside the comfort range stays visible; the comfort
    violation and the time below the range of the reference run are given in the title.

    Args:
        run (Run): Run.
        reference (Optional[Run]): Reference run, drawn in grey in the supply setpoint and
            electricity panels and given in the titles of the zones, or None.
        output (str): Folder of the figures.
        start (Optional[str]): First date. Defaults to None (start of the episode).
        end (Optional[str]): Last date. Defaults to None (end of the episode).

    Returns:
        str: Path of the figure.

    Raises:
        ValueError: If the run has no data between ``start`` and ``end``.
    """
    span = run.window(start, end).index
    if span.empty:
        raise ValueError(f'{run.name} has no data between {start or "the start"} and '
                         f'{end or "the end"} (episode: {run.period()[0]} - '
                         f'{run.period()[1]}).')
    hourly = (span[-1] - span[0]) <= pd.Timedelta(days=7)
    freq, unit = ('h', 'hour') if hourly else ('D', 'day')
    per = 'hourly' if hourly else 'daily'
    period = pd.Timedelta(hours=1) if hourly else pd.Timedelta(days=1)
    stats = aggregate(run, freq, start, end)
    index = stats['mean'].index
    centres = index + period / 2
    edges = index.append(pd.DatetimeIndex([index[-1] + period]))
    ref = None
    if reference is not None:
        ref = {how: frame.reindex(index) for how, frame in
               aggregate(reference, freq, start, end).items()}
        ref = None if ref['mean'].isna().all().all() else ref
    steps = len(span)

    rows = int(np.ceil((len(ZONES) + 1) / GRID_COLUMNS))
    fig = plt.figure(figsize=(12, 3.3 * rows + 8.4), layout='constrained')
    grid = fig.add_gridspec(rows + 3, GRID_COLUMNS, height_ratios=[1.3] * rows + [1, 1, 0.9])
    first = fig.add_subplot(grid[0, 0])
    cells = [first] + [fig.add_subplot(grid[i // GRID_COLUMNS, i % GRID_COLUMNS], sharex=first,
                                       sharey=first if i < len(ZONES) else None)
                       for i in range(1, len(ZONES) + 1)]

    # Air temperature of each zone: mean of each period, and band from its minimum to its
    # maximum, over the comfort range of the reward
    for zone, ax in zip(ZONES, cells):
        low, high = stats['mean'][f'{zone}_low'], stats['mean'][f'{zone}_high']
        ax.fill_between(edges, np.r_[low, low.iloc[-1]], np.r_[high, high.iloc[-1]],
                        step='post', color=BAND, linewidth=0, zorder=0)
        column = f'{zone}_air_temperature'
        ax.fill_between(centres, stats['min'][column], stats['max'][column], color=run.color,
                        alpha=0.25, linewidth=0)
        ax.plot(centres, stats['mean'][column], color=run.color, linewidth=1.2)
        title = (f'{zone}: violation {stats["sum"][f"{zone}_violation"].sum():.1f} Kh, '
                 f'{100 * stats["sum"][f"{zone}_below"].sum() / steps:.1f} % below range')
        if ref is not None:
            title += (f'\n{reference.name}: {ref["sum"][f"{zone}_violation"].sum():.1f} Kh, '
                      f'{100 * ref["sum"][f"{zone}_below"].sum() / steps:.1f} %')
        ax.set_title(title)
        ax.set_ylabel('Air temperature [C]')
    outdoor = cells[len(ZONES)]
    outdoor.fill_between(centres, stats['min']['outdoor_temperature'],
                         stats['max']['outdoor_temperature'], color=TEXT_SECONDARY, alpha=0.2,
                         linewidth=0)
    outdoor.plot(centres, stats['mean']['outdoor_temperature'], color=TEXT_SECONDARY,
                 linewidth=1.2)
    outdoor.set_title('Outdoor temperature')
    outdoor.set_ylabel('Temperature [C]')

    # Water temperatures: supply setpoint (action) and buffer tank
    ax = fig.add_subplot(grid[rows, :], sharex=first)
    if ref is not None:
        ax.plot(centres, ref['mean']['supply_water_setpoint'], color=REFERENCE_COLOR,
                linewidth=1.2, label=f'{reference.name}: supply setpoint')
    ax.plot(centres, stats['mean']['supply_water_setpoint'], color=run.color,
            label=f'{run.name}: supply setpoint')
    if 'buffer_tank_temperature' in stats['mean']:
        ax.plot(centres, stats['mean']['buffer_tank_temperature'], color=SERIES[1],
                label=f'{run.name}: buffer tank')
    ax.set_title(f'Water temperatures, mean per {unit}')
    ax.set_ylabel('Temperature [C]')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=3)
    axes = cells + [ax]

    # HVAC electricity, with the total of the period in the legend
    ax = fig.add_subplot(grid[rows + 1, :], sharex=first)
    for frame, color, name in [(ref, REFERENCE_COLOR, reference.name if ref is not None else ''),
                               (stats, run.color, run.name)]:
        if frame is None:
            continue
        electricity = frame['sum']['electricity']
        ax.plot(centres, electricity, color=color, linewidth=1.2 if frame is ref else 1.5,
                label=f'{name}: {electricity.sum():,.0f} kWh')
    ax.set_title(f'HVAC electricity per {unit}')
    ax.set_ylabel('Electricity [kWh]')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=2)
    axes.append(ax)

    # Valve of each floor heating circuit: fraction of each period open
    ax = fig.add_subplot(grid[rows + 2, :], sharex=first)
    valves = stats['mean'][[f'{z}_valve' for z in ZONES]].to_numpy().T
    mesh = ax.pcolormesh(mdates.date2num(edges), np.arange(len(ZONES) + 1), valves,
                         cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(ZONES)) + 0.5, ZONES)
    ax.invert_yaxis()
    ax.grid(False)
    ax.set_title(f'Valves: fraction of each {unit} open')
    ax.set_ylabel('Floor heating circuit')
    ax.xaxis_date()
    fig.colorbar(mesh, ax=ax, label=f'Fraction of the {unit} open', aspect=10, pad=0.01)
    axes.append(ax)
    for ax in axes:
        ax.set_xlabel('Date and time' if hourly else 'Date')
        ax.tick_params(labelbottom=True)
    format_dates(first)
    first.set_xlim(edges[0], edges[-1])

    legend_below(fig, [line_handle(run.color), Patch(color=run.color, alpha=0.25, linewidth=0),
                       Patch(color=BAND, linewidth=0)],
                 [f'{run.name}: {per} mean', f'{run.name}: {per} minimum to maximum',
                  'comfort range of the reward'])
    half = pd.Timedelta(hours=run.step_hours / 2)
    dates = f'{(span[0] - half):%Y-%m-%d} to {(span[-1] - half):%Y-%m-%d}'
    seeds = run.summary.get('seeds')
    episode = f', seed {seeds[0]}' if seeds else ''
    fig.suptitle(f'{run.name}: {dates} (first evaluation episode{episode})', x=0.01,
                 ha='left', color=TEXT, fontweight='bold')
    path = os.path.join(output, 'episode.png')
    fig.savefig(path)
    return path


# ----------------------------------- Main ----------------------------------- #


def main() -> None:
    """Read the command-line arguments and write the figures of a run.

    Raises:
        SystemExit: If the run is not found or has no data in the selected period.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('run', help='run name or folder')
    parser.add_argument('--results-dir', default=RESULTS_DIR, help='folder of the runs')
    parser.add_argument('--output', help='folder of the figures (default: out/plots/<run>)')
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument('--reference', help='reference run (default: rbc, if it exists)')
    reference.add_argument('--no-reference', action='store_true', help='draw no reference run')
    parser.add_argument('--start', help='first date of episode.png, e.g. 2023-01-15')
    parser.add_argument('--end', help='last date of episode.png, e.g. 2023-01-21')
    parser.add_argument('--show', action='store_true', help='open the figures')
    args = parser.parse_args()

    folders = run_folders([args.run], args.results_dir)
    if len(folders) != 1:
        raise SystemExit(f'Run {args.run} not found.')
    run = Run(folders[0], SERIES[0])
    ref = None if args.no_reference else find_reference(args.reference, args.results_dir, run)
    output = args.output or os.path.join(OUTPUT_DIR, 'plots', run.name)
    os.makedirs(output, exist_ok=True)
    print_header('Figures', {
        'run': run.name,
        'reference': ref.name if ref is not None else '-',
        'period': f'{args.start or "start"} to {args.end or "end"}',
        'output': output,
    })

    if not plot_training(run, ref, output):
        console('No training logs (evaluations.csv): training.png not written.')
    try:
        plot_episode(run, ref, output, args.start, args.end)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    success(f'Figures saved in {output}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
