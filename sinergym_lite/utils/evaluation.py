"""Run episodes of the hp_hf_heating_residential environments, compute metrics and save results.

A run is stored in ``RESULTS_DIR/<name>/`` with:

- ``episode.csv``: one row per simulation step of the first episode (see :func:`run_episode`).
- ``summary.json``: metrics, averaged over the episodes (see :func:`summarize` and
  :func:`aggregate`).
- ``episodes.csv``: metrics of each episode, with its seed.
"""

import json
import os
import shlex
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
import pandas as pd

from sinergym_lite.utils.common import import_from_path
from sinergym_lite.utils.constants import LOG_EVAL_LEVEL, OUTPUT_DIR
from sinergym_lite.utils.logger import (
    TerminalLogger,
    console,
    key_values,
    rule,
    style,
    success,
)
from sinergym_lite.utils.logger import table as print_table
from sinergym_lite.utils.wrappers import RandomSetpoints

logger = TerminalLogger().getLogger(name='EVALUATION', level=LOG_EVAL_LEVEL)

# Folder of the runs saved by the scripts (one sub-folder per run)
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')

# Environment evaluated by default
ENV_ID = 'Eplus-hp_hf_heating_residential-stockholm-discrete-v1'

# Zones with an agent-controlled circuit, in the order of the valves of the action
ZONES = ('living', 'kitchen', 'bed1', 'bed2', 'bed3')
# Zones with a thermostat-controlled circuit
BATHROOMS = ('bath', 'bath2', 'bath3')
# Electric power of the pumps: heating water loop and heat pump loop
PUMPS = ('circulation_pump_electricity_rate', 'charging_pump_electricity_rate')
# Water volume [L] that the heat pump heats in its on/off cycles: the buffer tank
BUFFER_VOLUME = 200.0
# Temperature swing [K] of the buffer tank in each on/off cycle of the heat pump
CYCLE_TEMPERATURE_SWING = 5.0
# Volumetric heat capacity of water [J/(L K)]
WATER_HEAT_CAPACITY = 4186.0
# Comfort range of the air temperature [C], used when the data has no comfort columns
COMFORT = (19.0, 21.0)
# Reward terms added to each row of the episode data
INFO_KEYS = ('energy_term', 'comfort_term', 'total_power_demand', 'total_temperature_violation')
# Evaluation protocol of the scripts: episode i uses the seed EVAL_SEED + i
EVAL_SEED = 1000
EVAL_EPISODES = 3


def make_env(
    env_id: str = ENV_ID,
    env_name: Optional[str] = None,
    runperiod: Optional[Sequence[int]] = None,
    weather_noise: bool = True,
    simulation_steps_per_hour: Optional[int] = None,
    actions_per_hour: Optional[int] = None,
    reward: Optional[Union[str, type]] = None,
    reward_kwargs: Optional[Dict[str, Any]] = None,
    random_setpoints: Union[bool, Dict[str, Any], None] = None,
    show_progress: bool = True,
) -> gym.Env:
    """Create a registered environment, optionally with other settings.

    Args:
        env_id (str): Environment id. Defaults to ``ENV_ID``.
        env_name (Optional[str]): Name of the environment and of its output folder.
            Defaults to the registered one.
        runperiod (Optional[Sequence[int]]): ``(start_day, start_month, start_year,
            end_day, end_month, end_year)``. Defaults to the registered one.
        weather_noise (bool): Apply the registered weather noise. Defaults to True.
        simulation_steps_per_hour (Optional[int]): Simulation steps per hour. Defaults to
            the registered value.
        actions_per_hour (Optional[int]): Agent actions per hour. Defaults to the
            registered value.
        reward (Optional[Union[str, type]]): Reward class, or its path
            ``'module:Class'``. Defaults to the registered one.
        reward_kwargs (Optional[Dict[str, Any]]): Arguments that replace some of the
            registered reward arguments. Defaults to None.
        random_setpoints (Union[bool, Dict[str, Any], None]): Wrap the environment with
            :class:`~sinergym_lite.utils.wrappers.RandomSetpoints`: True (default arguments) or
            a dict of arguments. Defaults to None (fixed comfort range).
        show_progress (bool): Show a progress bar of each episode in the terminal.
            Defaults to True.

    Returns:
        gym.Env: The environment.
    """
    spec_kwargs = gym.spec(env_id).kwargs
    building_config = dict(spec_kwargs.get('building_config') or {})
    if runperiod:
        building_config['runperiod'] = list(runperiod)
    if simulation_steps_per_hour:
        building_config['timesteps_per_hour'] = int(simulation_steps_per_hour)
    kwargs: Dict[str, Any] = {'building_config': building_config}
    if env_name:
        kwargs['env_name'] = env_name
    if not weather_noise:
        kwargs['weather_variability'] = None
    if actions_per_hour:
        kwargs['actions_per_hour'] = int(actions_per_hour)
    if reward:
        kwargs['reward'] = import_from_path(reward) if isinstance(reward, str) else reward
    if reward_kwargs:
        kwargs['reward_kwargs'] = {**spec_kwargs.get('reward_kwargs', {}), **reward_kwargs}
    if not show_progress:
        kwargs['show_progress'] = False
    env = gym.make(env_id, **kwargs)
    if random_setpoints:
        env = RandomSetpoints(env, **({} if random_setpoints is True else random_setpoints))
    return env


def run_episode(
    env: gym.Env,
    policy: Callable[[np.ndarray], Any],
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Run one episode and return its data, one row per simulation step.

    Args:
        env (gym.Env): Environment, created with ``gym.make`` or :func:`make_env`.
        policy (Callable[[np.ndarray], Any]): Function observation -> action. It receives
            the observations of ``env`` and returns actions of ``env.action_space``. Its
            ``reset`` method, if any, is called before the episode.
        seed (Optional[int]): Seed of ``env.reset``. Defaults to None.

    Returns:
        pd.DataFrame: One row per simulation step, indexed by the date and time at the end
        of the step. Columns: the observation of the simulator at the end of the step
        (``observation_variables`` of the unwrapped environment), the actuator values
        applied during the step (``action_variables``), ``reward`` and the reward terms
        (``INFO_KEYS``) of the step, and the comfort range of each temperature variable of
        the reward (``<variable>_comfort_low`` and ``<variable>_comfort_high``). ``attrs``
        holds ``step_size`` (simulation step [s]), ``control_step_size`` [s], ``seed`` and
        ``run_time`` [s].
    """
    obs_vars = env.unwrapped.observation_variables  # type: ignore
    act_vars = env.get_wrapper_attr('action_variables')
    simulation_step = env.get_wrapper_attr('simulation_step_size')
    runperiod = env.get_wrapper_attr('runperiod')
    start = datetime(runperiod['start_year'], runperiod['start_month'], runperiod['start_day'])

    start_time = time.time()
    if hasattr(policy, 'reset'):
        policy.reset()  # type: ignore
    obs, _ = env.reset(seed=seed)
    rows: List[List[float]] = []
    times: List[datetime] = []
    comfort_vars: Optional[List[str]] = None
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        for sub in info['substeps']:
            ranges = sub.get('comfort_ranges', {})
            if comfort_vars is None:
                comfort_vars = list(ranges)
            rows.append([
                *sub['observation'],
                *info['action'],
                sub['reward'],
                *(sub.get(key, np.nan) for key in INFO_KEYS),
                *(bound for var in comfort_vars for bound in ranges.get(var, (np.nan, np.nan))),
            ])
            times.append(start + timedelta(seconds=simulation_step * sub['simulation_timestep']))
        if terminated or truncated:
            break

    comfort_columns = [f'{v}_comfort_{b}' for v in comfort_vars or [] for b in ('low', 'high')]
    data = pd.DataFrame(
        np.asarray(rows, dtype=np.float64),
        columns=[*obs_vars, *act_vars, 'reward', *INFO_KEYS, *comfort_columns],
    )
    data.index = pd.DatetimeIndex(times, name='datetime')
    data.attrs.update(
        step_size=simulation_step,
        control_step_size=env.get_wrapper_attr('step_size'),
        seed=seed,
        run_time=time.time() - start_time,
    )
    return data


def comfort_bounds(
    data: pd.DataFrame, zones: Sequence[str] = ZONES, default: Tuple[float, float] = COMFORT
) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper comfort bounds of the air temperature of each zone and step.

    Args:
        data (pd.DataFrame): Episode data.
        zones (Sequence[str]): Zones. Defaults to ``ZONES``.
        default (Tuple[float, float]): Range used when the data has no comfort columns.
            Defaults to ``COMFORT``.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Arrays of shape (steps, zones) with the bounds.
    """
    low = [f'{z}_air_temperature_comfort_low' for z in zones]
    high = [f'{z}_air_temperature_comfort_high' for z in zones]
    if all(c in data for c in low + high):
        return data[low].to_numpy(), data[high].to_numpy()
    shape = (len(data), len(zones))
    return np.full(shape, default[0]), np.full(shape, default[1])


def control_step_rewards(
    data: pd.DataFrame,
    step_size: Optional[float] = None,
    control_step_size: Optional[float] = None,
) -> pd.Series:
    """Reward of each control step: the one of its last simulation step.

    Args:
        data (pd.DataFrame): Episode data (one row per simulation step) returned by
            :func:`run_episode` or read with :func:`load_run`.
        step_size (Optional[float]): Simulation step [s]. Defaults to
            ``data.attrs['step_size']``.
        control_step_size (Optional[float]): Control step [s]. Defaults to
            ``data.attrs['control_step_size']``, or the simulation step if missing.

    Returns:
        pd.Series: Reward of each control step, indexed by the date of its end.
    """
    step_size = step_size or data.attrs['step_size']
    control_step_size = control_step_size or data.attrs.get('control_step_size', step_size)
    per_action = max(round(control_step_size / step_size), 1)
    # Rows are groups of simulation steps, one per control step (the first control step,
    # simulated by reset, is not recorded); the last group may be incomplete
    last_rows = list(range(per_action - 1, len(data), per_action))
    if len(data) % per_action:
        last_rows.append(len(data) - 1)
    return data['reward'].iloc[last_rows]


def compressor_starts(
    data: pd.DataFrame,
    step_size: Optional[float] = None,
    volume: float = BUFFER_VOLUME,
    swing: float = CYCLE_TEMPERATURE_SWING,
) -> pd.Series:
    """Estimate the compressor starts of the heat pump in each simulation step.

    Below its minimum part-load ratio, EnergyPlus runs the heat pump in on/off cycles within
    the step and reports the fraction of the step with the compressor on
    (``heat_pump_cycling_ratio``, ``r``). Each cycle heats ``volume`` litres of water by
    ``swing`` kelvin at the net rate ``P - Q`` and lets them cool at the rate ``Q``, where
    ``Q`` is the heat delivered (``heat_pump_heating_rate``) and ``P = Q / r`` the output
    while running, so a step of ``dt`` seconds has ``r (1 - r) P dt / (c volume swing)``
    cycles (``c`` = ``WATER_HEAT_CAPACITY``). A step in which the heat pump runs without
    cycling after a step off adds one start.

    Args:
        data (pd.DataFrame): Episode data (one row per simulation step) returned by
            :func:`run_episode` or read with :func:`load_run`, with the columns
            ``heat_pump_cycling_ratio``, ``heat_pump_heating_rate`` and
            ``heat_pump_part_load_ratio``.
        step_size (Optional[float]): Simulation step [s]. Defaults to
            ``data.attrs['step_size']``.
        volume (float): Water volume heated in each cycle [L]. Defaults to ``BUFFER_VOLUME``.
        swing (float): Temperature swing of the water in each cycle [K]. Defaults to
            ``CYCLE_TEMPERATURE_SWING``.

    Returns:
        pd.Series: Estimated starts of each step (not an integer).
    """
    step_size = step_size or data.attrs['step_size']
    on = data['heat_pump_part_load_ratio'] > 0
    ratio = data['heat_pump_cycling_ratio']
    cycling = on & (ratio < 1)
    output = data['heat_pump_heating_rate'] / ratio.where(cycling)
    cycles = ratio * (1 - ratio) * output * step_size / (WATER_HEAT_CAPACITY * volume * swing)
    restarts = on & ~cycling & ~on.shift(fill_value=True)
    return cycles.where(cycling, 0.0) + restarts.astype(float)


def summarize(
    data: pd.DataFrame,
    step_size: Optional[float] = None,
    control_step_size: Optional[float] = None,
    zones: Sequence[str] = ZONES,
) -> Dict[str, Any]:
    """Compute the metrics of an episode.

    Args:
        data (pd.DataFrame): Episode data returned by :func:`run_episode` or read with
            :func:`load_run`.
        step_size (Optional[float]): Simulation step [s] (time between rows). Defaults to
            ``data.attrs['step_size']``.
        control_step_size (Optional[float]): Control step [s]. Defaults to
            ``data.attrs['control_step_size']``.
        zones (Sequence[str]): Zones evaluated for comfort. Defaults to ``ZONES``.

    Returns:
        Dict[str, Any]: Metrics. Energies in kWh, temperatures in C, percentages of the
        simulation steps, ``pump_electricity_kWh`` = electricity of the pumps in ``PUMPS``
        found in the data, ``heat_pump_cycling_%`` = steps with the heat pump cycling below
        its minimum part-load ratio and ``heat_pump_starts`` = estimated compressor starts
        (:func:`compressor_starts`), both None without ``heat_pump_cycling_ratio``,
        ``violation_Kh`` = sum over zones and steps of the distance to the comfort range (see
        :func:`comfort_bounds`) multiplied by the step length in hours, and ``reward`` = sum of
        the rewards of the control steps (:func:`control_step_rewards`).
    """
    step_size = step_size or data.attrs['step_size']
    control_step_size = control_step_size or data.attrs.get('control_step_size', step_size)
    hours = step_size / 3600

    def kwh(column: str) -> float:
        """Energy of a power column.

        Args:
            column (str): Column with a power [W].

        Returns:
            float: Sum over the steps [kWh].
        """
        return float(data[column].sum() * hours / 1000)

    temps = data[[f'{z}_air_temperature' for z in zones]].to_numpy()
    low, high = comfort_bounds(data, zones)
    in_range = (temps >= low) & (temps <= high)
    violation = (np.maximum(low - temps, 0) + np.maximum(temps - high, 0)).sum()
    heat_pump_on = data['heat_pump_part_load_ratio'] > 0
    electricity_hp = kwh('heat_pump_electricity_rate')
    heat = kwh('heat_pump_heating_rate')
    cycles = 'heat_pump_cycling_ratio' in data
    cycling = heat_pump_on & (data['heat_pump_cycling_ratio'] < 1) if cycles else None

    return {
        'start': str(data.index[0] - timedelta(hours=hours)),  # start of the first step
        'end': str(data.index[-1]),
        'steps': len(data),
        'simulation_step_s': step_size,
        'control_step_s': control_step_size,
        'hvac_electricity_kWh': round(kwh('hvac_electricity_demand_rate'), 1),
        'heat_pump_electricity_kWh': round(electricity_hp, 1),
        'pump_electricity_kWh': round(sum(kwh(pump) for pump in PUMPS if pump in data), 1),
        'heat_delivered_kWh': round(heat, 1),
        'seasonal_COP': round(heat / electricity_hp, 2) if electricity_hp else None,
        'heat_pump_cycling_%': round(float(cycling.mean()) * 100, 1) if cycles else None,
        'heat_pump_starts': (
            round(float(compressor_starts(data, step_size).sum())) if cycles else None
        ),
        'zone_T_mean': round(float(temps.mean()), 2),
        'zone_T_min': round(float(temps.min()), 2),
        'zone_T_max': round(float(temps.max()), 2),
        'comfort_%_per_zone': round(float(in_range.mean()) * 100, 1),
        'comfort_%_all_zones': round(float(in_range.all(axis=1).mean()) * 100, 1),
        'below_comfort_%': round(float((temps < low).mean()) * 100, 1),
        'violation_Kh': round(float(violation) * hours, 1),
        'bathroom_T_min': round(
            float(data[[f'{b}_air_temperature' for b in BATHROOMS]].to_numpy().min()), 2
        ),
        'supply_T_mean_heat_pump_on': (
            round(float(data.loc[heat_pump_on, 'heat_pump_supply_temperature'].mean()), 2)
            if heat_pump_on.any()
            else None
        ),
        'reward': round(float(control_step_rewards(data, step_size, control_step_size).sum()), 2),
    }


def aggregate(summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine the metrics of several episodes.

    Args:
        summaries (Sequence[Dict[str, Any]]): Metrics of each episode (:func:`summarize`).

    Returns:
        Dict[str, Any]: Mean of each numeric metric (rounded to 2 decimals) and the value of
        the first episode for the other ones and for the metrics equal in all episodes, plus
        ``episodes`` (number of episodes) and ``reward_std`` (standard deviation of the
        reward over the episodes).
    """
    result: Dict[str, Any] = {}
    for key in summaries[0]:
        values = [s.get(key) for s in summaries]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        if numeric and len(set(values)) > 1:
            result[key] = round(float(np.mean(values)), 2)
        else:
            result[key] = values[0]
    result['episodes'] = len(summaries)
    result['reward_std'] = round(float(np.std([s['reward'] for s in summaries])), 2)
    return result


def evaluate_policy(
    env: gym.Env,
    policy: Callable[[np.ndarray], Any],
    seeds: Sequence[int],
) -> Tuple[List[pd.DataFrame], Dict[str, Any], pd.DataFrame]:
    """Run one episode per seed.

    Args:
        env (gym.Env): Environment.
        policy (Callable[[np.ndarray], Any]): Policy (see :func:`run_episode`).
        seeds (Sequence[int]): Seed of each episode.

    Returns:
        Tuple[List[pd.DataFrame], Dict[str, Any], pd.DataFrame]: Data of each episode,
        metrics averaged over the episodes (:func:`aggregate`, with ``seeds``) and a table
        with the metrics of each episode (one row per seed).
    """
    datas, summaries = [], []
    for i, seed in enumerate(seeds, start=1):
        datas.append(run_episode(env, policy, seed))
        summaries.append(summarize(datas[-1]))
        log_episode(f'Episode {i}/{len(seeds)} (seed {seed})', summaries[-1],
                    datas[-1].attrs['run_time'])
    table = pd.DataFrame([{'seed': seed, **s} for seed, s in zip(seeds, summaries)])
    return datas, {**aggregate(summaries), 'seeds': list(seeds)}, table


def save_run(
    run_dir: str,
    data: pd.DataFrame,
    summary: Dict[str, Any],
    episodes: Optional[pd.DataFrame] = None,
) -> None:
    """Write ``episode.csv``, ``summary.json`` and ``episodes.csv`` in a run folder.

    Args:
        run_dir (str): Folder of the run, usually ``RESULTS_DIR/<name>``. The folder name
            is stored as ``name`` in ``summary.json``.
        data (pd.DataFrame): Data of one episode.
        summary (Dict[str, Any]): Metrics.
        episodes (Optional[pd.DataFrame]): Metrics of each episode. Defaults to None (no
            ``episodes.csv``).
    """
    os.makedirs(run_dir, exist_ok=True)
    # 7 significant digits: the precision of the float32 observations
    data.to_csv(os.path.join(run_dir, 'episode.csv'), float_format='%.7g')
    with open(os.path.join(run_dir, 'summary.json'), 'w') as f:
        json.dump({'name': os.path.basename(os.path.normpath(run_dir)), **summary}, f, indent=2)
    if episodes is not None:
        episodes.to_csv(os.path.join(run_dir, 'episodes.csv'), index=False)


def load_run(run_dir: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Read the episode data and the metrics of a run.

    Args:
        run_dir (str): Folder of the run.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: Episode data (indexed by date and time) and
        metrics.
    """
    path = os.path.join(run_dir, 'episode.csv')
    data = pd.read_csv(path, index_col='datetime', parse_dates=True).astype(np.float64)
    with open(os.path.join(run_dir, 'summary.json')) as f:
        summary = json.load(f)
    return data, summary


def log_episode(
    title: str, summary: Dict[str, Any], run_time: Optional[float] = None, note: str = ''
) -> None:
    """Log the main metrics of an episode or an evaluation.

    Args:
        title (str): Text before the metrics, e.g. ``'Episode 1/3 (seed 1000)'``.
        summary (Dict[str, Any]): Metrics (see :func:`summarize` and :func:`aggregate`).
        run_time (Optional[float]): Run time [s], shown if given. Defaults to None.
        note (str): Text added at the end. Defaults to ``''``.
    """
    reward = style(f'{summary["reward"]:.1f}', 'bold')
    if 'reward_std' in summary:
        reward += f' ± {summary["reward_std"]:.1f}'
    electricity = style(f'{summary["hvac_electricity_kWh"]:.1f}', 'bold')
    comfort = style(f'{summary["comfort_%_per_zone"]:.1f}', 'bold')
    message = f'{title}: reward {reward}, HVAC electricity {electricity} kWh, comfort {comfort} %'
    if run_time is not None:
        message += style(f' ({run_time:.1f} s)', 'dim')
    logger.info(message + note)


def print_summaries(summaries: Sequence[Dict[str, Any]]) -> None:
    """Print metrics side by side, one column per run.

    Args:
        summaries (Sequence[Dict[str, Any]]): Metrics with a ``name`` key.
    """
    names = [s['name'] for s in summaries]
    keys = list(dict.fromkeys(k for s in summaries for k in s if k != 'name'))
    rows = [[key, *(_summary_value(s.get(key)) for s in summaries)] for key in keys]
    print_table(rows, header=['metric', *names])


def describe_runperiod(runperiod: Optional[Sequence[int]]) -> str:
    """Text of a run period: ``'2023-01-01 to 2023-01-31'``.

    Args:
        runperiod (Optional[Sequence[int]]): ``[D, M, Y, D, M, Y]``, or None for the run
            period of the building model.

    Returns:
        str: Start and end dates, or ``'heating season'`` if ``runperiod`` is empty.
    """
    if not runperiod:
        return 'heating season'
    d0, m0, y0, d1, m1, y1 = runperiod
    return f'{y0}-{m0:02d}-{d0:02d} to {y1}-{m1:02d}-{d1:02d}'


def describe_seeds(seeds: Sequence[int]) -> str:
    """Text of a list of episode seeds: ``'3 episodes, seeds 1000-1002'``.

    Args:
        seeds (Sequence[int]): Consecutive seeds.

    Returns:
        str: Description.
    """
    if len(seeds) == 1:
        return f'1 episode, seed {seeds[0]}'
    return f'{len(seeds)} episodes, seeds {seeds[0]}-{seeds[-1]}'


def print_header(title: str, settings: Dict[str, Any]) -> None:
    """Print the title and the settings of a run.

    Args:
        title (str): Title.
        settings (Dict[str, Any]): Settings, printed as ``key  value`` lines.
    """
    rule(title)
    key_values(settings)
    console()


def plot_commands(
    run_dir: str,
    results_dir: Optional[str] = None,
    reference: str = 'rbc',
) -> Dict[str, str]:
    """Commands of ``scripts/plot_control.py`` and ``scripts/plot_stats.py`` that plot a run.

    Args:
        run_dir (str): Folder of the run.
        results_dir (Optional[str]): Folder of the runs. Defaults to ``RESULTS_DIR``.
        reference (str): Reference run of the comparison. Defaults to ``'rbc'``.

    Returns:
        Dict[str, str]: Description and command: the run in detail, the run compared with
        the reference run (if the reference run exists and is another run) and all the runs.
    """
    results_dir = os.path.abspath(results_dir or RESULTS_DIR)
    folder = os.path.abspath(run_dir)
    # Runs in the results folder are given by name, other runs by folder
    run = os.path.basename(folder) if os.path.dirname(folder) == results_dir else run_dir
    stats = 'uv run python scripts/plot_stats.py'
    commands = {'this run': f'uv run python scripts/plot_control.py {shlex.quote(run)}'}
    if run != reference and os.path.isfile(os.path.join(results_dir, reference, 'summary.json')):
        commands[f'with {reference}'] = f'{stats} {reference} {shlex.quote(run)}'
    commands['all runs'] = stats
    return commands


def print_results(summaries: Sequence[Dict[str, Any]], run_dir: str) -> None:
    """Print the metrics of a run (see :func:`print_summaries`), its results folder and the
    commands that plot it (see :func:`plot_commands`).

    Args:
        summaries (Sequence[Dict[str, Any]]): Metrics with a ``name`` key.
        run_dir (str): Results folder.
    """
    console()
    rule('Results')
    print_summaries(summaries)
    console()
    success(f'Results saved in {run_dir}')
    console(f'Plot commands (figures in {os.path.join(OUTPUT_DIR, "plots")}):')
    key_values(plot_commands(run_dir))


def _summary_value(value: Any) -> Any:
    """Value of a metric in the summary table.

    Args:
        value (Any): Metric value.

    Returns:
        Any: Lists and tuples as comma-separated text, other values unchanged.
    """
    if isinstance(value, (list, tuple)):
        return ', '.join(str(v) for v in value)
    return value
