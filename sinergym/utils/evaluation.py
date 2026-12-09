"""Run episodes of the hp_hf_heating_residential environments, compute metrics and save results.

A run is stored in ``RESULTS_DIR/<name>/`` with:

- ``episode.csv``: one row per control step (see :func:`run_episode`).
- ``summary.json``: metrics of the episode (see :func:`summarize`).
"""

import json
import os
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd

from sinergym.utils.constants import OUTPUT_DIR

RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')

ENV_ID = 'Eplus-hp_hf_heating_residential-stockholm-discrete-v1'

# Zones with an agent-controlled circuit, in the order of the valves of the action
ZONES = ('living', 'kitchen', 'bed1', 'bed2', 'bed3')
# Zones with a thermostat-controlled circuit
BATHROOMS = ('bath', 'bath2', 'bath3')
# Comfort range of the air temperature [C]
COMFORT = (19.0, 21.0)
# info keys added to each row of the episode data
INFO_KEYS = ('energy_term', 'comfort_term', 'total_power_demand', 'total_temperature_violation')


def make_env(
    env_id: str = ENV_ID,
    env_name: Optional[str] = None,
    runperiod: Optional[Sequence[int]] = None,
) -> gym.Env:
    """Create a registered environment, optionally with another run period.

    Args:
        env_id (str): Environment id. Defaults to ``ENV_ID``.
        env_name (Optional[str]): Name of the environment and of its output folder.
            Defaults to the registered one.
        runperiod (Optional[Sequence[int]]): ``(start_day, start_month, start_year,
            end_day, end_month, end_year)``. Defaults to the registered one.

    Returns:
        gym.Env: The environment.
    """
    building_config = dict(gym.spec(env_id).kwargs.get('building_config') or {})
    if runperiod:
        building_config['runperiod'] = list(runperiod)
    kwargs: Dict[str, Any] = {'building_config': building_config}
    if env_name:
        kwargs['env_name'] = env_name
    return gym.make(env_id, **kwargs)


def run_episode(
    env: gym.Env,
    policy: Callable[[np.ndarray], Any],
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Run one episode and return its per-step data.

    Args:
        env (gym.Env): Environment, created with ``gym.make``.
        policy (Callable[[np.ndarray], Any]): Function observation -> action. It receives
            the observations of ``env`` and returns actions of ``env.action_space``.
        seed (Optional[int]): Seed of ``env.reset``. Defaults to None.

    Returns:
        pd.DataFrame: One row per control step, indexed by the date and time at the end of
        the step. Columns: the observation at the end of the step
        (``observation_variables``), the action applied to the building
        (``action_variables``, after the mapping of discrete actions), ``reward`` and the
        reward terms (``INFO_KEYS``). ``attrs`` holds ``step_size`` [s] and ``run_time`` [s].
    """
    obs_vars = env.get_wrapper_attr('observation_variables')
    act_vars = env.get_wrapper_attr('action_variables')
    step_size = env.get_wrapper_attr('step_size')
    runperiod = env.get_wrapper_attr('runperiod')
    start = datetime(runperiod['start_year'], runperiod['start_month'], runperiod['start_day'])

    start_time = time.time()
    obs, _ = env.reset(seed=seed)
    rows, times = [], []
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        if truncated and info['timestep'] <= len(rows):
            break  # end of the run period: no new transition
        rows.append([*obs, *info['action'], reward, *(info[k] for k in INFO_KEYS)])
        # The first observation (reset) is at the end of the first step
        times.append(start + timedelta(seconds=step_size * (info['timestep'] + 1)))
        if terminated or truncated:
            break

    data = pd.DataFrame(
        np.asarray(rows, dtype=np.float64), columns=[*obs_vars, *act_vars, 'reward', *INFO_KEYS]
    )
    data.index = pd.DatetimeIndex(times, name='datetime')
    data.attrs.update(step_size=step_size, run_time=time.time() - start_time)
    return data


def summarize(
    data: pd.DataFrame,
    step_size: Optional[float] = None,
    comfort: Tuple[float, float] = COMFORT,
    zones: Sequence[str] = ZONES,
) -> Dict[str, Any]:
    """Compute the metrics of an episode.

    Args:
        data (pd.DataFrame): Episode data returned by :func:`run_episode` or read with
            :func:`load_run`.
        step_size (Optional[float]): Control step [s]. Defaults to ``data.attrs['step_size']``.
        comfort (Tuple[float, float]): Comfort range of the air temperature [C].
            Defaults to (19, 21).
        zones (Sequence[str]): Zones evaluated for comfort. Defaults to ``ZONES``.

    Returns:
        Dict[str, Any]: Metrics. Energies in kWh, temperatures in C, percentages of the
        control steps, ``violation_Kh`` = sum over zones and steps of the distance to the
        comfort range multiplied by the step length in hours.
    """
    step_size = step_size or data.attrs['step_size']
    hours = step_size / 3600

    def kwh(column: str) -> float:
        return float(data[column].sum() * hours / 1000)

    temps = data[[f'{z}_air_temperature' for z in zones]]
    low, high = comfort
    in_range = (temps >= low) & (temps <= high)
    violation = (np.maximum(low - temps, 0) + np.maximum(temps - high, 0)).to_numpy().sum()
    heat_pump_on = data['heat_pump_part_load_ratio'] > 0
    electricity_hp = kwh('heat_pump_electricity_rate')
    heat = kwh('heat_pump_heating_rate')

    return {
        'start': str(data.index[0] - timedelta(hours=hours)),  # start of the first step
        'end': str(data.index[-1]),
        'steps': len(data),
        'step_size_s': step_size,
        'hvac_electricity_kWh': round(kwh('hvac_electricity_demand_rate'), 1),
        'heat_pump_electricity_kWh': round(electricity_hp, 1),
        'pump_electricity_kWh': round(kwh('circulation_pump_electricity_rate'), 1),
        'heat_delivered_kWh': round(heat, 1),
        'seasonal_COP': round(heat / electricity_hp, 2) if electricity_hp else None,
        'zone_T_mean': round(float(temps.to_numpy().mean()), 2),
        'zone_T_min': round(float(temps.to_numpy().min()), 2),
        'zone_T_max': round(float(temps.to_numpy().max()), 2),
        'comfort_%_per_zone': round(float(in_range.to_numpy().mean()) * 100, 1),
        'comfort_%_all_zones': round(float(in_range.all(axis=1).mean()) * 100, 1),
        'below_comfort_%': round(float((temps < low).to_numpy().mean()) * 100, 1),
        'violation_Kh': round(float(violation) * hours, 1),
        'bathroom_T_min': round(
            float(data[[f'{b}_air_temperature' for b in BATHROOMS]].to_numpy().min()), 2
        ),
        'supply_T_mean_heat_pump_on': (
            round(float(data.loc[heat_pump_on, 'heat_pump_supply_temperature'].mean()), 2)
            if heat_pump_on.any()
            else None
        ),
        'reward': round(float(data['reward'].sum()), 2),
    }


def save_run(run_dir: str, data: pd.DataFrame, summary: Dict[str, Any]) -> None:
    """Write ``episode.csv`` and ``summary.json`` in a run folder.

    Args:
        run_dir (str): Folder of the run, usually ``RESULTS_DIR/<name>``. The folder name
            is stored as ``name`` in ``summary.json``.
        data (pd.DataFrame): Episode data.
        summary (Dict[str, Any]): Metrics of the episode.
    """
    os.makedirs(run_dir, exist_ok=True)
    # 7 significant digits: the precision of the float32 observations
    data.to_csv(os.path.join(run_dir, 'episode.csv'), float_format='%.7g')
    with open(os.path.join(run_dir, 'summary.json'), 'w') as f:
        json.dump({'name': os.path.basename(os.path.normpath(run_dir)), **summary}, f, indent=2)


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


def print_summaries(summaries: Sequence[Dict[str, Any]]) -> None:
    """Print metrics side by side, one column per run.

    Args:
        summaries (Sequence[Dict[str, Any]]): Metrics with a ``name`` key.
    """
    table = pd.DataFrame(summaries).set_index('name').T
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(table.to_string())
