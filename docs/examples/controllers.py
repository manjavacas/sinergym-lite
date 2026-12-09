"""Rule-based controllers: ``RadiantRBC`` with other parameters and a controller written as
a function (thermostats with a night setback). Both are evaluated on two episodes and saved
in out/results/, where scripts/plot_results.py can compare them.

    uv run python docs/examples/controllers.py
    uv run python scripts/plot_results.py rbc-custom setback --reference rbc-custom
"""

import os

import numpy as np

from sinergym_lite.utils.controllers import RadiantRBC
from sinergym_lite.utils.evaluation import (
    RESULTS_DIR,
    evaluate_policy,
    make_env,
    print_summaries,
    save_run,
)

ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
TWO_WEEKS = [1, 2, 2023, 14, 2, 2023]
SEEDS = [1000, 1001]

env = make_env('Eplus-hp_hf_heating_residential-stockholm-discrete-v1', runperiod=TWO_WEEKS)
variables = env.get_wrapper_attr('observation_variables')
HOUR = variables.index('hour')
OUTDOOR = variables.index('outdoor_temperature')
TEMPERATURES = [variables.index(f'{zone}_air_temperature') for zone in ZONES]


def setback(obs: np.ndarray) -> np.ndarray:
    """Thermostats with a night setback and a linear heating curve.

    Each valve is open while the zone is below its setpoint (20 C by day, 19.5 C from 23:00
    to 6:00). The supply temperature goes from 36 C at -18 C to 26 C at 15 C outdoors,
    extrapolated outside that range and clipped to [25, 45] C.

    Args:
        obs (np.ndarray): Observation of the discrete environment.

    Returns:
        np.ndarray: Action of ``MultiDiscrete([2, 2, 2, 2, 2, 21])``: 5 valve states and the
        supply temperature index ``i`` (``25 + i`` C).
    """
    night = obs[HOUR] >= 23 or obs[HOUR] < 6
    setpoint = 19.5 if night else 20.0
    valves = (obs[TEMPERATURES] < setpoint).astype(np.int64)
    supply = np.clip(26 + (15 - obs[OUTDOOR]) * 10 / 33, 25, 45)
    # Discrete action space: valves 0/1 and supply temperature index (25 + i C)
    return np.array([*valves, round(supply) - 25])


summaries = []
for name, policy in (
    ('rbc-custom', RadiantRBC(env, setpoint=20.5, deadband=0.4,
                              heating_curve=((-18.0, 38.0), (15.0, 27.0)))),
    ('setback', setback),
):
    datas, summary, episodes = evaluate_policy(env, policy, SEEDS)
    save_run(os.path.join(RESULTS_DIR, name), datas[0], summary, episodes)
    summaries.append({'name': name, **summary})
env.close()
print_summaries(summaries)
