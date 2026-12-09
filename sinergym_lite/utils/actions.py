"""Action mappings of the hp_hf_heating_residential environments.

The building has 6 actuators, in this order: the valves of the 5 controlled floor heating
circuits (``living``, ``kitchen``, ``bed1``, ``bed2``, ``bed3``; 0 closed, 1 open) and the
supply water temperature setpoint of the heat pump [C]. Each function maps an action of the
space exposed to the agent to these actuator values. The functions are referenced by the
``action_spaces`` section of the environment configuration and applied by
:class:`~sinergym_lite.utils.wrappers.ActionMapping`.
"""

from typing import Sequence

import numpy as np

# Number of agent-controlled valves (first actuators)
N_VALVES = 5
# Limits of the supply water temperature setpoint [C]
SUPPLY_TEMPERATURE_LIMITS = (25.0, 45.0)
# Valve values greater than or equal to this threshold open the valve
VALVE_THRESHOLD = 0.5


def _actuator_values(valves: Sequence[float], supply_temperature: float) -> np.ndarray:
    """Actuator values from valve states and a supply water temperature.

    Args:
        valves (Sequence[float]): States of the 5 valves (0 closed, 1 open).
        supply_temperature (float): Supply water temperature setpoint [C].

    Returns:
        np.ndarray: ``float32`` array with the valve states and the supply temperature,
        clipped to ``SUPPLY_TEMPERATURE_LIMITS``.
    """
    supply = float(np.clip(supply_temperature, *SUPPLY_TEMPERATURE_LIMITS))
    return np.array([*valves, supply], dtype=np.float32)


def discrete_to_actuators(action: Sequence[int]) -> np.ndarray:
    """Map an action of ``MultiDiscrete([2, 2, 2, 2, 2, 21])``.

    Args:
        action (Sequence[int]): 5 valve states (0 or 1) and the supply temperature index
            ``i`` (0-20).

    Returns:
        np.ndarray: ``float32`` actuator values; the supply temperature is ``25 + i`` [C].
    """
    action = np.asarray(action)
    return _actuator_values(
        action[:N_VALVES], SUPPLY_TEMPERATURE_LIMITS[0] + float(action[N_VALVES])
    )


def continuous_to_actuators(action: Sequence[float]) -> np.ndarray:
    """Map an action of ``Box(low=[0, 0, 0, 0, 0, 25], high=[1, 1, 1, 1, 1, 45])``.

    Args:
        action (Sequence[float]): 5 valve values in [0, 1] and the supply temperature [C].

    Returns:
        np.ndarray: ``float32`` actuator values. The valve values are rounded: a valve
        opens (1) when its value is at least ``VALVE_THRESHOLD`` and closes (0) otherwise.
        The supply temperature is clipped to ``SUPPLY_TEMPERATURE_LIMITS``.
    """
    action = np.asarray(action, dtype=np.float64)
    valves = (action[:N_VALVES] >= VALVE_THRESHOLD).astype(np.float32)
    return _actuator_values(valves, action[N_VALVES])
