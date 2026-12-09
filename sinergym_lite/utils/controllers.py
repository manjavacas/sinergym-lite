"""Rule-based controllers for the hp_hf_heating_residential environments."""

from typing import Any, Sequence, Tuple

import gymnasium as gym
import numpy as np


class RadiantRBC:
    """Rule-based controller for the hp_hf_heating_residential environments.

    - Valves: one hysteresis thermostat per circuit on the zone air temperature. A valve
      opens below ``setpoint - deadband / 2`` and closes above ``setpoint + deadband / 2``.
      The setpoint of a zone is the observation variable
      ``<zone>_air_temperature_setpoint`` when it exists (see
      :class:`~sinergym_lite.utils.wrappers.RandomSetpoints`) and ``setpoint`` otherwise.
    - Supply water temperature: heating curve, linear in the outdoor temperature and
      clipped to ``supply_limits``.

    Works with the discrete (``MultiDiscrete``) and continuous (``Box``) action spaces. The
    valve states are kept between calls; call :meth:`reset` at the start of each episode
    (:func:`~sinergym_lite.utils.evaluation.run_episode` does it).
    """

    def __init__(
        self,
        env: gym.Env,
        zones: Sequence[str] = ('living', 'kitchen', 'bed1', 'bed2', 'bed3'),
        setpoint: float = 20.0,
        deadband: float = 0.5,
        heating_curve: Tuple[Tuple[float, float], Tuple[float, float]] = (
            (-18.0, 36.0),
            (15.0, 26.0),
        ),
        supply_limits: Tuple[float, float] = (25.0, 45.0),
    ):
        """
        Args:
            env (gym.Env): Environment (it may be wrapped).
            zones (Sequence[str]): Zone prefixes, in the same order as the valves of the action.
            setpoint (float): Air temperature setpoint [C] of the zones without a setpoint
                variable. Defaults to 20.
            deadband (float): Hysteresis band of the thermostats [C]. Defaults to 0.5.
            heating_curve (Tuple[Tuple[float, float], Tuple[float, float]]): Two points
                (outdoor temperature [C], supply temperature [C]). Defaults to 36 C at
                -18 C and 26 C at 15 C.
            supply_limits (Tuple[float, float]): Supply setpoint limits [C]. Defaults to (25, 45).
        """
        self.observation_variables = env.get_wrapper_attr('observation_variables')
        self.action_space = env.action_space
        self.zones = list(zones)
        self.setpoint = setpoint
        self.deadband = deadband
        (x0, y0), (x1, y1) = sorted(heating_curve)
        self.curve_x, self.curve_y = (x0, x1), (y0, y1)
        self.supply_limits = supply_limits
        self.valves = np.ones(len(self.zones))

    def reset(self) -> None:
        """Reset the internal state of the thermostats (all valves open)."""
        self.valves = np.ones(len(self.zones))

    def supply_temperature(self, outdoor_temperature: float) -> float:
        """Supply water temperature of the heating curve.

        Args:
            outdoor_temperature (float): Outdoor air temperature [C].

        Returns:
            float: Supply water temperature [C].
        """
        t = np.interp(outdoor_temperature, self.curve_x, self.curve_y)
        return float(np.clip(t, *self.supply_limits))

    def act(self, observation: np.ndarray) -> Any:
        """Select an action from an observation.

        Args:
            observation (np.ndarray): Observation of the environment.

        Returns:
            Any: Action of the environment's action space (discrete supply temperatures are
            rounded to the nearest index).
        """
        obs = dict(zip(self.observation_variables, observation))
        for i, zone in enumerate(self.zones):
            setpoint = obs.get(f'{zone}_air_temperature_setpoint', self.setpoint)
            temperature = obs[f'{zone}_air_temperature']
            if temperature < setpoint - self.deadband / 2:
                self.valves[i] = 1
            elif temperature > setpoint + self.deadband / 2:
                self.valves[i] = 0
        supply = self.supply_temperature(obs['outdoor_temperature'])

        if isinstance(self.action_space, gym.spaces.MultiDiscrete):
            index = int(round(supply - self.supply_limits[0]))
            return np.array([*self.valves, index], dtype=np.int64)
        return np.array([*self.valves, supply], dtype=np.float32)

    __call__ = act
