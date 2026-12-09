"""Reward functions.

A reward function receives the observation as a dictionary (variable name -> value)
and returns the reward and a dictionary with its terms, which is added to ``info``.
"""

from datetime import datetime
from typing import Any, Dict, List, Tuple

from sinergym.utils.constants import LOG_REWARD_LEVEL, YEAR
from sinergym.utils.logger import TerminalLogger


class BaseReward:
    """Base class of the reward functions."""

    logger = TerminalLogger().getLogger(name='REWARD', level=LOG_REWARD_LEVEL)

    def __call__(self, obs_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Compute the reward of an observation.

        Args:
            obs_dict (Dict[str, Any]): Observation (variable name -> value).

        Returns:
            Tuple[float, Dict[str, Any]]: Reward and its terms.
        """
        raise NotImplementedError('Reward classes must implement __call__.')


class LinearReward(BaseReward):
    """Weighted sum of an energy penalty and a comfort penalty.

    .. math::
        R = - W \\lambda_E \\sum P - (1 - W) \\lambda_T \\sum_z \\max(T_{low} - T_z, 0, T_z - T_{up})
    """

    def __init__(
        self,
        temperature_variables: List[str],
        energy_variables: List[str],
        range_comfort_winter: Tuple[float, float],
        range_comfort_summer: Tuple[float, float],
        summer_start: Tuple[int, int] = (6, 1),
        summer_final: Tuple[int, int] = (9, 30),
        energy_weight: float = 0.5,
        lambda_energy: float = 1.0,
        lambda_temperature: float = 1.0,
    ):
        """Create the reward function.

        Args:
            temperature_variables (List[str]): Observation variables with the zone
                temperatures to keep in the comfort range.
            energy_variables (List[str]): Observation variables with the power or energy
                to penalise (summed).
            range_comfort_winter (Tuple[float, float]): Comfort range (low, up) outside
                the summer period.
            range_comfort_summer (Tuple[float, float]): Comfort range (low, up) in the
                summer period.
            summer_start (Tuple[int, int]): First (month, day) of the summer period.
                Defaults to (6, 1).
            summer_final (Tuple[int, int]): Last (month, day) of the summer period.
                Defaults to (9, 30).
            energy_weight (float): Weight W of the energy term, in [0, 1]. Defaults to 0.5.
            lambda_energy (float): Scale factor of the energy term. Defaults to 1.0.
            lambda_temperature (float): Scale factor of the comfort term. Defaults to 1.0.

        Raises:
            ValueError: If ``energy_weight`` is not in [0, 1].
            TypeError: If a variable name is not a string.
        """
        if not 0 <= energy_weight <= 1:
            self.logger.error(f'energy_weight must be in [0, 1], got {energy_weight}.')
            raise ValueError(f'energy_weight must be in [0, 1], got {energy_weight}.')
        if not all(isinstance(v, str) for v in temperature_variables + energy_variables):
            self.logger.error('All variable names must be strings.')
            raise TypeError('All variable names must be strings.')

        self.temp_names = temperature_variables
        self.energy_names = energy_variables
        self.range_comfort_winter = range_comfort_winter
        self.range_comfort_summer = range_comfort_summer
        self.summer_start = summer_start
        self.summer_final = summer_final
        self.W_energy = energy_weight
        self.lambda_energy = lambda_energy
        self.lambda_temp = lambda_temperature

        self.logger.info('Reward function initialized.')

    def __call__(self, obs_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Compute the reward of an observation.

        Args:
            obs_dict (Dict[str, Any]): Observation (variable name -> value). It must
                contain ``month`` and ``day_of_month`` to select the comfort range.

        Returns:
            Tuple[float, Dict[str, Any]]: Reward and its terms: ``energy_term``,
            ``comfort_term``, ``energy_penalty``, ``comfort_penalty``,
            ``total_power_demand`` (sum of the energy variables),
            ``total_temperature_violation`` (sum over zones, in degrees) and
            ``reward_weight``.
        """
        total_energy = sum(obs_dict[v] for v in self.energy_names)
        total_violation = sum(self._temperature_violations(obs_dict))
        energy_penalty, comfort_penalty = -total_energy, -total_violation

        energy_term = self.lambda_energy * self.W_energy * energy_penalty
        comfort_term = self.lambda_temp * (1 - self.W_energy) * comfort_penalty

        return energy_term + comfort_term, {
            'energy_term': energy_term,
            'comfort_term': comfort_term,
            'energy_penalty': energy_penalty,
            'comfort_penalty': comfort_penalty,
            'total_power_demand': total_energy,
            'total_temperature_violation': total_violation,
            'reward_weight': self.W_energy,
        }

    def _temperature_violations(self, obs_dict: Dict[str, Any]) -> List[float]:
        """Distance of each temperature variable to the comfort range of the current date.

        Args:
            obs_dict (Dict[str, Any]): Observation (variable name -> value).

        Returns:
            List[float]: Violation of each temperature variable (0 inside the range).
        """
        date = datetime(YEAR, int(obs_dict['month']), int(obs_dict['day_of_month']))
        in_summer = datetime(YEAR, *self.summer_start) <= date <= datetime(YEAR, *self.summer_final)
        low, up = self.range_comfort_summer if in_summer else self.range_comfort_winter
        return [max(low - obs_dict[v], 0.0, obs_dict[v] - up) for v in self.temp_names]
