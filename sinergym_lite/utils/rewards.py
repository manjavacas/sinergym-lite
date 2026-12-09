"""Reward functions.

A reward function receives the observation as a dictionary (variable name -> value)
and returns the reward and a dictionary with its terms, which is added to ``info``.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sinergym_lite.utils.constants import LOG_REWARD_LEVEL, YEAR
from sinergym_lite.utils.logger import TerminalLogger


class BaseReward:
    """Base class of the reward functions."""

    logger = TerminalLogger().getLogger(name='REWARD', level=LOG_REWARD_LEVEL)

    def __call__(self, obs_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Compute the reward of an observation.

        Args:
            obs_dict (Dict[str, Any]): Observation (variable name -> value).

        Returns:
            Tuple[float, Dict[str, Any]]: Reward and its terms.

        Raises:
            NotImplementedError: Always; subclasses implement the reward.
        """
        raise NotImplementedError('Reward classes must implement __call__.')


class LinearReward(BaseReward):
    """Weighted sum of an energy penalty and a comfort penalty.

    .. math::
        R = - W \\lambda_E P - (1 - W) \\lambda_T C

    where :math:`P` is the sum of the energy variables and
    :math:`C = \\sum_z \\max(T_{low,z} - T_z, 0, T_z - T_{up,z})` the sum of the distances
    of the temperature variables to their comfort range.

    The comfort range of a temperature variable is the seasonal one (winter or summer),
    unless it is set with :meth:`set_comfort_ranges` (e.g. by
    :class:`~sinergym_lite.utils.wrappers.RandomSetpoints`).
    """

    def __init__(
        self,
        temperature_variables: List[str],
        energy_variables: List[str],
        range_comfort_winter: Tuple[float, float],
        range_comfort_summer: Tuple[float, float],
        summer_start: Tuple[int, int] = (5, 1),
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
                Defaults to (5, 1), the day after the heating season of the building.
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
        # Comfort ranges that replace the seasonal one: {temperature variable: (low, up)}
        self.comfort_ranges_override: Dict[str, Tuple[float, float]] = {}

        self.logger.debug('Reward function initialized.')

    def set_comfort_ranges(self, ranges: Optional[Dict[str, Tuple[float, float]]]) -> None:
        """Set the comfort range of some temperature variables.

        Args:
            ranges (Optional[Dict[str, Tuple[float, float]]]): ``{temperature variable:
                (low, up)}``. The other variables keep the seasonal range. None restores the
                seasonal range of all of them.

        Raises:
            ValueError: If a variable is not one of ``temperature_variables``.
        """
        ranges = dict(ranges or {})
        unknown = set(ranges) - set(self.temp_names)
        if unknown:
            raise ValueError(f'Unknown temperature variables {sorted(unknown)}.')
        self.comfort_ranges_override = {k: (float(lo), float(up)) for k, (lo, up) in ranges.items()}

    def comfort_ranges(self, obs_dict: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
        """Comfort range of each temperature variable for an observation.

        Args:
            obs_dict (Dict[str, Any]): Observation (variable name -> value). It must
                contain ``month`` and ``day_of_month`` to select the seasonal range.

        Returns:
            Dict[str, Tuple[float, float]]: ``{temperature variable: (low, up)}``.
        """
        date = datetime(YEAR, int(obs_dict['month']), int(obs_dict['day_of_month']))
        in_summer = datetime(YEAR, *self.summer_start) <= date <= datetime(YEAR, *self.summer_final)
        seasonal = tuple(self.range_comfort_summer if in_summer else self.range_comfort_winter)
        return {v: self.comfort_ranges_override.get(v, seasonal) for v in self.temp_names}

    def __call__(self, obs_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Compute the reward of an observation.

        Args:
            obs_dict (Dict[str, Any]): Observation (variable name -> value). It must
                contain ``month`` and ``day_of_month`` to select the seasonal range.

        Returns:
            Tuple[float, Dict[str, Any]]: Reward and its terms: ``energy_term``,
            ``comfort_term``, ``energy_penalty``, ``comfort_penalty``,
            ``total_power_demand`` (sum of the energy variables),
            ``total_temperature_violation`` (sum over zones, in degrees),
            ``reward_weight`` and ``comfort_ranges`` (``{temperature variable: (low, up)}``).
        """
        ranges = self.comfort_ranges(obs_dict)
        total_energy = float(sum(obs_dict[v] for v in self.energy_names))
        total_violation = float(sum(
            max(low - obs_dict[v], 0.0, obs_dict[v] - up) for v, (low, up) in ranges.items()
        ))
        energy_term, comfort_term = self._terms(total_energy, total_violation)

        return energy_term + comfort_term, {
            'energy_term': energy_term,
            'comfort_term': comfort_term,
            'energy_penalty': -total_energy,
            'comfort_penalty': -total_violation,
            'total_power_demand': total_energy,
            'total_temperature_violation': total_violation,
            'reward_weight': self.W_energy,
            'comfort_ranges': ranges,
        }

    def _terms(self, energy: float, violation: float) -> Tuple[float, float]:
        """Energy and comfort terms of the reward.

        Args:
            energy (float): Sum of the energy variables (P).
            violation (float): Sum of the comfort violations (C).

        Returns:
            Tuple[float, float]: Energy term and comfort term.
        """
        energy_term = -self.lambda_energy * self.W_energy * energy
        comfort_term = -self.lambda_temp * (1 - self.W_energy) * violation
        return energy_term, comfort_term


class ComfortPriorityReward(LinearReward):
    """Linear reward whose energy penalty decreases while comfort is violated.

    .. math::
        R = - W \\lambda_E \\frac{P}{\\sqrt{1 + C}} - (1 - W) \\lambda_T C

    With large comfort violations the reward is dominated by the comfort term, so comfort is
    recovered first; once the zones are in their comfort range (:math:`C = 0`) the energy
    term is the one of :class:`LinearReward`. Arguments, terms and comfort ranges are the
    same as in :class:`LinearReward`.
    """

    def _terms(self, energy: float, violation: float) -> Tuple[float, float]:
        """Energy and comfort terms of the reward.

        Args:
            energy (float): Sum of the energy variables (P).
            violation (float): Sum of the comfort violations (C).

        Returns:
            Tuple[float, float]: Energy term (divided by ``sqrt(1 + C)``) and comfort term.
        """
        energy_term = -self.lambda_energy * self.W_energy * energy / np.sqrt(1.0 + violation)
        comfort_term = -self.lambda_temp * (1 - self.W_energy) * violation
        return float(energy_term), comfort_term
