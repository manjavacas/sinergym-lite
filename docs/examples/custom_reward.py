"""Custom reward: electricity price that depends on the hour.

``TimeOfUseReward`` extends ``LinearReward``: the energy term is multiplied by
``peak_price`` during the peak hours. The rule-based controller is run with the registered
reward and with the new one on the same week.

    uv run python docs/examples/custom_reward.py

To use the reward with scripts/rl.py, place the class in an importable module and set
``environment.reward: <module>:TimeOfUseReward``.
"""

from typing import Any, Dict, Sequence, Tuple

from sinergym_lite.utils.controllers import RadiantRBC
from sinergym_lite.utils.evaluation import make_env, run_episode
from sinergym_lite.utils.rewards import LinearReward


class TimeOfUseReward(LinearReward):
    """``LinearReward`` with the energy term multiplied by ``peak_price`` in peak hours."""

    def __init__(self, *args, peak_hours: Sequence[int] = (7, 8, 9, 17, 18, 19, 20),
                 peak_price: float = 2.0, **kwargs):
        """Create the reward function.

        Args:
            *args (Any): Positional arguments of ``LinearReward``.
            peak_hours (Sequence[int]): Hours (0-23) with the peak price. Defaults to 7-9
                and 17-20.
            peak_price (float): Factor of the energy term in peak hours. Defaults to 2.
            **kwargs (Any): Keyword arguments of ``LinearReward``.
        """
        super().__init__(*args, **kwargs)
        self.peak_hours = set(peak_hours)
        self.peak_price = peak_price

    def __call__(self, obs_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Compute the reward of an observation.

        Args:
            obs_dict (Dict[str, Any]): Observation (variable name -> value), with ``hour``.

        Returns:
            Tuple[float, Dict[str, Any]]: Reward and the terms of ``LinearReward``, with
            ``energy_term`` multiplied by ``peak_price`` in peak hours.
        """
        reward, terms = super().__call__(obs_dict)
        if int(obs_dict['hour']) in self.peak_hours:
            extra = (self.peak_price - 1.0) * terms['energy_term']
            terms['energy_term'] += extra
            reward += extra
        return reward, terms


WEEK = [10, 1, 2023, 16, 1, 2023]
for name, reward, kwargs in (
    ('linear', None, None),
    ('time-of-use', TimeOfUseReward, {'peak_price': 3.0}),
):
    # reward_kwargs are merged with the registered arguments (comfort range, weights, ...)
    env = make_env(runperiod=WEEK, weather_noise=False, reward=reward, reward_kwargs=kwargs)
    data = run_episode(env, RadiantRBC(env), seed=0)
    env.close()
    print(f'{name:12s} reward {data["reward"].sum():8.1f}  '
          f'energy term {data["energy_term"].sum():8.1f}  '
          f'comfort term {data["comfort_term"].sum():8.1f}')
