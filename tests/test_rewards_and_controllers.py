"""Tests of the reward functions and the rule-based controller (no EnergyPlus simulation)."""

import gymnasium as gym
import numpy as np
import pytest

from sinergym_lite.utils.controllers import RadiantRBC
from sinergym_lite.utils.rewards import ComfortPriorityReward, LinearReward

KWARGS = dict(
    temperature_variables=['t1', 't2'],
    energy_variables=['power'],
    range_comfort_winter=(19.0, 21.0),
    range_comfort_summer=(23.0, 26.0),
    energy_weight=0.5,
    lambda_energy=1e-3,
    lambda_temperature=1.0,
)


def observation(t1, t2, power, month=1):
    """Observation dict of the test reward variables on the 15th of a month."""
    return {'month': month, 'day_of_month': 15, 't1': t1, 't2': t2, 'power': power}


# ---------------------------------- Rewards ---------------------------------- #


def test_linear_reward():
    """Terms and value of LinearReward with the winter and summer comfort ranges."""
    reward_fn = LinearReward(**KWARGS)
    reward, terms = reward_fn(observation(18.0, 21.5, 2000.0))
    assert terms['total_temperature_violation'] == pytest.approx(1.5)
    assert terms['energy_term'] == pytest.approx(-0.5 * 1e-3 * 2000)
    assert terms['comfort_term'] == pytest.approx(-0.5 * 1.5)
    assert reward == pytest.approx(-1.0 - 0.75)
    assert terms['comfort_ranges'] == {'t1': (19.0, 21.0), 't2': (19.0, 21.0)}
    # Summer range
    _, terms = reward_fn(observation(18.0, 21.5, 0.0, month=7))
    assert terms['total_temperature_violation'] == pytest.approx(5.0 + 1.5)


def test_comfort_ranges_override():
    """set_comfort_ranges replaces the seasonal range of some variables and None restores it."""
    reward_fn = LinearReward(**KWARGS)
    reward_fn.set_comfort_ranges({'t1': (17.0, 19.0)})
    _, terms = reward_fn(observation(18.0, 21.5, 0.0))
    assert terms['comfort_ranges'] == {'t1': (17.0, 19.0), 't2': (19.0, 21.0)}
    assert terms['total_temperature_violation'] == pytest.approx(0.5)
    reward_fn.set_comfort_ranges(None)
    assert reward_fn(observation(18.0, 21.5, 0.0))[1]['total_temperature_violation'] == 1.5
    with pytest.raises(ValueError):
        reward_fn.set_comfort_ranges({'t3': (19.0, 21.0)})


def test_comfort_priority_reward():
    """ComfortPriorityReward scales the energy term by 1 / sqrt(1 + C) and equals
    LinearReward without violation."""
    reward_fn = ComfortPriorityReward(**KWARGS)
    # Violation C = 3: energy penalty divided by sqrt(1 + 3) = 2
    reward, terms = reward_fn(observation(17.0, 22.0, 2000.0))
    assert terms['total_temperature_violation'] == pytest.approx(3.0)
    assert terms['energy_term'] == pytest.approx(-0.5 * 1e-3 * 2000 / 2)
    assert terms['comfort_term'] == pytest.approx(-0.5 * 3.0)
    assert reward == pytest.approx(-0.5 - 1.5)
    # Without violation it is the linear reward
    obs = observation(20.0, 20.5, 2000.0)
    assert reward_fn(obs)[0] == pytest.approx(LinearReward(**KWARGS)(obs)[0])


def test_reward_arguments():
    """An energy weight outside [0, 1] raises ValueError."""
    with pytest.raises(ValueError):
        LinearReward(**{**KWARGS, 'energy_weight': 1.5})


# ------------------------------ Rule-based control ------------------------------ #


class FakeEnv:
    """Object with the attributes used by RadiantRBC."""

    def __init__(self, action_space, variables):
        """Store the action space and the observation variables."""
        self.action_space = action_space
        self.variables = variables

    def get_wrapper_attr(self, name):
        """Return the observation variables (the only attribute read by RadiantRBC)."""
        assert name == 'observation_variables'
        return self.variables


ZONES = ('living', 'kitchen', 'bed1', 'bed2', 'bed3')
VARIABLES = ['outdoor_temperature', *(f'{z}_air_temperature' for z in ZONES)]


def test_rbc_hysteresis_and_heating_curve():
    """Valve hysteresis around 20 C, heating curve points and reset of the valve states."""
    env = FakeEnv(gym.spaces.MultiDiscrete([2, 2, 2, 2, 2, 21]), VARIABLES)
    rbc = RadiantRBC(env)
    # Below 19.75: open; above 20.25: closed; in between: previous state (open)
    action = rbc.act(np.array([-18.0, 19.0, 20.0, 20.5, 19.8, 20.2]))
    np.testing.assert_array_equal(action, [1, 1, 0, 1, 1, 11])  # 36 C at -18 C
    action = rbc.act(np.array([15.0, 20.0, 20.0, 20.0, 20.3, 19.7]))
    np.testing.assert_array_equal(action, [1, 1, 0, 0, 1, 1])  # 26 C at 15 C
    assert rbc.supply_temperature(-30.0) == 36.0
    rbc.reset()
    np.testing.assert_array_equal(rbc.valves, np.ones(5))


def test_rbc_action_spaces_and_setpoints():
    """Actions on the Box space and use of the observed setpoint variables."""
    variables = [*VARIABLES, *(f'{z}_air_temperature_setpoint' for z in ZONES)]
    obs = np.array([0.0, 21.0, 21.0, 21.0, 21.0, 21.0, 22.0, 22.0, 20.0, 20.0, 20.0])

    box = gym.spaces.Box(np.array([0] * 5 + [25], np.float32), np.array([1] * 5 + [45], np.float32))
    action = RadiantRBC(FakeEnv(box, variables)).act(obs)
    assert box.contains(action)
    np.testing.assert_array_equal(action[:5], [1, 1, 0, 0, 0])  # setpoints 22, 22, 20, 20, 20
    assert action[5] == pytest.approx(36 - 10 * 18 / 33, abs=1e-4)
