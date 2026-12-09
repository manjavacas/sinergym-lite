"""Tests of the wrappers (no EnergyPlus simulation)."""

import gymnasium as gym
import numpy as np
import pytest

from sinergym.utils.wrappers import (
    DatetimeWrapper,
    MultiDiscreteToBox,
    MultiDiscreteToDiscrete,
)


class DummyEnv(gym.Env):
    """Environment with named observation variables that records the last action."""

    observation_variables = ['month', 'day_of_month', 'hour', 'outdoor_temperature']

    def __init__(self, action_space=gym.spaces.MultiDiscrete([2, 2, 21])):
        self.observation_space = gym.spaces.Box(-5e7, 5e7, shape=(4,), dtype=np.float32)
        self.action_space = action_space
        self.last_action = None

    def reset(self, *, seed=None, options=None):
        return np.array([1, 1, 0, -5.0], dtype=np.float32), {}

    def step(self, action):
        self.last_action = action
        return np.array([7, 16, 12, 3.0], dtype=np.float32), 0.0, False, False, {}


def test_datetime_wrapper():
    env = DatetimeWrapper(DummyEnv())
    assert env.get_wrapper_attr('observation_variables') == [
        'month_cos', 'month_sin', 'day_cos', 'day_sin', 'hour_cos', 'hour_sin',
        'outdoor_temperature',
    ]
    assert env.observation_space.shape == (7,)
    obs, _ = env.reset()
    np.testing.assert_allclose(obs, [1, 0, 1, 0, 1, 0, -5], atol=1e-6)
    obs, *_ = env.step(np.array([0, 0, 0]))
    np.testing.assert_allclose(obs[:2], [-1, 0], atol=1e-6)  # July: half a year
    np.testing.assert_allclose(obs[4:6], [-1, 0], atol=1e-6)  # 12:00: half a day
    assert env.observation_space.contains(obs)


def test_datetime_wrapper_requires_date_variables():
    env = DummyEnv()
    env.observation_variables = ['hour', 'outdoor_temperature']
    with pytest.raises(ValueError):
        DatetimeWrapper(env)


def test_multidiscrete_to_discrete():
    env = MultiDiscreteToDiscrete(DummyEnv())
    assert env.action_space == gym.spaces.Discrete(2 * 2 * 21)
    seen = set()
    for k in range(env.action_space.n):
        env.step(k)
        action = env.unwrapped.last_action
        assert env.unwrapped.action_space.contains(action)
        assert env.reverse_action(action) == k
        seen.add(tuple(action))
    assert len(seen) == env.action_space.n  # one different action per index


def test_multidiscrete_to_box():
    env = MultiDiscreteToBox(DummyEnv())
    assert env.action_space == gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
    np.testing.assert_array_equal(env.action(np.array([-1, -0.01, -1])), [0, 0, 0])
    np.testing.assert_array_equal(env.action(np.array([0, 1, 1])), [1, 1, 20])
    np.testing.assert_array_equal(env.action(np.array([5, -5, 0])), [1, 0, 10])  # clipped
    # Every interval has the same width and maps back to its centre
    for index in range(21):
        centre = env.reverse_action(np.array([0, 0, index]))
        assert env.action(centre)[2] == index
    env.step(env.action_space.sample())
    assert env.unwrapped.action_space.contains(env.unwrapped.last_action)


def test_action_wrappers_require_multidiscrete():
    for wrapper in (MultiDiscreteToDiscrete, MultiDiscreteToBox):
        with pytest.raises(TypeError):
            wrapper(DummyEnv(action_space=gym.spaces.Discrete(3)))
