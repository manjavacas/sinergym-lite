"""Tests of the wrappers (no EnergyPlus simulation)."""

import gymnasium as gym
import numpy as np
import pytest

from sinergym_lite.utils.rewards import LinearReward
from sinergym_lite.utils.wrappers import (
    ContinuousHeatingActions,
    DatetimeWrapper,
    DiscreteHeatingActions,
    MultiDiscreteToBox,
    MultiDiscreteToDiscrete,
    ObservationFilter,
    RandomSetpoints,
)


class DummyEnv(gym.Env):
    """Environment with named observation variables that records the last action."""

    observation_variables = ['month', 'day_of_month', 'hour', 'outdoor_temperature', 't1', 't2']
    step_size = 1800.0

    def __init__(self, action_space=gym.spaces.MultiDiscrete([2, 2, 21])):
        """Create the spaces and a LinearReward on t1 and t2."""
        self.observation_space = gym.spaces.Box(-5e7, 5e7, shape=(6,), dtype=np.float32)
        self.action_space = action_space
        self.last_action = None
        self.reward_fn = LinearReward(['t1', 't2'], ['outdoor_temperature'], (19, 21), (23, 26))

    def reset(self, *, seed=None, options=None):
        """Seed the generator and return a fixed observation (1 January, 00:00)."""
        super().reset(seed=seed)
        return np.array([1, 1, 0, -5.0, 20, 20], dtype=np.float32), {}

    def step(self, action):
        """Record the action and return a fixed observation (16 July, 12:00)."""
        self.last_action = action
        return np.array([7, 16, 12, 3.0, 20, 20], dtype=np.float32), 0.0, False, False, {}


# -------------------------------- Observations -------------------------------- #


def test_datetime_wrapper():
    """Variables, space and sine/cosine values of the encoded date."""
    env = DatetimeWrapper(DummyEnv())
    assert env.get_wrapper_attr('observation_variables') == [
        'month_cos', 'month_sin', 'day_cos', 'day_sin', 'hour_cos', 'hour_sin',
        'outdoor_temperature', 't1', 't2',
    ]
    assert env.observation_space.shape == (9,)
    obs, _ = env.reset()
    np.testing.assert_allclose(obs, [1, 0, 1, 0, 1, 0, -5, 20, 20], atol=1e-6)
    obs, *_ = env.step(np.array([0, 0, 0]))
    np.testing.assert_allclose(obs[:2], [-1, 0], atol=1e-6)  # July: half a year
    np.testing.assert_allclose(obs[4:6], [-1, 0], atol=1e-6)  # 12:00: half a day
    assert env.observation_space.contains(obs)


def test_datetime_wrapper_encodes_the_observed_date_variables():
    """Only the observed date variables are encoded; without any, ValueError is raised."""
    env = DummyEnv()
    env.observation_variables = ['hour', 'outdoor_temperature', 'a', 'b', 'c', 'd']
    assert DatetimeWrapper(env).observation_variables[:3] == ['hour_cos', 'hour_sin',
                                                              'outdoor_temperature']
    env.observation_variables = ['a', 'b', 'c', 'd', 'e', 'f']
    with pytest.raises(ValueError):
        DatetimeWrapper(env)


def test_observation_filter():
    """Selected variables and their order, date encoding after the filter, unknown names."""
    env = ObservationFilter(DummyEnv(), ['t2', 'outdoor_temperature', 'hour'])
    assert env.get_wrapper_attr('observation_variables') == ['t2', 'outdoor_temperature', 'hour']
    assert env.observation_space.shape == (3,)
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs, [20, -5, 0])
    # The date encoding applies to the selected variables
    encoded = DatetimeWrapper(env)
    assert encoded.observation_variables == ['t2', 'outdoor_temperature', 'hour_cos', 'hour_sin']
    with pytest.raises(ValueError, match='Unknown observation variables'):
        ObservationFilter(DummyEnv(), ['t3'])


# -------------------------------- Environment -------------------------------- #


def test_random_setpoints_fixed_interval():
    """Setpoints change every interval to other values and set the reward comfort ranges."""
    base = DummyEnv()
    env = RandomSetpoints(base, setpoint_range=(19, 22), resolution=0.5, comfort_band=2,
                          interval_hours=1, random_interval=False)
    assert env.observation_variables[-2:] == ['t1_setpoint', 't2_setpoint']
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,) and env.observation_space.contains(obs)
    history = [obs[-2:].copy()]
    for _ in range(6):
        obs, _, _, _, info = env.step(np.array([0, 0, 0]))
        history.append(obs[-2:].copy())
    history = np.array(history)
    assert set(history.ravel()) <= set(np.arange(19, 22.5, 0.5))
    # Steps of 30 minutes: every setpoint changes every 2 steps, to a different value
    changed = np.any(np.diff(history, axis=0) != 0, axis=1)
    np.testing.assert_array_equal(changed, [False, True] * 3)
    assert np.all(np.diff(history, axis=0)[1::2] != 0)
    # The comfort range of the reward follows the current setpoints
    t1, t2 = history[-1]
    assert base.reward_fn.comfort_ranges_override == {'t1': (t1 - 1, t1 + 1), 't2': (t2 - 1, t2 + 1)}
    assert info['setpoints'] == {'t1': history[-2][0], 't2': history[-2][1]}


def test_random_setpoints_random_interval_is_reproducible():
    """Random change times are reproducible with the seed and have the configured mean."""
    def sequence(seed):
        """Setpoints of 101 control steps after a reset with a seed."""
        env = RandomSetpoints(DummyEnv(), interval_hours=2)
        obs, _ = env.reset(seed=seed)
        values = [obs[-2:]]
        for _ in range(100):
            values.append(env.step(np.array([0, 0, 0]))[0][-2:])
        return np.array(values)

    first = sequence(0)
    np.testing.assert_array_equal(first, sequence(0))
    assert not np.array_equal(first, sequence(1))
    # Mean time between changes of 2 hours = 4 steps: about 25 changes per setpoint
    changes = (np.diff(first, axis=0) != 0).sum(axis=0)
    assert np.all((10 < changes) & (changes < 45))


def test_random_setpoints_requires_comfort_ranges():
    """A reward function without set_comfort_ranges raises TypeError."""
    env = DummyEnv()
    env.reward_fn = lambda obs: (0.0, {})
    with pytest.raises(TypeError):
        RandomSetpoints(env)


# ---------------------------------- Actions ---------------------------------- #


HEATING_SPACE = gym.spaces.Box(np.array([0, 0, 25], dtype=np.float32),
                               np.array([1, 1, 45], dtype=np.float32))


def test_discrete_heating_actions():
    """Valve states and supply temperature index i -> low + i * supply_step."""
    env = DiscreteHeatingActions(DummyEnv(HEATING_SPACE))
    assert env.action_space == gym.spaces.MultiDiscrete([2, 2, 21])
    env.step(np.array([1, 0, 10]))
    action = env.unwrapped.last_action
    np.testing.assert_array_equal(action, [1, 0, 35])
    assert action.dtype == np.float32
    env.step(np.array([0, 0, 0]))
    np.testing.assert_array_equal(env.unwrapped.last_action, [0, 0, 25])

    env = DiscreteHeatingActions(DummyEnv(HEATING_SPACE), supply_step=2.5)
    assert env.action_space == gym.spaces.MultiDiscrete([2, 2, 9])
    env.step(np.array([0, 1, 8]))
    np.testing.assert_array_equal(env.unwrapped.last_action, [0, 1, 45])

    with pytest.raises(TypeError):
        DiscreteHeatingActions(DummyEnv())
    with pytest.raises(ValueError):
        DiscreteHeatingActions(DummyEnv(HEATING_SPACE), supply_step=0)


def test_continuous_heating_actions():
    """Valve values are rounded at the threshold and the supply temperature is clipped."""
    env = ContinuousHeatingActions(DummyEnv(HEATING_SPACE))
    assert env.action_space == HEATING_SPACE
    env.step(np.array([0.7, 0.49, 33.3]))
    np.testing.assert_allclose(env.unwrapped.last_action, [1, 0, 33.3], rtol=1e-6)
    env.step(np.array([0.5, 0.0, 50.0]))
    np.testing.assert_array_equal(env.unwrapped.last_action, [1, 0, 45])

    env = ContinuousHeatingActions(DummyEnv(HEATING_SPACE), valve_threshold=0.8)
    env.step(np.array([0.7, 0.9, 30.0]))
    np.testing.assert_array_equal(env.unwrapped.last_action, [0, 1, 30])

    with pytest.raises(TypeError):
        ContinuousHeatingActions(DummyEnv())


def test_multidiscrete_to_discrete():
    """Each Discrete index maps to a different valid action and back."""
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
    """Box intervals of equal width, clipping and the inverse mapping to interval centres."""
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


def test_action_wrappers_require_their_space():
    """The action wrappers raise TypeError on a non-MultiDiscrete space."""
    for wrapper in (MultiDiscreteToDiscrete, MultiDiscreteToBox):
        with pytest.raises(TypeError):
            wrapper(DummyEnv(action_space=gym.spaces.Discrete(3)))
