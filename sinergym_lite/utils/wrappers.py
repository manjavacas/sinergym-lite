"""Gymnasium wrappers for the sinergym-lite environments.

- Environment: :class:`RandomSetpoints` (random comfort setpoints per zone).
- Observations: :class:`ObservationFilter` (selection of variables) and
  :class:`DatetimeWrapper` (sine/cosine encoding of the date).
- Actions: :class:`DiscreteHeatingActions` and :class:`ContinuousHeatingActions` (action
  spaces of the registered environments) and :class:`MultiDiscreteToDiscrete` and
  :class:`MultiDiscreteToBox` (action spaces supported by an algorithm).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

# -------------------------------- Environment -------------------------------- #


class RandomSetpoints(gym.Wrapper):
    """Random comfort setpoint for each zone, changed at random times.

    The setpoint of each temperature variable of the reward function is drawn from
    ``setpoint_range`` (multiples of ``resolution``) at every reset and changed during the
    episode. Its comfort range is ``setpoint ± comfort_band / 2``, which replaces the
    seasonal comfort range of the reward function (see
    :meth:`~sinergym_lite.utils.rewards.LinearReward.set_comfort_ranges`).

    - ``random_interval=True``: each setpoint changes independently, with exponentially
      distributed times between changes of mean ``interval_hours``.
    - ``random_interval=False``: all setpoints change every ``interval_hours``.

    A new setpoint is always different from the previous one. Changes happen at the end of
    a control step and apply to the next one. The setpoints are appended to the
    observation as ``<temperature variable>_setpoint``, and ``info['setpoints']`` holds the
    setpoints used to compute the reward of the step. The random generator is the one of
    the environment, so ``reset(seed=...)`` makes the setpoints reproducible.
    """

    def __init__(
        self,
        env: gym.Env,
        temperature_variables: Optional[Sequence[str]] = None,
        setpoint_range: Tuple[float, float] = (19.0, 22.0),
        resolution: float = 0.5,
        comfort_band: float = 2.0,
        interval_hours: float = 24.0,
        random_interval: bool = True,
    ):
        """Wrap an environment and extend its observation space with the setpoints.

        Args:
            env (gym.Env): Environment whose reward function has ``set_comfort_ranges``
                (e.g. :class:`~sinergym_lite.utils.rewards.LinearReward`).
            temperature_variables (Optional[Sequence[str]]): Temperature variables with a
                random setpoint. Defaults to the temperature variables of the reward function.
            setpoint_range (Tuple[float, float]): Lowest and highest setpoint [C].
                Defaults to (19, 22).
            resolution (float): Setpoint step [C]. Defaults to 0.5.
            comfort_band (float): Width of the comfort range around the setpoint [C].
                Defaults to 2.
            interval_hours (float): Mean (``random_interval``) or fixed time between
                changes [h]. Defaults to 24.
            random_interval (bool): Random (True) or fixed (False) times between changes.
                Defaults to True.

        Raises:
            TypeError: If the reward function has no ``set_comfort_ranges`` method.
            ValueError: If the arguments are not valid.
        """
        super().__init__(env)
        self.reward_fn = env.unwrapped.reward_fn  # type: ignore
        if not hasattr(self.reward_fn, 'set_comfort_ranges'):
            raise TypeError('RandomSetpoints requires a reward function with set_comfort_ranges.')
        self.temperature_variables = list(temperature_variables or self.reward_fn.temp_names)
        low, high = setpoint_range
        if low > high or resolution <= 0 or comfort_band < 0 or interval_hours <= 0:
            raise ValueError(
                'RandomSetpoints requires setpoint_range low <= high, resolution > 0, '
                'comfort_band >= 0 and interval_hours > 0.'
            )
        self.values = np.round(np.arange(low, high + resolution / 2, resolution), 6)
        self.comfort_band = comfort_band
        self.interval_hours = interval_hours
        self.random_interval = random_interval
        step_hours = env.get_wrapper_attr('step_size') / 3600
        # Probability of a change per control step (random) or steps between changes (fixed)
        self.change_probability = 1.0 - np.exp(-step_hours / interval_hours)
        self.steps_between_changes = max(int(round(interval_hours / step_hours)), 1)

        self.observation_variables: List[str] = [
            *env.get_wrapper_attr('observation_variables'),
            *(f'{v}_setpoint' for v in self.temperature_variables),
        ]
        space = env.observation_space
        n = len(self.temperature_variables)
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([space.low, np.full(n, low)]).astype(np.float32),  # type: ignore
            high=np.concatenate([space.high, np.full(n, high)]).astype(np.float32),  # type: ignore
            dtype=np.float32,
        )
        self.setpoints = np.full(n, (low + high) / 2)
        self.steps = 0

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and draw the setpoints of the first control step.

        Args:
            seed (Optional[int]): Seed of the environment (and of the setpoint draws).
                Defaults to None.
            options (Optional[Dict[str, Any]]): Reset options of the environment. Defaults
                to None.

        Returns:
            Tuple[np.ndarray, Dict[str, Any]]: Observation with the setpoints appended and
            info with ``setpoints``.
        """
        obs, info = self.env.reset(seed=seed, options=options)
        self.steps = 0
        self.setpoints = self.np_random.choice(self.values, size=len(self.temperature_variables))
        self._apply()
        info['setpoints'] = self.setpoint_dict()
        return self._observation(obs), info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step the environment and change the setpoints for the next control step.

        Args:
            action (Any): Action of the wrapped environment.

        Returns:
            Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]: Observation with the
            setpoints of the next control step appended, reward, terminated, truncated and
            info with ``setpoints`` (the setpoints used to compute the reward of the step).
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        info['setpoints'] = self.setpoint_dict()
        self.steps += 1
        if self.random_interval:
            change = self.np_random.random(len(self.setpoints)) < self.change_probability
        else:
            change = np.full(len(self.setpoints), self.steps % self.steps_between_changes == 0)
        for i in np.flatnonzero(change):
            options = self.values[self.values != self.setpoints[i]]
            if len(options):
                self.setpoints[i] = self.np_random.choice(options)
        self._apply()
        return self._observation(obs), reward, terminated, truncated, info

    def setpoint_dict(self) -> Dict[str, float]:
        """Current setpoints.

        Returns:
            Dict[str, float]: ``{temperature variable: setpoint [C]}``.
        """
        return {v: float(s) for v, s in zip(self.temperature_variables, self.setpoints)}

    def _apply(self) -> None:
        """Set the comfort ranges of the reward function from the current setpoints."""
        half = self.comfort_band / 2
        self.reward_fn.set_comfort_ranges(
            {v: (s - half, s + half) for v, s in self.setpoint_dict().items()}
        )

    def _observation(self, obs: np.ndarray) -> np.ndarray:
        """Append the current setpoints to an observation.

        Args:
            obs (np.ndarray): Observation of the wrapped environment.

        Returns:
            np.ndarray: ``float32`` observation followed by the setpoints.
        """
        return np.concatenate([obs, self.setpoints]).astype(np.float32)


# -------------------------------- Observations -------------------------------- #


class ObservationFilter(gym.ObservationWrapper):
    """Keep only some observation variables, in a given order."""

    def __init__(self, env: gym.Env, variables: Sequence[str]):
        """Wrap an environment and build the reduced observation space.

        Args:
            env (gym.Env): Environment with ``observation_variables`` and a ``Box``
                observation space.
            variables (Sequence[str]): Variables to keep.

        Raises:
            ValueError: If a variable is not an observation variable of ``env``.
        """
        super().__init__(env)
        source = list(env.get_wrapper_attr('observation_variables'))
        unknown = [v for v in variables if v not in source]
        if unknown:
            raise ValueError(f'Unknown observation variables {unknown}. Available: {source}.')
        self.indices = np.array([source.index(v) for v in variables], dtype=np.int64)
        self.observation_variables: List[str] = list(variables)
        space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=space.low[self.indices],  # type: ignore
            high=space.high[self.indices],  # type: ignore
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        """Select the variables of an observation.

        Args:
            observation (np.ndarray): Observation of the wrapped environment.

        Returns:
            np.ndarray: ``float32`` values of the kept variables, in the order of
            ``observation_variables``.
        """
        return np.asarray(observation, dtype=np.float32)[self.indices]


class DatetimeWrapper(gym.ObservationWrapper):
    """Replace ``month``, ``day_of_month`` and ``hour`` with their cosine and sine.

    A variable ``x`` with period ``T`` becomes ``cos(2 pi x / T)`` and ``sin(2 pi x / T)``
    (month and day start at 0), so that the end and the start of a cycle are close. The
    new observation variables are ``month_cos``, ``month_sin``, ``day_cos``, ``day_sin``,
    ``hour_cos`` and ``hour_sin``, in the position of the original ones. Variables absent
    from the observation are not added.
    """

    # Original variable -> (new variables, offset, period)
    ENCODINGS = {
        'month': (('month_cos', 'month_sin'), 1, 12),
        'day_of_month': (('day_cos', 'day_sin'), 1, 31),
        'hour': (('hour_cos', 'hour_sin'), 0, 24),
    }

    def __init__(self, env: gym.Env):
        """Wrap an environment and build the encoded observation space.

        Args:
            env (gym.Env): Environment whose observation variables include ``month``,
                ``day_of_month`` and/or ``hour``.

        Raises:
            ValueError: If none of these variables is observed.
        """
        super().__init__(env)
        self.source_variables: List[str] = list(env.get_wrapper_attr('observation_variables'))
        if not set(self.ENCODINGS) & set(self.source_variables):
            raise ValueError(
                f'DatetimeWrapper requires at least one of the variables {list(self.ENCODINGS)}.'
            )

        self.observation_variables: List[str] = []
        for name in self.source_variables:
            if name in self.ENCODINGS:
                self.observation_variables.extend(self.ENCODINGS[name][0])
            else:
                self.observation_variables.append(name)

        space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=float(np.min(space.low)),  # type: ignore
            high=float(np.max(space.high)),  # type: ignore
            shape=(len(self.observation_variables),),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        """Encode the date variables of an observation.

        Args:
            observation (np.ndarray): Observation of the wrapped environment.

        Returns:
            np.ndarray: Observation ordered as ``observation_variables``.
        """
        values: List[float] = []
        for name, value in zip(self.source_variables, observation):
            encoding = self.ENCODINGS.get(name)
            if encoding is None:
                values.append(value)
            else:
                _, offset, period = encoding
                angle = 2 * np.pi * (value - offset) / period
                values.extend((np.cos(angle), np.sin(angle)))
        return np.array(values, dtype=np.float32)


# ---------------------------------- Actions ---------------------------------- #


class DiscreteHeatingActions(gym.ActionWrapper):
    """Discrete valve states and supply water temperature.

    For environments whose actuators are ``n`` valves (0 closed, 1 open) followed by the
    supply water temperature setpoint, with a ``Box`` action space whose bounds give the
    temperature limits. The exposed space is ``MultiDiscrete([2] * n + [k])``: the valve
    states and a temperature index ``i`` that sets the supply temperature to
    ``low + i * supply_step``, with ``k`` levels between the limits.
    """

    def __init__(self, env: gym.Env, supply_step: float = 1.0):
        """Wrap an environment with a ``MultiDiscrete`` action space.

        Args:
            env (gym.Env): Environment with a ``Box`` action space: valves, then supply
                water temperature.
            supply_step (float): Difference between consecutive supply temperatures [C].
                Defaults to 1.

        Raises:
            TypeError: If the action space of the environment is not a ``Box``.
            ValueError: If ``supply_step`` is not positive.
        """
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError(f'DiscreteHeatingActions requires a Box space, got {space}.')
        if supply_step <= 0:
            raise ValueError(f'supply_step must be positive, got {supply_step}.')
        self.n_valves = space.shape[0] - 1
        self.supply_limits = (float(space.low[-1]), float(space.high[-1]))
        self.supply_step = supply_step
        levels = int(round((self.supply_limits[1] - self.supply_limits[0]) / supply_step)) + 1
        self.action_space = gym.spaces.MultiDiscrete([2] * self.n_valves + [levels])

    def action(self, action: Any) -> np.ndarray:
        """Map a discrete action to the actuator values.

        Args:
            action (Any): Valve states (0 or 1) and the supply temperature index.

        Returns:
            np.ndarray: ``float32`` valve states and supply temperature ``low + i *
            supply_step`` [C], clipped to the limits of the action space.
        """
        action = np.asarray(action)
        supply = self.supply_limits[0] + float(action[self.n_valves]) * self.supply_step
        supply = float(np.clip(supply, *self.supply_limits))
        return np.array([*action[:self.n_valves], supply], dtype=np.float32)


class ContinuousHeatingActions(gym.ActionWrapper):
    """Continuous valve values, rounded to open or closed, and supply water temperature.

    For environments whose actuators are valves (0 closed, 1 open) followed by the supply
    water temperature setpoint, with a ``Box`` action space. The exposed space is the same
    ``Box``; a valve opens when its value is at least ``valve_threshold``.
    """

    def __init__(self, env: gym.Env, valve_threshold: float = 0.5):
        """Wrap an environment with a ``Box`` action space with continuous valve values.

        Args:
            env (gym.Env): Environment with a ``Box`` action space: valves, then supply
                water temperature.
            valve_threshold (float): Valve values greater than or equal to this threshold
                open the valve. Defaults to 0.5.

        Raises:
            TypeError: If the action space of the environment is not a ``Box``.
        """
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError(f'ContinuousHeatingActions requires a Box space, got {space}.')
        self.n_valves = space.shape[0] - 1
        self.supply_limits = (float(space.low[-1]), float(space.high[-1]))
        self.valve_threshold = valve_threshold
        self.action_space = space

    def action(self, action: Any) -> np.ndarray:
        """Map a continuous action to the actuator values.

        Args:
            action (Any): Valve values in [0, 1] and the supply temperature [C].

        Returns:
            np.ndarray: ``float32`` valve states (1 when the value is at least
            ``valve_threshold``, 0 otherwise) and supply temperature, clipped to the
            limits of the action space.
        """
        action = np.asarray(action, dtype=np.float64)
        valves = (action[:self.n_valves] >= self.valve_threshold).astype(np.float32)
        supply = float(np.clip(action[self.n_valves], *self.supply_limits))
        return np.array([*valves, supply], dtype=np.float32)


class MultiDiscreteToDiscrete(gym.ActionWrapper):
    """Expose a ``MultiDiscrete`` action space as a single ``Discrete`` space.

    Action ``k`` is the ``k``-th combination of sub-actions in row-major order, so the new
    space has ``prod(nvec)`` actions. For algorithms that only support ``Discrete`` spaces.
    """

    def __init__(self, env: gym.Env):
        """Wrap an environment with a ``Discrete(prod(nvec))`` action space.

        Args:
            env (gym.Env): Environment with a one-dimensional ``MultiDiscrete`` action space.

        Raises:
            TypeError: If the action space is not ``MultiDiscrete``.
        """
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.MultiDiscrete):
            raise TypeError(f'MultiDiscreteToDiscrete requires a MultiDiscrete space, got {space}.')
        self.nvec = space.nvec
        self.start = space.start
        self.action_space = gym.spaces.Discrete(int(np.prod(self.nvec)))

    def action(self, action: Any) -> np.ndarray:
        """Map a ``Discrete`` action to the ``MultiDiscrete`` space.

        Args:
            action (Any): Index of a combination of sub-actions, in [0, ``prod(nvec)``).

        Returns:
            np.ndarray: ``MultiDiscrete`` action (sub-action of each dimension, plus
            ``start``), with the dtype of the wrapped action space.
        """
        indices = np.unravel_index(int(action), tuple(self.nvec))
        return (np.array(indices) + self.start).astype(self.env.action_space.dtype)

    def reverse_action(self, action: np.ndarray) -> int:
        """Map a ``MultiDiscrete`` action to the ``Discrete`` space.

        Args:
            action (np.ndarray): ``MultiDiscrete`` action.

        Returns:
            int: Index of the combination of sub-actions.
        """
        return int(np.ravel_multi_index(tuple(np.asarray(action) - self.start), tuple(self.nvec)))


class MultiDiscreteToBox(gym.ActionWrapper):
    """Expose a ``MultiDiscrete`` action space as a ``Box`` in [-1, 1].

    In each dimension with ``n`` sub-actions, [-1, 1] is split into ``n`` intervals of the
    same width and each interval selects one sub-action. For algorithms that only
    support ``Box`` spaces.
    """

    def __init__(self, env: gym.Env):
        """Wrap an environment with a ``Box`` action space in [-1, 1].

        Args:
            env (gym.Env): Environment with a one-dimensional ``MultiDiscrete`` action space.

        Raises:
            TypeError: If the action space is not ``MultiDiscrete``.
        """
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.MultiDiscrete):
            raise TypeError(f'MultiDiscreteToBox requires a MultiDiscrete space, got {space}.')
        self.nvec = space.nvec
        self.start = space.start
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=self.nvec.shape, dtype=np.float32
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        """Map a ``Box`` action to the ``MultiDiscrete`` space.

        Args:
            action (np.ndarray): ``Box`` action; values outside [-1, 1] are clipped.

        Returns:
            np.ndarray: ``MultiDiscrete`` action (interval index of each dimension, plus
            ``start``), with the dtype of the wrapped action space.
        """
        fraction = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
        indices = np.minimum(np.floor(fraction * self.nvec), self.nvec - 1)
        return (indices + self.start).astype(self.env.action_space.dtype)

    def reverse_action(self, action: np.ndarray) -> np.ndarray:
        """Map a ``MultiDiscrete`` action to the centre of its ``Box`` interval.

        Args:
            action (np.ndarray): ``MultiDiscrete`` action.

        Returns:
            np.ndarray: ``float32`` ``Box`` action in [-1, 1].
        """
        indices = np.asarray(action) - self.start
        return ((indices + 0.5) / self.nvec * 2.0 - 1.0).astype(np.float32)
