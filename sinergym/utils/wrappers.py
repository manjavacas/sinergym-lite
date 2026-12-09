"""Gymnasium wrappers for the Sinergym environments."""

from typing import Any, Callable, List

import gymnasium as gym
import numpy as np

# -------------------------------- Observations -------------------------------- #


class DatetimeWrapper(gym.ObservationWrapper):
    """Replace ``month``, ``day_of_month`` and ``hour`` with their cosine and sine.

    A variable ``x`` with period ``T`` becomes ``cos(2 pi x / T)`` and ``sin(2 pi x / T)``
    (month and day start at 0), so that the end and the start of a cycle are close. The
    new observation variables are ``month_cos``, ``month_sin``, ``day_cos``, ``day_sin``,
    ``hour_cos`` and ``hour_sin``, in the position of the original ones.
    """

    # Original variable -> (new variables, offset, period)
    ENCODINGS = {
        'month': (('month_cos', 'month_sin'), 1, 12),
        'day_of_month': (('day_cos', 'day_sin'), 1, 31),
        'hour': (('hour_cos', 'hour_sin'), 0, 24),
    }

    def __init__(self, env: gym.Env):
        """
        Args:
            env (gym.Env): Environment whose observation variables include ``month``,
                ``day_of_month`` and ``hour``.

        Raises:
            ValueError: If one of these variables is missing.
        """
        super().__init__(env)
        self.source_variables: List[str] = list(env.get_wrapper_attr('observation_variables'))
        missing = set(self.ENCODINGS) - set(self.source_variables)
        if missing:
            raise ValueError(f'DatetimeWrapper requires the observation variables {missing}.')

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


class DiscretizeEnv(gym.ActionWrapper):
    """Expose a discrete action space and map its actions to the wrapped action space."""

    def __init__(
        self,
        env: gym.Env,
        discrete_space: gym.spaces.Space,
        action_mapping: Callable[[Any], np.ndarray],
    ):
        """
        Args:
            env (gym.Env): Environment with a continuous action space.
            discrete_space (gym.spaces.Space): ``Discrete``, ``MultiDiscrete`` or
                ``MultiBinary`` space exposed to the agent.
            action_mapping (Callable[[Any], np.ndarray]): Function that maps an action of
                ``discrete_space`` to an action of the wrapped environment.
        """
        super().__init__(env)
        self.action_space = discrete_space
        self.action_mapping = action_mapping

    def action(self, action: Any) -> np.ndarray:
        """Map a discrete action to the wrapped action space."""
        return self.action_mapping(action)


class MultiDiscreteToDiscrete(gym.ActionWrapper):
    """Expose a ``MultiDiscrete`` action space as a single ``Discrete`` space.

    Action ``k`` is the ``k``-th combination of sub-actions in row-major order, so the new
    space has ``prod(nvec)`` actions. For algorithms that only support ``Discrete`` spaces.
    """

    def __init__(self, env: gym.Env):
        """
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
        """Map a ``Discrete`` action to the ``MultiDiscrete`` space."""
        indices = np.unravel_index(int(action), tuple(self.nvec))
        return (np.array(indices) + self.start).astype(self.env.action_space.dtype)

    def reverse_action(self, action: np.ndarray) -> int:
        """Map a ``MultiDiscrete`` action to the ``Discrete`` space."""
        return int(np.ravel_multi_index(tuple(np.asarray(action) - self.start), tuple(self.nvec)))


class MultiDiscreteToBox(gym.ActionWrapper):
    """Expose a ``MultiDiscrete`` action space as a ``Box`` in [-1, 1].

    In each dimension with ``n`` sub-actions, [-1, 1] is split into ``n`` intervals of the
    same width and each interval selects one sub-action. For algorithms that only
    support ``Box`` spaces.
    """

    def __init__(self, env: gym.Env):
        """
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
        """Map a ``Box`` action to the ``MultiDiscrete`` space."""
        fraction = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
        indices = np.minimum(np.floor(fraction * self.nvec), self.nvec - 1)
        return (indices + self.start).astype(self.env.action_space.dtype)

    def reverse_action(self, action: np.ndarray) -> np.ndarray:
        """Map a ``MultiDiscrete`` action to the centre of its ``Box`` interval."""
        indices = np.asarray(action) - self.start
        return ((indices + 0.5) / self.nvec * 2.0 - 1.0).astype(np.float32)
