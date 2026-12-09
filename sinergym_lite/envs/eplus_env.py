"""Gymnasium environment backed by an EnergyPlus simulation."""

from queue import Empty, Full, Queue
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import gymnasium as gym
import numpy as np

from sinergym_lite.config import ModelJSON
from sinergym_lite.simulators import EnergyPlus
from sinergym_lite.utils.constants import LOG_ENV_LEVEL
from sinergym_lite.utils.logger import TerminalLogger, progress_bar
from sinergym_lite.utils.rewards import BaseReward, LinearReward

# (sigma, mu, tau) or (sigma, mu, tau, (min, max)); sigma, mu and tau can also be
# (low, high) ranges, sampled uniformly at every reset.
WeatherVariability = Dict[str, Tuple[Any, ...]]


def _mean_term(values: List[Any]) -> Any:
    """Combine the values of a reward term over the simulation steps of a control step.

    Args:
        values (List[Any]): Values of the term, one per simulation step.

    Returns:
        Any: Mean of the values (float) if they are all numbers (booleans excluded),
        otherwise the last value.
    """
    if all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in values):
        return float(np.mean(values))
    return values[-1]


class EplusEnv(gym.Env):
    """Gymnasium environment where each episode is one EnergyPlus run.

    ``reset`` prepares the episode folder (building model and weather file) and starts
    EnergyPlus in a background thread; ``step`` applies one action during one control step
    and returns the observation at its end.

    The simulation step is set by the building model (``timesteps_per_hour``) and the
    control step by ``actions_per_hour``: each action is held during
    ``simulation_steps_per_action`` simulation steps. The reward of a control step is the
    mean of the rewards of its simulation steps; the observations and rewards of every
    simulation step are returned in ``info['substeps']``.

    Observations are ``float32`` arrays ordered as ``observation_variables`` (time
    variables, then output variables, then meters). Actions are ordered as
    ``action_variables``.
    """

    metadata = {'render_modes': []}

    logger = TerminalLogger().getLogger(name='ENVIRONMENT', level=LOG_ENV_LEVEL)

    def __init__(
        self,
        building_file: str,
        weather_files: Union[str, List[str]],
        action_space: gym.spaces.Box = gym.spaces.Box(
            low=0, high=0, shape=(0,), dtype=np.float32
        ),
        time_variables: List[str] = [],
        variables: Dict[str, Tuple[str, str]] = {},
        meters: Dict[str, str] = {},
        actuators: Dict[str, Tuple[str, str, str]] = {},
        context: Dict[str, Tuple[str, str, str]] = {},
        initial_context: Optional[List[float]] = None,
        weather_variability: Optional[WeatherVariability] = None,
        actions_per_hour: Optional[int] = None,
        reward: Type[BaseReward] = LinearReward,
        reward_kwargs: Dict[str, Any] = {},
        max_ep_store: int = 10,
        env_name: str = 'eplus-env-v1',
        building_config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
    ):
        """Create the building model, the EnergyPlus simulator and the spaces.

        Args:
            building_file (str): epJSON file name in ``sinergym_lite/data/buildings`` (or a
                path).
            weather_files (Union[str, List[str]]): EPW file name(s) in
                ``sinergym_lite/data/weather``. With a list, one file is sampled per episode.
            action_space (gym.spaces.Box): Action space; one dimension per actuator.
                Defaults to an empty space (no control).
            time_variables (List[str]): EnergyPlus ``api.exchange`` time methods to observe
                (e.g. ``'month'``, ``'hour'``). Defaults to [].
            variables (Dict[str, Tuple[str, str]]): Output variables to observe:
                ``{name: (EnergyPlus variable, key)}``. Defaults to {}.
            meters (Dict[str, str]): Meters to observe: ``{name: EnergyPlus meter}``.
                Defaults to {}.
            actuators (Dict[str, Tuple[str, str, str]]): Actuators controlled by the agent:
                ``{name: (component type, control type, actuator key)}``. Defaults to {}.
            context (Dict[str, Tuple[str, str, str]]): Actuators not controlled by the agent
                that can be changed during the episode with :meth:`update_context`, with
                the same format as ``actuators``. Defaults to {}.
            initial_context (Optional[List[float]]): Context values applied at every reset.
                Defaults to None.
            weather_variability (Optional[WeatherVariability]): Ornstein-Uhlenbeck noise
                added to EPW columns at every reset: ``{column: (sigma, mu, tau)}`` or
                ``{column: (sigma, mu, tau, (min, max))}``. Defaults to None (no noise).
            actions_per_hour (Optional[int]): Agent actions per hour. It must divide the
                simulation steps per hour of the building model. Defaults to None (one
                action per simulation step).
            reward (Type[BaseReward]): Reward class. Defaults to LinearReward.
            reward_kwargs (Dict[str, Any]): Arguments of the reward class. Defaults to {}.
            max_ep_store (int): Number of most recent episode folders kept on disk.
                Defaults to 10.
            env_name (str): Name of the environment and of its output folder.
                Defaults to ``'eplus-env-v1'``.
            building_config (Optional[Dict[str, Any]]): Changes applied to the building
                model, e.g. ``{'runperiod': [d, m, y, d, m, y], 'timesteps_per_hour': 4}``.
                Defaults to None.
            seed (Optional[int]): Seed of the random generator (weather selection, weather
                noise and wrappers that use ``np_random``). ``reset(seed=...)`` reseeds it.
                Defaults to None.

        Raises:
            ValueError: If the arguments are not consistent (see :meth:`_check_eplus_env`).
        """
        self.logger.info(f'Creating environment {env_name}.')

        self.np_random = np.random.Generator(np.random.PCG64(seed))

        self.building_file = building_file
        self.weather_files = weather_files

        self.time_variables = time_variables
        self.variables = variables
        self.meters = meters
        self.actuators = actuators
        self.context = context

        self.observation_variables = (
            self.time_variables + list(self.variables.keys()) + list(self.meters.keys())
        )
        self.action_variables = list(self.actuators.keys())
        self.context_variables = list(self.context.keys())

        # Building model and episode folders
        self.max_ep_store = max_ep_store
        self.building_config = building_config
        self.model = ModelJSON(
            env_name=env_name,
            json_file=self.building_file,
            weather_files=self.weather_files,
            variables=self.variables,
            meters=self.meters,
            max_ep_store=self.max_ep_store,
            building_config=self.building_config,
            np_random=self.np_random,
        )

        # Control step: number of simulation steps per action
        steps_per_hour = int(self.model.runperiod['n_steps_per_hour'])
        self.actions_per_hour = int(actions_per_hour or steps_per_hour)
        self.simulation_steps_per_action = max(steps_per_hour // self.actions_per_hour, 1)

        self.name = env_name
        self.episode = 0
        self.timestep = 0
        self._progress = None  # progress bar of the running episode
        self.simulation_timestep = 0

        # Queues shared with the simulator thread (one item at a time)
        self.obs_queue = Queue(maxsize=1)
        self.info_queue = Queue(maxsize=1)
        self.act_queue = Queue(maxsize=1)
        self.context_queue = Queue(maxsize=1)

        self.last_obs: Dict[str, float] = {}
        self.last_info: Dict[str, Any] = {}
        self.last_action: np.ndarray = np.array([], dtype=np.float32)
        self.last_context: np.ndarray = np.array([], dtype=np.float32)

        self.energyplus_simulator = EnergyPlus(
            name=env_name,
            obs_queue=self.obs_queue,
            info_queue=self.info_queue,
            act_queue=self.act_queue,
            context_queue=self.context_queue,
            time_variables=self.time_variables,
            variables=self.variables,
            meters=self.meters,
            actuators=self.actuators,
            context=self.context,
        )

        # Options used by reset when no options are given
        self.default_options: Dict[str, Any] = {}
        if weather_variability:
            self.default_options['weather_variability'] = weather_variability
        if initial_context:
            self.default_options['initial_context'] = initial_context

        self._observation_space = gym.spaces.Box(
            low=-5e7,
            high=5e7,
            shape=(len(self.observation_variables),),
            dtype=np.float32,
        )
        self._action_space = action_space

        self.reward_kwargs = reward_kwargs
        self.reward_fn = reward(**reward_kwargs)

        self._check_eplus_env()
        self.logger.info(
            f'Environment ready: {len(self.observation_variables)} observation variables, '
            f'one action every {self.step_size / 60:g} min, '
            f'simulation step {self.simulation_step_size / 60:g} min.'
        )

    # ---------------------------------- Episode ---------------------------------- #

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Stop the running episode (if any) and start a new one.

        The first observation is taken at the end of the first control step, simulated
        with the actuator values of the building model.

        Args:
            seed (Optional[int]): Seed of the random generator. Defaults to None (the
                generator continues its sequence).
            options (Optional[Dict[str, Any]]): ``weather_variability`` and/or
                ``initial_context`` for this episode. Defaults to the constructor values.

        Returns:
            Tuple[np.ndarray, Dict[str, Any]]: First observation and info dict.

        Raises:
            RuntimeError: If EnergyPlus stops or does not answer before the first
                observation.
        """
        if seed is not None:
            self.np_random = np.random.Generator(np.random.PCG64(seed))
        self.model.np_random = self.np_random

        reset_options = options if options else self.default_options

        self.episode += 1
        self.timestep = 0
        self.simulation_timestep = 0

        self._close_progress()
        self.energyplus_simulator.stop()

        self.last_obs = dict(zip(self.observation_variables, self.observation_space.sample()))
        self.last_info = {'timestep': self.timestep}


        # Episode folder with the building model and (possibly noisy) weather file
        self.episode_dir = self.model.set_episode_working_dir()
        self.model.update_weather_path()
        self.model.adapt_building_to_epw()
        building_path = self.model.save_building_model()
        weather_path = self.model.apply_weather_variability(
            weather_variability=reset_options.get('weather_variability')
        )
        self.logger.debug(
            f'Episode {self.episode} started'
            + (' with weather noise.' if reset_options.get('weather_variability') else '.')
        )
        output_path = self.episode_dir + '/output'
        self.logger.debug(f'EnergyPlus output path: {output_path}')

        if reset_options.get('initial_context'):
            self.update_context(reset_options['initial_context'])

        self.energyplus_simulator.start(
            building_path=building_path,
            weather_path=weather_path,
            output_path=output_path,
        )

        if not self.energyplus_simulator.warmup_complete:
            self._wait_simulator(self.energyplus_simulator.warmup_queue)
        obs = self._wait_simulator(self.obs_queue)
        info = self._wait_simulator(self.info_queue)
        self.simulation_timestep = 1
        # Complete the first control step without setting the actuators (None action)
        for _ in range(self.simulation_steps_per_action - 1):
            self.act_queue.put(None)
            obs = self._wait_simulator(self.obs_queue)
            info = self._wait_simulator(self.info_queue)
            self.simulation_timestep += 1

        info.update({'timestep': self.timestep, 'simulation_timestep': self.simulation_timestep})
        self.last_obs = obs
        self.last_info = info
        self._progress = progress_bar(self.model.timestep_per_episode,
                                      f'{self.name} · episode {self.episode}')
        self._progress.update(self.simulation_timestep)

        self.logger.debug(f'Reset observation: {obs}')
        return np.fromiter(obs.values(), dtype=np.float32), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Apply an action during one control step.

        Args:
            action (np.ndarray): Action contained in ``action_space``.

        Returns:
            Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]: Observation at the end of
            the control step, reward, terminated (always False), truncated (True when the
            run period is over) and info. The reward is the mean of the rewards of the
            simulation steps. ``info`` contains the date, ``action``, ``timestep`` (control
            steps since reset), ``simulation_timestep`` (simulation steps since the start
            of the episode), the reward terms (numeric terms averaged over the simulation
            steps, other terms of the last one) and ``substeps``: one dict per simulation
            step with ``simulation_timestep``, ``observation``, ``reward`` and the reward
            terms. When the run period is over, no simulation step is run: the last
            observation is returned again and ``substeps`` is empty.

        Raises:
            ValueError: If the action is not in the action space.
            RuntimeError: If EnergyPlus failed.
        """
        self.timestep += 1
        terminated = False

        if not self._action_space.contains(action):
            msg = f'Action {action} is not valid for {self._action_space}.'
            self.logger.error(msg)
            raise ValueError(msg)

        if self.energyplus_simulator.failed():
            msg = (
                'EnergyPlus failed with exit code '
                f'{self.energyplus_simulator.sim_results["exit_code"]}.'
            )
            self.logger.critical(msg)
            raise RuntimeError(msg)

        substeps: List[Dict[str, Any]] = []
        for _ in range(self.simulation_steps_per_action):
            if not self._simulate(action):
                break
            reward, terms = self.reward_fn(self.last_obs)
            substeps.append({
                'simulation_timestep': self.simulation_timestep,
                'observation': np.fromiter(self.last_obs.values(), dtype=np.float32),
                'reward': reward,
                **terms,
            })

        truncated = not substeps
        if self._progress is not None:
            self._progress.update(len(substeps))
        if truncated:
            self._close_progress()
            # End of the run period: the last observation is returned again and the
            # timestep counter is not increased
            self.timestep -= 1
            reward, terms = self.reward_fn(self.last_obs)
        else:
            reward = float(np.mean([sub['reward'] for sub in substeps]))
            terms = {key: _mean_term([sub[key] for sub in substeps]) for key in terms}

        info = dict(self.last_info)
        info.update({
            'action': np.asarray(action).tolist(),
            'timestep': self.timestep,
            'simulation_timestep': self.simulation_timestep,
            **terms,
            'substeps': substeps,
        })

        return (
            np.fromiter(self.last_obs.values(), dtype=np.float32),
            reward,
            terminated,
            truncated,
            info,
        )

    def close(self) -> None:
        """Stop the running episode."""
        self._close_progress()
        self.energyplus_simulator.stop()
        self.logger.info(f'Environment {self.name} closed.')

    def _close_progress(self) -> None:
        """Close the progress bar of the running episode, if any."""
        if self._progress is not None:
            self._progress.close()
            self._progress = None

    def update_context(
        self, context_values: Union[np.ndarray, List[float], Dict[str, float]]
    ) -> None:
        """Set the value of the context actuators.

        Args:
            context_values (Union[np.ndarray, List[float], Dict[str, float]]): One value
                per context variable, in the order of ``context_variables``, or a dict
                ``{name: value}`` that updates only some of them (requires a previous
                full update or ``initial_context``).

        Raises:
            ValueError: If a partial update is requested before any full update.
        """
        if isinstance(context_values, dict):
            if self.last_context.size == 0:
                msg = 'A full context (or initial_context) is required before a partial update.'
                self.logger.error(msg)
                raise ValueError(msg)
            base = self.last_context.astype(np.float32, copy=True)
            for name, value in context_values.items():
                if name not in self.context:
                    self.logger.warning(
                        f'Unknown context variable "{name}" (known: {self.context_variables}).'
                    )
                    continue
                base[self.context_variables.index(name)] = float(value)
            context_values = base

        if len(context_values) != len(self.context):
            self.logger.warning(
                f'Context values {context_values} do not match the context variables '
                f'{self.context_variables}.'
            )

        values = np.asarray(context_values, dtype=np.float32)
        # Replace a pending value that the simulator has not consumed yet
        try:
            self.context_queue.get(block=False)
        except Empty:
            pass
        self.context_queue.put(values, block=False)
        self.last_context = values

    # ---------------------------------- Helpers ---------------------------------- #

    def _simulate(self, action: np.ndarray) -> bool:
        """Send an action to EnergyPlus and receive the observation of the next simulation
        step.

        Args:
            action (np.ndarray): Actuator values.

        Returns:
            bool: False if the run period is over (no simulation step was run).
        """
        if self.energyplus_simulator.simulation_complete:
            return False
        # The end of the simulation is asynchronous: if the queues do not answer in
        # time, the run period is over.
        timeout = 2
        try:
            self.act_queue.put(action, timeout=timeout)
            self.last_action = action
            obs = self.obs_queue.get(timeout=timeout)
            info = self.info_queue.get(timeout=timeout)
        except (Full, Empty):
            return False
        self.last_obs, self.last_info = obs, info
        self.simulation_timestep += 1
        return True

    def _wait_simulator(self, queue: Queue, timeout: float = 600.0) -> Any:
        """Get an item from a simulator queue.

        Args:
            queue (Queue): Warmup, observation or info queue.
            timeout (float): Maximum waiting time [s]. Defaults to 600.

        Returns:
            Any: Item from the queue.

        Raises:
            RuntimeError: If some EnergyPlus names are invalid, if EnergyPlus stops, or if
                it does not answer within ``timeout`` seconds.
        """
        waited = 0.0
        while True:
            try:
                return queue.get(timeout=1)
            except Empty:
                waited += 1
                simulator = self.energyplus_simulator
                if simulator.handler_errors:
                    msg = (
                        'Invalid EnergyPlus names in the environment configuration: '
                        f'{simulator.handler_errors}. Check the available names in '
                        f'{self.workspace_path}/data_available.txt'
                    )
                elif not simulator.thread_alive:
                    msg = (
                        'EnergyPlus stopped before the episode started (exit code '
                        f'{simulator.sim_results.get("exit_code")}). See '
                        f'{self.episode_dir}/output/eplusout.err'
                    )
                elif waited >= timeout:
                    msg = f'EnergyPlus did not answer in {timeout} seconds.'
                else:
                    continue
                self.logger.critical(msg)
                raise RuntimeError(msg)

    def _check_eplus_env(self) -> None:
        """Check that spaces, variable names and default options are consistent.

        Raises:
            ValueError: If a check fails.
        """
        n_obs = self._observation_space.shape[0]  # type: ignore
        if len(self.observation_variables) != n_obs:
            raise ValueError(
                f'Observation space has {n_obs} dimensions but '
                f'{len(self.observation_variables)} observation variables are defined.'
            )

        n_act = self._action_space.shape[0]  # type: ignore
        if len(self.action_variables) != n_act:
            raise ValueError(
                f'Action space has {n_act} dimensions but '
                f'{len(self.action_variables)} actuators are defined.'
            )

        steps_per_hour = int(self.model.runperiod['n_steps_per_hour'])
        if self.actions_per_hour < 1 or steps_per_hour % self.actions_per_hour:
            raise ValueError(
                f'actions_per_hour ({self.actions_per_hour}) must divide the simulation '
                f'steps per hour ({steps_per_hour}).'
            )

        initial_context = self.default_options.get('initial_context')
        if initial_context and len(initial_context) != len(self.context_variables):
            raise ValueError(
                f'initial_context {initial_context} does not match the context variables '
                f'{self.context_variables}.'
            )

        for column, params in self.default_options.get('weather_variability', {}).items():
            if not isinstance(params, (tuple, list)) or len(params) not in (3, 4):
                raise ValueError(
                    f'Weather variability of "{column}" must be (sigma, mu, tau) or '
                    f'(sigma, mu, tau, (min, max)); got {params}.'
                )
            for value in params[:3]:
                if not isinstance(value, (int, float)) and not (
                    isinstance(value, (tuple, list)) and len(value) == 2
                ):
                    raise ValueError(
                        f'Weather variability of "{column}": {value} must be a number or '
                        'a (low, high) range.'
                    )
            if len(params) == 4 and not (
                isinstance(params[3], (tuple, list)) and len(params[3]) == 2
            ):
                raise ValueError(
                    f'Weather variability of "{column}": range {params[3]} must be (min, max).'
                )

    # -------------------------------- Properties -------------------------------- #

    @property
    def action_space(self) -> gym.spaces.Space[Any]:
        """Action space of the environment.

        Returns:
            gym.spaces.Space[Any]: Action space, one dimension per actuator.
        """
        return self._action_space

    @action_space.setter
    def action_space(self, space: gym.spaces.Space[Any]):
        """Replace the action space.

        Args:
            space (gym.spaces.Space[Any]): New action space.
        """
        self._action_space = space

    @property
    def observation_space(self) -> gym.spaces.Space[Any]:
        """Observation space of the environment.

        Returns:
            gym.spaces.Space[Any]: ``Box`` with one dimension per observation variable.
        """
        return self._observation_space

    @observation_space.setter
    def observation_space(self, space: gym.spaces.Space[Any]):
        """Replace the observation space.

        Args:
            space (gym.spaces.Space[Any]): New observation space.
        """
        self._observation_space = space

    @property
    def is_running(self) -> bool:
        """Whether an EnergyPlus episode is running.

        Returns:
            bool: True while the simulation thread of the episode is running.
        """
        return self.energyplus_simulator.is_running

    @property
    def runperiod(self) -> Dict[str, int]:
        """Run period of an episode.

        Returns:
            Dict[str, int]: Start and end dates, start weekday and simulation steps per hour
            (see :meth:`~sinergym_lite.config.modeling.ModelJSON.get_eplus_runperiod`).
        """
        return self.model.runperiod

    @property
    def episode_length(self) -> float:
        """Length of an episode.

        Returns:
            float: Episode length [s].
        """
        return self.model.episode_length

    @property
    def timestep_per_episode(self) -> int:
        """Number of control steps of an episode.

        The first control step is simulated by ``reset``, so an episode has
        ``timestep_per_episode - 1`` transitions.

        Returns:
            int: Control steps per episode.
        """
        return self.model.timestep_per_episode // self.simulation_steps_per_action

    @property
    def step_size(self) -> float:
        """Length of a control step.

        Returns:
            float: Control step [s].
        """
        return self.model.step_size * self.simulation_steps_per_action

    @property
    def simulation_step_size(self) -> float:
        """Length of a simulation step.

        Returns:
            float: Simulation step [s].
        """
        return self.model.step_size

    @property
    def zone_names(self) -> List[str]:
        """Thermal zones of the building.

        Returns:
            List[str]: Names of the ``Zone`` objects of the building model.
        """
        return self.model.zone_names

    @property
    def workspace_path(self) -> str:
        """Output folder of the environment.

        Returns:
            str: Path of the ``<env_name>-res<N>`` folder.
        """
        return self.model.workspace_path

    @property
    def episode_path(self) -> Optional[str]:
        """Folder of the current episode.

        Returns:
            Optional[str]: Path of the ``episode-<N>`` folder ('' before the first reset).
        """
        return self.model.episode_path

    @property
    def building_path(self) -> str:
        """Source building model.

        Returns:
            str: Path of the epJSON file the environment was created from (the model of
            each episode is written to the episode folder).
        """
        return self.model.building_path

    @property
    def weather_path(self) -> str:
        """Weather file of the current episode, before weather noise.

        Returns:
            str: Path of the EPW file drawn for the current episode.
        """
        return self.model.weather_path
