"""Train and evaluate a stable-baselines3 or sb3-contrib agent.

The algorithm, its hyperparameters, the environment, the observation and action spaces of
the agent, and the training and evaluation settings are read from a YAML file (see
``scripts/config_rl.yaml`` and ``docs/controllers/rl.md``).

Usage:
    uv run python scripts/rl.py [--config scripts/config_rl.yaml]
    uv run python scripts/rl.py --evaluate out/results/<name> [--model best|final]

Training writes in ``out/results/<name>/``:
    config.yaml                             configuration of the run, with the defaults
    model.zip, vecnormalize.pkl             agent at the end of the training
    best_model.zip, best_vecnormalize.pkl   agent with the highest mean evaluation reward
    progress.csv                            training log of stable-baselines3
    evaluations.csv                         mean metrics of each evaluation
    episode.csv                             first evaluation episode of the best agent
    summary.json, episodes.csv              mean and per-episode metrics of that evaluation

``--evaluate`` evaluates a saved agent with the evaluation settings of its configuration
and rewrites ``episode.csv``, ``summary.json`` and ``episodes.csv``.
"""

import argparse
import copy
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import gymnasium as gym
import numpy as np
import pandas as pd
import sb3_contrib
import stable_baselines3
import torch
import yaml
from gymnasium.wrappers import RescaleAction
from stable_baselines3.common import noise as sb3_noise
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import CSVOutputFormat, KVWriter, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

import sinergym_lite  # noqa: F401
from sinergym_lite.utils.evaluation import (
    ENV_ID,
    EVAL_EPISODES,
    EVAL_SEED,
    RESULTS_DIR,
    describe_runperiod,
    describe_seeds,
    evaluate_policy,
    log_episode,
    make_env,
    print_header,
    print_results,
    save_run,
)
from sinergym_lite.utils.logger import TerminalLogger, console, style
from sinergym_lite.utils.wrappers import (
    DatetimeWrapper,
    MultiDiscreteToBox,
    MultiDiscreteToDiscrete,
    ObservationFilter,
)

# Configuration file used without --config
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_rl.yaml')

# Default values of the configuration (sections and keys)
DEFAULTS: Dict[str, Any] = {
    'policy': 'MlpPolicy',
    'algorithm_kwargs': {},
    'environment': {
        'id': ENV_ID,
        'runperiod': None,
        'simulation_steps_per_hour': None,
        'actions_per_hour': None,
        'weather_noise': True,
        'random_setpoints': False,
        'reward': None,
        'reward_kwargs': {},
    },
    'agent': {
        'action_space': 'auto',
        'observation_variables': None,
        'datetime_encoding': True,
        'normalize_observation': True,
        'normalize_reward': True,
    },
    'training': {
        'episodes': 30,
        'n_envs': 1,
        'seed': 0,
        'device': 'cpu',
    },
    'evaluation': {
        'every': 5,
        'episodes': EVAL_EPISODES,
        'seed': EVAL_SEED,
        'weather_noise': True,
        'deterministic': True,
    },
}

# Metrics of the evaluations written to the training log
LOGGED_METRICS = (
    'reward', 'reward_std', 'hvac_electricity_kWh', 'violation_Kh', 'comfort_%_per_zone'
)

logger = TerminalLogger().getLogger(name='TRAINING', level='INFO')


# ------------------------------- Configuration ------------------------------- #


def load_config(path: str) -> Dict[str, Any]:
    """Read a configuration file and fill in the default values.

    Args:
        path (str): YAML configuration file.

    Returns:
        Dict[str, Any]: Configuration (see :func:`complete_config`).

    Raises:
        ValueError: If the configuration is not valid (see :func:`complete_config`).
    """
    with open(path) as f:
        loaded = yaml.safe_load(f) or {}
    return complete_config(loaded, path)


def complete_config(loaded: Dict[str, Any], source: str = 'configuration') -> Dict[str, Any]:
    """Fill in the default values of a configuration and check it.

    Args:
        loaded (Dict[str, Any]): Configuration read from a YAML file.
        source (str): Name of the configuration in the error messages. Defaults to
            ``'configuration'``.

    Returns:
        Dict[str, Any]: Configuration with all the keys of ``DEFAULTS``, ``name`` and
        ``algorithm``.

    Raises:
        ValueError: If ``algorithm`` is missing, a key is unknown, ``training.n_envs`` is
            not a positive integer or ``training.episodes`` is not a multiple of it.
    """
    if 'algorithm' not in loaded:
        raise ValueError(f'{source}: "algorithm" is required.')
    unknown = set(loaded) - set(DEFAULTS) - {'name', 'algorithm'}
    config: Dict[str, Any] = {
        'name': loaded.get('name') or loaded['algorithm'].lower(),
        'algorithm': loaded['algorithm'],
    }
    for key, default in DEFAULTS.items():
        value = loaded.get(key)
        if isinstance(default, dict) and default:
            value = value or {}
            unknown |= {f'{key}.{k}' for k in set(value) - set(default)}
            config[key] = {**copy.deepcopy(default), **value}
        else:
            config[key] = copy.deepcopy(default) if value is None else value
    if unknown:
        raise ValueError(f'{source}: unknown keys {sorted(unknown)}.')
    n_envs, episodes = config['training']['n_envs'], config['training']['episodes']
    if not isinstance(n_envs, int) or n_envs < 1:
        raise ValueError(f'{source}: training.n_envs must be a positive integer, got {n_envs!r}.')
    if episodes % n_envs:
        raise ValueError(
            f'{source}: training.episodes ({episodes}) must be a multiple of training.n_envs '
            f'({n_envs}).'
        )
    return config


def get_algorithm(name: str) -> Type[BaseAlgorithm]:
    """Return an algorithm class of stable-baselines3 or sb3-contrib by name.

    Args:
        name (str): Class name, e.g. ``'PPO'``, ``'SAC'`` or ``'QRDQN'``.

    Returns:
        Type[BaseAlgorithm]: The class.

    Raises:
        ValueError: If no package defines it.
    """
    for package in (stable_baselines3, sb3_contrib):
        algorithm = getattr(package, name, None)
        if isinstance(algorithm, type) and issubclass(algorithm, BaseAlgorithm):
            return algorithm
    raise ValueError(f'Unknown algorithm {name!r} (not in stable_baselines3 or sb3_contrib).')


def build_algorithm_kwargs(kwargs: Dict[str, Any], action_space: gym.Space) -> Dict[str, Any]:
    """Convert the values of ``algorithm_kwargs`` that must be Python objects.

    - ``policy_kwargs.activation_fn``: name of a ``torch.nn`` module, e.g. ``"ReLU"``.
    - ``policy_kwargs.optimizer_class``: name of a ``torch.optim`` class, e.g. ``"Adam"``.
    - ``action_noise``: ``{type: NormalActionNoise | OrnsteinUhlenbeckActionNoise,
      sigma: float}``, for ``Box`` action spaces.

    Args:
        kwargs (Dict[str, Any]): ``algorithm_kwargs`` of the configuration.
        action_space (gym.Space): Action space of the agent.

    Returns:
        Dict[str, Any]: Keyword arguments of the algorithm.
    """
    kwargs = copy.deepcopy(kwargs)
    policy_kwargs = kwargs.get('policy_kwargs', {})
    if isinstance(policy_kwargs.get('activation_fn'), str):
        policy_kwargs['activation_fn'] = getattr(torch.nn, policy_kwargs['activation_fn'])
    if isinstance(policy_kwargs.get('optimizer_class'), str):
        policy_kwargs['optimizer_class'] = getattr(torch.optim, policy_kwargs['optimizer_class'])
    if isinstance(kwargs.get('action_noise'), dict):
        spec = kwargs['action_noise']
        size = action_space.shape[0]  # type: ignore
        kwargs['action_noise'] = getattr(sb3_noise, spec['type'])(
            mean=np.zeros(size), sigma=spec['sigma'] * np.ones(size)
        )
    return kwargs


# -------------------------------- Environments -------------------------------- #


def make_environment(
    config: Dict[str, Any], name: str, evaluation: bool = False, show_progress: bool = True
) -> gym.Env:
    """Create the training or evaluation environment of a configuration.

    Args:
        config (Dict[str, Any]): Configuration.
        name (str): Name of the environment (output folder).
        evaluation (bool): Use the weather noise setting of the evaluation. Defaults to False.
        show_progress (bool): Show a progress bar of each episode. Defaults to True.

    Returns:
        gym.Env: Environment (registered environment and, if enabled, random setpoints).
    """
    env_conf = config['environment']
    weather_noise = config['evaluation' if evaluation else 'environment']['weather_noise']
    return make_env(
        env_conf['id'],
        env_name=name,
        runperiod=env_conf['runperiod'],
        weather_noise=weather_noise,
        simulation_steps_per_hour=env_conf['simulation_steps_per_hour'],
        actions_per_hour=env_conf['actions_per_hour'],
        reward=env_conf['reward'],
        reward_kwargs=env_conf['reward_kwargs'],
        random_setpoints=env_conf['random_setpoints'],
        show_progress=show_progress,
    )


def _normalized_box(env: gym.Env) -> gym.Env:
    """Rescale a ``Box`` action space to [-1, 1].

    Args:
        env (gym.Env): Environment with a ``Box`` action space.

    Returns:
        gym.Env: ``RescaleAction`` wrapper of ``env``.
    """
    return RescaleAction(env, np.float32(-1.0), np.float32(1.0))


def action_interfaces(space: gym.Space) -> Dict[str, Optional[Callable[[gym.Env], gym.Env]]]:
    """Action spaces that can be exposed to the agent for an environment action space.

    Args:
        space (gym.Space): Action space of the environment.

    Returns:
        Dict[str, Optional[Callable[[gym.Env], gym.Env]]]: ``{interface: action wrapper}``
        in order of preference (None: the space is used as it is).

    Raises:
        TypeError: If the space is not ``MultiDiscrete`` or ``Box``.
    """
    if isinstance(space, gym.spaces.MultiDiscrete):
        return {
            'multidiscrete': None,
            'discrete': MultiDiscreteToDiscrete,
            'box': MultiDiscreteToBox,
        }
    if isinstance(space, gym.spaces.Box):
        return {'box': _normalized_box}
    raise TypeError(f'Unsupported action space {space}.')


class _SpaceProbe(gym.Env):
    """Environment with given spaces, used to check the spaces supported by an algorithm."""

    def __init__(self, observation_space: gym.Space, action_space: gym.Space):
        """Create the environment.

        Args:
            observation_space (gym.Space): Observation space.
            action_space (gym.Space): Action space.
        """
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, *, seed=None, options=None):
        """Return a random observation.

        Args:
            seed (Optional[int]): Ignored. Defaults to None.
            options (Optional[Dict[str, Any]]): Ignored. Defaults to None.

        Returns:
            Tuple[Any, Dict[str, Any]]: Sample of the observation space and an empty info.
        """
        return self.observation_space.sample(), {}

    def step(self, action):
        """Return a random observation and end the episode.

        Args:
            action (Any): Ignored.

        Returns:
            Tuple[Any, float, bool, bool, Dict[str, Any]]: Sample of the observation space,
            reward 0, terminated True, truncated False and an empty info.
        """
        return self.observation_space.sample(), 0.0, True, False, {}


def make_agent_env(
    env: gym.Env, config: Dict[str, Any], interface: Optional[str] = None
) -> Tuple[gym.Env, Callable[[np.ndarray], np.ndarray], Callable[[Any], Any]]:
    """Wrap an environment with the observation and action spaces of the agent.

    Observation: the variables of ``agent.observation_variables`` (all if null) and, if
    ``agent.datetime_encoding`` is true and the date is observed, the sine/cosine encoding
    of the date. Action: the interface ``agent.action_space``.

    Args:
        env (gym.Env): Environment.
        config (Dict[str, Any]): Configuration.
        interface (Optional[str]): Action interface. Defaults to ``agent.action_space``.

    Returns:
        Tuple[gym.Env, Callable[[np.ndarray], np.ndarray], Callable[[Any], Any]]: Wrapped
        environment, map from observations of ``env`` to observations of the agent, and map
        from actions of the agent to actions of ``env``.
    """
    agent = config['agent']
    agent_env: gym.Env = env
    observation_maps: List[Callable[[np.ndarray], np.ndarray]] = []
    if agent['observation_variables']:
        agent_env = ObservationFilter(agent_env, agent['observation_variables'])
        observation_maps.append(agent_env.observation)  # type: ignore
    variables = agent_env.get_wrapper_attr('observation_variables')
    if agent['datetime_encoding'] and set(DatetimeWrapper.ENCODINGS) & set(variables):
        agent_env = DatetimeWrapper(agent_env)
        observation_maps.append(agent_env.observation)  # type: ignore

    def observation_map(observation: np.ndarray) -> np.ndarray:
        """Map an observation of ``env`` to an observation of the agent.

        Args:
            observation (np.ndarray): Observation of ``env``.

        Returns:
            np.ndarray: Observation of the agent.
        """
        for transform in observation_maps:
            observation = transform(observation)
        return observation

    action_map: Callable[[Any], Any] = np.asarray
    wrapper = action_interfaces(env.action_space)[interface or agent['action_space']]
    if wrapper is not None:
        agent_env = wrapper(agent_env)
        action_map = agent_env.action  # type: ignore
    return agent_env, observation_map, action_map


def resolve_action_interface(config: Dict[str, Any], env: gym.Env) -> str:
    """Select the action space exposed to the agent.

    With ``agent.action_space = "auto"``, the first interface of :func:`action_interfaces`
    supported by the algorithm is selected.

    Args:
        config (Dict[str, Any]): Configuration.
        env (gym.Env): Environment.

    Returns:
        str: Interface name.

    Raises:
        ValueError: If the requested interface is not available for the environment or the
            algorithm supports none of the candidates.
    """
    algorithm = get_algorithm(config['algorithm'])
    available = action_interfaces(env.action_space)
    requested = config['agent']['action_space']
    if requested != 'auto' and requested not in available:
        raise ValueError(
            f'Action space {requested!r} is not available for {env.action_space}; '
            f'use one of {["auto", *available]}.'
        )
    candidates = list(available) if requested == 'auto' else [requested]
    for interface in candidates:
        agent_env, _, _ = make_agent_env(env, config, interface)
        try:
            algorithm(
                config['policy'],
                _SpaceProbe(agent_env.observation_space, agent_env.action_space),
                device='cpu',
                _init_setup_model=False,
            )
            return interface
        except AssertionError:  # unsupported action space
            continue
    raise ValueError(
        f'{config["algorithm"]} does not support the action spaces {candidates} '
        f'of {env.action_space}.'
    )


def make_training_env(config: Dict[str, Any], name: str) -> VecEnv:
    """Create the vectorised training environment.

    ``training.n_envs`` environments, each wrapped with the spaces of the agent
    (:func:`make_agent_env`) and ``Monitor``. One environment runs in this process
    (``DummyVecEnv``); several run in parallel, one per subprocess (``SubprocVecEnv``), named
    ``<name>-0``, ``<name>-1``... and without progress bars.

    Args:
        config (Dict[str, Any]): Configuration, with the action interface resolved.
        name (str): Name of the environment (output folder).

    Returns:
        VecEnv: Training environment.
    """
    n_envs = config['training']['n_envs']

    def factory(index: int) -> Callable[[], gym.Env]:
        """Function that creates one training environment.

        Args:
            index (int): Index of the environment.

        Returns:
            Callable[[], gym.Env]: Function without arguments that creates it.
        """
        env_name = name if n_envs == 1 else f'{name}-{index}'

        def make() -> gym.Env:
            """Create the environment.

            Returns:
                gym.Env: Environment with the spaces of the agent, wrapped with Monitor.
            """
            env = make_environment(config, env_name, show_progress=n_envs == 1)
            return Monitor(make_agent_env(env, config)[0])

        return make

    factories = [factory(i) for i in range(n_envs)]
    return DummyVecEnv(factories) if n_envs == 1 else SubprocVecEnv(factories)


class AgentPolicy:
    """Policy of a trained agent, as a function observation -> action of the environment.

    It can be evaluated with :func:`sinergym_lite.utils.evaluation.run_episode` and
    :func:`sinergym_lite.utils.evaluation.evaluate_policy`.
    """

    def __init__(
        self,
        model: BaseAlgorithm,
        observation_map: Callable[[np.ndarray], np.ndarray],
        action_map: Callable[[Any], Any],
        vecnormalize: Optional[VecNormalize] = None,
        deterministic: bool = True,
    ):
        """Create the policy.

        Args:
            model (BaseAlgorithm): Trained agent.
            observation_map (Callable[[np.ndarray], np.ndarray]): Observation of the
                environment -> observation of the agent.
            action_map (Callable[[Any], Any]): Action of the agent -> action of the
                environment.
            vecnormalize (Optional[VecNormalize]): Observation normalisation of the agent.
                Defaults to None (no normalisation).
            deterministic (bool): Use the deterministic action. Defaults to True.
        """
        self.model = model
        self.observation_map = observation_map
        self.action_map = action_map
        self.vecnormalize = vecnormalize
        self.deterministic = deterministic
        self.reset()

    def reset(self) -> None:
        """Reset the hidden state of recurrent policies (start of an episode)."""
        self.state: Optional[Tuple[np.ndarray, ...]] = None
        self.episode_start = np.ones((1,), dtype=bool)

    def __call__(self, observation: np.ndarray) -> Any:
        """Select the action of the agent for an observation.

        Args:
            observation (np.ndarray): Observation of the environment.

        Returns:
            Any: Action of the environment.
        """
        obs = self.observation_map(observation)
        if self.vecnormalize is not None and self.vecnormalize.norm_obs:
            obs = self.vecnormalize.normalize_obs(obs)
        action, self.state = self.model.predict(
            obs, state=self.state, episode_start=self.episode_start,
            deterministic=self.deterministic,
        )
        self.episode_start = np.zeros((1,), dtype=bool)
        return self.action_map(action)


def evaluation_seeds(config: Dict[str, Any]) -> List[int]:
    """Seeds of the evaluation episodes.

    Args:
        config (Dict[str, Any]): Configuration.

    Returns:
        List[int]: ``evaluation.seed + i`` for ``i`` in ``range(evaluation.episodes)``.
    """
    evaluation = config['evaluation']
    return [evaluation['seed'] + i for i in range(evaluation['episodes'])]


# --------------------------------- Training --------------------------------- #

Evaluation = Tuple[List[pd.DataFrame], Dict[str, Any], pd.DataFrame]


# Function called after each periodic evaluation with the completed training episodes and
# the mean metrics; the training stops if it returns False
EvaluationHook = Callable[[int, Dict[str, Any]], bool]


class PeriodicEvaluation(BaseCallback):
    """Evaluate the agent every ``every`` training episodes and save the best one."""

    def __init__(
        self,
        every: int,
        evaluate: Callable[[], Evaluation],
        run_dir: str,
        total_episodes: int,
        on_evaluation: Optional[EvaluationHook] = None,
    ):
        """Create the callback.

        Args:
            every (int): Training episodes between evaluations (0: no periodic evaluation).
            evaluate (Callable[[], Evaluation]): Evaluates the current agent and returns
                the data of each episode, the mean metrics and the per-episode metrics
                (see :func:`sinergym_lite.utils.evaluation.evaluate_policy`).
            run_dir (str): Folder of the run.
            total_episodes (int): Training episodes, used to estimate the remaining time.
            on_evaluation (Optional[EvaluationHook]): Called after each periodic evaluation
                with the completed training episodes and the mean metrics; the training
                stops if it returns False. Defaults to None.
        """
        super().__init__()
        self.every = every
        self.evaluate_agent = evaluate
        self.run_dir = run_dir
        self.total_episodes = total_episodes
        self.on_evaluation = on_evaluation
        self.stopped = False
        self.episodes = 0
        self.start = time.time()
        self.rows: List[Dict[str, Any]] = []
        self.best: Optional[Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]] = None

    def _on_training_start(self) -> None:
        """Start the clock of the remaining time estimate."""
        self.start = time.time()

    def _on_step(self) -> bool:
        """Log each completed training episode and evaluate every ``every`` episodes.

        With several training environments, episodes end at the same steps; the agent is
        evaluated when the number of completed episodes reaches a multiple of ``every``.

        Returns:
            bool: False if ``on_evaluation`` stops the training, True otherwise.
        """
        # Completed training episodes, reported by the Monitor wrapper of each environment
        returns = [info['episode']['r'] for info in self.locals.get('infos', [])
                   if 'episode' in info]
        if not returns:
            return True
        previous = self.episodes
        for episode_return in returns:
            self.episodes += 1
            elapsed = time.time() - self.start
            remaining = elapsed / self.episodes * (self.total_episodes - self.episodes)
            logger.info(
                f'Episode {self.episodes}/{self.total_episodes}: '
                f'return {style(f"{episode_return:.1f}", "bold")}'
                + style(f' ({_duration(elapsed)} elapsed, {_duration(remaining)} left)', 'dim')
            )
        if self.every and self.episodes // self.every > previous // self.every:
            summary = self.evaluate()
            if self.on_evaluation is not None and not self.on_evaluation(self.episodes, summary):
                self.stopped = True
                logger.info(f'Training stopped after {_count(self.episodes, "episode")}.')
                return False
        return True

    def evaluate(self) -> Dict[str, Any]:
        """Run one evaluation, log it and save the agent if it is the best one so far.

        Returns:
            Dict[str, Any]: Mean metrics of the evaluation.
        """
        datas, summary, table = self.evaluate_agent()
        summary = {
            'training_episodes': self.episodes,
            'training_timesteps': self.num_timesteps,
            **summary,
        }
        self.rows.append({k: v for k, v in summary.items() if k != 'seeds'})
        pd.DataFrame(self.rows).to_csv(os.path.join(self.run_dir, 'evaluations.csv'), index=False)
        for key in LOGGED_METRICS:
            self.logger.record(f'eval/{key}', summary[key])

        best = self.best is None or summary['reward'] > self.best[1]['reward']
        if best:
            self.best = (datas[0], summary, table)
            self.model.save(os.path.join(self.run_dir, 'best_model.zip'))
            vecnormalize = self.model.get_vec_normalize_env()
            if vecnormalize is not None:
                vecnormalize.save(os.path.join(self.run_dir, 'best_vecnormalize.pkl'))
        log_episode(
            f'Evaluation after {_count(self.episodes, "training episode")}', summary,
            note=style(' ✔ best agent saved', 'green', 'bold') if best else '',
        )
        return summary


class ConsoleOutputFormat(KVWriter):
    """stable-baselines3 log writer to the console.

    Writes one coloured line per group of keys (``rollout``, ``time``, ``train``...).
    """

    def write(
        self,
        key_values: Dict[str, Any],
        key_excluded: Dict[str, Tuple[str, ...]],
        step: int = 0,
    ) -> None:
        """Write the numeric and text values of a log dump.

        Args:
            key_values (Dict[str, Any]): Logged values, keyed by ``group/name``.
            key_excluded (Dict[str, Tuple[str, ...]]): Output formats excluded for each key;
                keys excluded from ``stdout`` are not written.
            step (int): Timestep of the dump. Defaults to 0.
        """
        groups: Dict[str, List[Tuple[str, str]]] = {}
        for key, value in sorted(key_values.items()):
            excluded = key_excluded.get(key)
            if excluded is not None and 'stdout' in excluded:
                continue
            if isinstance(value, (float, np.floating)):
                text = f'{value:.4g}'
            elif isinstance(value, (int, np.integer, str)):
                text = str(value)
            else:  # videos, figures, images and hyperparameters
                continue
            group, _, name = key.rpartition('/')
            groups.setdefault(group or 'other', []).append((name, text))
        if not groups:
            return
        console(style(f'  ── stable-baselines3, step {step} ', 'dim'))
        width = max(len(group) for group in groups)
        for group, items in groups.items():
            lines, line, length = [], [], 0
            for name, text in items:
                if line and length + len(name) + len(text) + 4 > 84:
                    lines.append(line)
                    line, length = [], 0
                line.append(f'{style(name, "dim")} {style(text, "bold")}')
                length += len(name) + len(text) + 4
            lines.append(line)
            for i, line in enumerate(lines):
                label = group.ljust(width) if i == 0 else ' ' * width
                console(f'  {style(label, "bright_magenta")}  ' + '   '.join(line))

    def close(self) -> None:
        """Close the writer (nothing to release)."""


def _count(n: int, noun: str) -> str:
    """Count followed by a noun, in plural if needed.

    Args:
        n (int): Count.
        noun (str): Singular noun.

    Returns:
        str: e.g. ``'1 training episode'`` or ``'5 training episodes'``.
    """
    return f'{n} {noun}' if n == 1 else f'{n} {noun}s'


def _duration(seconds: float) -> str:
    """Text of a duration.

    Args:
        seconds (float): Duration [s].

    Returns:
        str: e.g. ``'45 s'``, ``'12.5 min'`` or ``'3.2 h'``.
    """
    if seconds < 60:
        return f'{seconds:.0f} s'
    if seconds < 3600:
        return f'{seconds / 60:.1f} min'
    return f'{seconds / 3600:.1f} h'


def new_run_dir(name: str) -> str:
    """Create the folder of a new run, adding a numeric suffix if ``name`` is in use.

    Args:
        name (str): Run name.

    Returns:
        str: Path of the created folder.
    """
    run_dir, n = os.path.join(RESULTS_DIR, name), 1
    while os.path.exists(run_dir):
        n += 1
        run_dir = os.path.join(RESULTS_DIR, f'{name}-{n}')
    os.makedirs(run_dir)
    return run_dir


def train(
    config: Dict[str, Any],
    run_dir: Optional[str] = None,
    on_evaluation: Optional[EvaluationHook] = None,
    show_results: bool = True,
) -> Dict[str, Any]:
    """Train an agent, evaluate it periodically and save the results.

    Args:
        config (Dict[str, Any]): Configuration (see :func:`load_config`).
        run_dir (Optional[str]): Folder of the run. Defaults to a new folder
            ``RESULTS_DIR/<name>`` (see :func:`new_run_dir`), whose name is also used for
            the environments; with a given folder, ``name`` is used.
        on_evaluation (Optional[EvaluationHook]): Called after each periodic evaluation
            with the completed training episodes and the mean metrics; the training stops
            if it returns False. Defaults to None.
        show_results (bool): Print the metrics of the best agent and the plot commands at
            the end. Defaults to True.

    Returns:
        Dict[str, Any]: Mean metrics of the evaluation of the best agent, with
        ``training_episodes`` and ``training_timesteps``.
    """
    if run_dir is None:
        run_dir = new_run_dir(config['name'])
        name = os.path.basename(run_dir)
    else:
        os.makedirs(run_dir, exist_ok=True)
        name = config['name']
    agent, training, evaluation = config['agent'], config['training'], config['evaluation']
    algorithm = get_algorithm(config['algorithm'])
    seeds = evaluation_seeds(config)
    print_header(f'Training {config["algorithm"]} · {name}', {
        'environment': config['environment']['id'],
        'run period': describe_runperiod(config['environment']['runperiod']),
        'training': f'{training["episodes"]} episodes, seed {training["seed"]}'
                    + (f', {training["n_envs"]} environments in parallel'
                       if training['n_envs'] > 1 else ''),
        'evaluation': (f'every {_count(evaluation["every"], "training episode")}'
                       if evaluation['every'] else 'at the end of the training')
                      + f', {describe_seeds(seeds)}',
        'results': run_dir,
    })

    # The evaluation environment has the spaces of the training environments
    eval_env = make_environment(config, f'{name}-eval', evaluation=True)
    venv: Optional[VecEnv] = None
    try:
        agent['action_space'] = resolve_action_interface(config, eval_env)
        with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
            yaml.safe_dump(config, f, sort_keys=False, default_flow_style=None)
        _, observation_map, action_map = make_agent_env(eval_env, config)

        venv = make_training_env(config, f'{name}-train')
        if agent['normalize_observation'] or agent['normalize_reward']:
            venv = VecNormalize(
                venv,
                norm_obs=agent['normalize_observation'],
                norm_reward=agent['normalize_reward'],
                gamma=config['algorithm_kwargs'].get('gamma', 0.99),
            )

        model = algorithm(
            config['policy'],
            venv,
            seed=training['seed'],
            device=training['device'],
            verbose=1,
            **build_algorithm_kwargs(config['algorithm_kwargs'], venv.action_space),
        )
        model.set_logger(
            Logger(run_dir, [ConsoleOutputFormat(),
                             CSVOutputFormat(os.path.join(run_dir, 'progress.csv'))])
        )

        def evaluate_agent() -> Evaluation:
            """Evaluate the current agent on the evaluation seeds.

            Returns:
                Evaluation: Data of each episode, mean metrics and per-episode metrics.
            """
            policy = AgentPolicy(model, observation_map, action_map,
                                 model.get_vec_normalize_env(), evaluation['deterministic'])
            return evaluate_policy(eval_env, policy, seeds)

        callback = PeriodicEvaluation(evaluation['every'], evaluate_agent, run_dir,
                                      training['episodes'], on_evaluation)
        # Steps of all the training environments
        total_timesteps = (training['episodes']
                           * eval_env.get_wrapper_attr('timestep_per_episode'))
        logger.info(
            f'Agent action space: {agent["action_space"]} {venv.action_space}; '
            f'{training["episodes"]} episodes = {total_timesteps} steps'
            + (f' ({training["n_envs"]} environments)' if training['n_envs'] > 1 else '')
            + '.'
        )

        start = time.time()
        model.learn(total_timesteps=total_timesteps, callback=callback)
        logger.info(f'Training finished in {_duration(time.time() - start)}.')

        model.save(os.path.join(run_dir, 'model.zip'))
        if isinstance(venv, VecNormalize):
            venv.save(os.path.join(run_dir, 'vecnormalize.pkl'))
        if not callback.stopped and (
            not callback.rows or callback.rows[-1]['training_timesteps'] != model.num_timesteps
        ):
            callback.evaluate()  # evaluation of the final agent
        model.logger.dump(model.num_timesteps)
    finally:
        eval_env.close()
        if venv is not None:
            venv.close()

    assert callback.best is not None
    data, summary, table = callback.best
    save_run(run_dir, data, {'algorithm': config['algorithm'], 'model': 'best', **summary}, table)
    if show_results:
        print_results([{'name': name, **summary}], run_dir)
    return summary


# -------------------------------- Evaluation -------------------------------- #


def evaluate(run_dir: str, model_name: str) -> None:
    """Evaluate a saved agent and save the results.

    Args:
        run_dir (str): Folder of a training run.
        model_name (str): ``'best'`` or ``'final'``.
    """
    config = load_config(os.path.join(run_dir, 'config.yaml'))
    name = os.path.basename(os.path.normpath(run_dir))
    prefix = 'best_' if model_name == 'best' else ''
    seeds = evaluation_seeds(config)
    print_header(f'Evaluation of {config["algorithm"]} · {name}', {
        'agent': os.path.join(run_dir, f'{prefix}model.zip'),
        'environment': config['environment']['id'],
        'run period': describe_runperiod(config['environment']['runperiod']),
        'episodes': describe_seeds(seeds),
        'weather noise': 'on' if config['evaluation']['weather_noise'] else 'off',
    })

    env = make_environment(config, f'{name}-eval', evaluation=True)
    agent_env, observation_map, action_map = make_agent_env(env, config)
    vecnormalize = None
    vecnormalize_path = os.path.join(run_dir, f'{prefix}vecnormalize.pkl')
    if os.path.exists(vecnormalize_path):
        vecnormalize = VecNormalize.load(vecnormalize_path, DummyVecEnv([lambda: agent_env]))
        vecnormalize.training = False
    model = get_algorithm(config['algorithm']).load(
        os.path.join(run_dir, f'{prefix}model.zip'), device=config['training']['device']
    )

    policy = AgentPolicy(model, observation_map, action_map, vecnormalize,
                         config['evaluation']['deterministic'])
    datas, summary, table = evaluate_policy(env, policy, seeds)
    env.close()
    save_run(run_dir, datas[0], {'algorithm': config['algorithm'], 'model': model_name, **summary},
             table)
    print_results([{'name': name, **summary}], run_dir)


def main() -> None:
    """Read the command-line arguments and train an agent or evaluate a saved one."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--config', default=DEFAULT_CONFIG, help='YAML configuration file')
    parser.add_argument('--evaluate', metavar='RUN_DIR', help='evaluate a saved agent')
    parser.add_argument('--model', choices=['best', 'final'], default='best',
                        help='agent evaluated with --evaluate (default: best)')
    args = parser.parse_args()

    if args.evaluate:
        evaluate(args.evaluate, args.model)
    else:
        train(load_config(args.config))


if __name__ == '__main__':
    main()
