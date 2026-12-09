"""Train and evaluate a stable-baselines3 or sb3-contrib agent.

The algorithm, its hyperparameters, the environments and the training settings are read
from a YAML file (see ``scripts/config_rl.yaml`` and the README).

Usage:
    uv run python scripts/rl.py [--config scripts/config_rl.yaml]
    uv run python scripts/rl.py --evaluate out/results/<name> [--model best|final]

Training writes in ``out/results/<name>/``:
    config.yaml                             configuration of the run
    model.zip, vecnormalize.pkl             agent at the end of the training
    best_model.zip, best_vecnormalize.pkl   agent with the highest evaluation reward
    progress.csv                            training log of stable-baselines3
    evaluations.csv                         metrics of each evaluation
    episode.csv, summary.json               evaluation episode of the best agent

``--evaluate`` runs one evaluation episode with a saved agent and rewrites
``episode.csv`` and ``summary.json``.

The agent observes the environment with the date variables encoded as sine/cosine
(``DatetimeWrapper``), normalised with running statistics (``VecNormalize``) if enabled.
The ``MultiDiscrete`` action space of the environment is used directly or exposed as
``Discrete`` or ``Box``, depending on what the algorithm supports. Evaluations use the
deterministic policy.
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
from stable_baselines3.common import noise as sb3_noise
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import sinergym  # noqa: F401
from sinergym.utils.evaluation import (
    RESULTS_DIR,
    make_env,
    print_summaries,
    run_episode,
    save_run,
    summarize,
)
from sinergym.utils.wrappers import DatetimeWrapper, MultiDiscreteToBox, MultiDiscreteToDiscrete

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_rl.yaml')

# Action space exposed to the agent -> wrapper over the MultiDiscrete space
ACTION_INTERFACES: Dict[str, Optional[Type[gym.ActionWrapper]]] = {
    'multidiscrete': None,
    'discrete': MultiDiscreteToDiscrete,
    'box': MultiDiscreteToBox,
}

# Metrics of the evaluations written to the training log
LOGGED_METRICS = ('reward', 'hvac_electricity_kWh', 'violation_Kh', 'comfort_%_per_zone')


# ------------------------------- Configuration ------------------------------- #


def load_config(path: str) -> Dict[str, Any]:
    """Read a configuration file and fill in the default values.

    Args:
        path (str): YAML configuration file.

    Returns:
        Dict[str, Any]: Configuration.
    """
    with open(path) as f:
        config = yaml.safe_load(f)
    config.setdefault('name', config['algorithm'].lower())
    config.setdefault('policy', 'MlpPolicy')
    config.setdefault('algorithm_kwargs', {})
    config.setdefault('action_space', 'auto')
    environment = config.setdefault('environment', {})
    environment.setdefault('train_id', 'Eplus-hp_hf_heating_residential-stockholm-discrete-v1')
    environment.setdefault('eval_id', environment['train_id'])
    environment.setdefault('runperiod', None)
    training = config.setdefault('training', {})
    training.setdefault('episodes', 30)
    training.setdefault('eval_every', 5)
    training.setdefault('seed', 0)
    training.setdefault('device', 'cpu')
    training.setdefault('normalize_observation', True)
    training.setdefault('normalize_reward', True)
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


class _SpaceProbe(gym.Env):
    """Environment with given spaces, used to check the spaces supported by an algorithm."""

    def __init__(self, observation_space: gym.Space, action_space: gym.Space):
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, *, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, True, False, {}


def resolve_action_interface(config: Dict[str, Any], env: gym.Env) -> str:
    """Select the action space exposed to the agent.

    With ``action_space = "auto"``, the first of ``multidiscrete``, ``discrete`` and
    ``box`` supported by the algorithm is selected.

    Args:
        config (Dict[str, Any]): Configuration.
        env (gym.Env): Environment with a ``MultiDiscrete`` action space.

    Returns:
        str: Key of ``ACTION_INTERFACES``.

    Raises:
        ValueError: If the algorithm supports none of the requested spaces.
    """
    algorithm = get_algorithm(config['algorithm'])
    requested = config['action_space']
    candidates = list(ACTION_INTERFACES) if requested == 'auto' else [requested]
    observation_space = DatetimeWrapper(env).observation_space
    for interface in candidates:
        wrapper = ACTION_INTERFACES[interface]
        action_space = wrapper(env).action_space if wrapper else env.action_space
        try:
            algorithm(
                config['policy'],
                _SpaceProbe(observation_space, action_space),
                device='cpu',
                _init_setup_model=False,
            )
            return interface
        except AssertionError:  # unsupported action space
            continue
    raise ValueError(f'{config["algorithm"]} does not support the action spaces {candidates}.')


def make_agent_env(
    env: gym.Env, interface: str
) -> Tuple[gym.Env, Callable[[np.ndarray], np.ndarray], Callable[[Any], np.ndarray]]:
    """Wrap an environment with the observation and action spaces of the agent.

    Args:
        env (gym.Env): Registered environment (``MultiDiscrete`` action space).
        interface (str): Key of ``ACTION_INTERFACES``.

    Returns:
        Tuple: Wrapped environment, map from observations of ``env`` to observations of
        the agent, and map from actions of the agent to actions of ``env``.
    """
    agent_env: gym.Env = DatetimeWrapper(env)
    observation_map = agent_env.observation  # type: ignore
    action_map: Callable[[Any], np.ndarray] = np.asarray
    wrapper = ACTION_INTERFACES[interface]
    if wrapper is not None:
        agent_env = wrapper(agent_env)
        action_map = agent_env.action  # type: ignore
    return agent_env, observation_map, action_map


class AgentPolicy:
    """Deterministic policy of a trained agent, as a function observation -> action of the
    registered environment (see :func:`sinergym.utils.evaluation.run_episode`)."""

    def __init__(
        self,
        model: BaseAlgorithm,
        observation_map: Callable[[np.ndarray], np.ndarray],
        action_map: Callable[[Any], np.ndarray],
        vecnormalize: Optional[VecNormalize] = None,
    ):
        """
        Args:
            model (BaseAlgorithm): Trained agent.
            observation_map (Callable): Observation of the environment -> of the agent.
            action_map (Callable): Action of the agent -> of the environment.
            vecnormalize (Optional[VecNormalize]): Observation normalisation of the agent.
        """
        self.model = model
        self.observation_map = observation_map
        self.action_map = action_map
        self.vecnormalize = vecnormalize
        # Hidden state of recurrent policies
        self.state: Optional[Tuple[np.ndarray, ...]] = None
        self.episode_start = np.ones((1,), dtype=bool)

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        obs = self.observation_map(observation)
        if self.vecnormalize is not None and self.vecnormalize.norm_obs:
            obs = self.vecnormalize.normalize_obs(obs)
        action, self.state = self.model.predict(
            obs, state=self.state, episode_start=self.episode_start, deterministic=True
        )
        self.episode_start = np.zeros((1,), dtype=bool)
        return self.action_map(action)


# --------------------------------- Training --------------------------------- #


class PeriodicEvaluation(BaseCallback):
    """Evaluate the agent every ``every`` training episodes and save the best one."""

    def __init__(self, every: int, evaluate: Callable[[], pd.DataFrame], run_dir: str):
        """
        Args:
            every (int): Training episodes between evaluations (0: no periodic evaluation).
            evaluate (Callable[[], pd.DataFrame]): Runs one evaluation episode of the
                current agent and returns its data.
            run_dir (str): Folder of the run.
        """
        super().__init__()
        self.every = every
        self.evaluate_agent = evaluate
        self.run_dir = run_dir
        self.episodes = 0
        self.rows: List[Dict[str, Any]] = []
        self.best: Optional[Tuple[pd.DataFrame, Dict[str, Any]]] = None

    def _on_step(self) -> bool:
        # Completed training episodes, counted by the Monitor wrapper
        episodes = len(self.training_env.get_attr('episode_returns')[0])
        if episodes > self.episodes:
            self.episodes = episodes
            if self.every and episodes % self.every == 0:
                self.evaluate()
        return True

    def evaluate(self) -> Dict[str, Any]:
        """Run one evaluation, log it and save the agent if it is the best one so far.

        Returns:
            Dict[str, Any]: Metrics of the evaluation.
        """
        data = self.evaluate_agent()
        summary = {
            'training_episodes': self.episodes,
            'training_timesteps': self.num_timesteps,
            **summarize(data),
        }
        self.rows.append(summary)
        pd.DataFrame(self.rows).to_csv(os.path.join(self.run_dir, 'evaluations.csv'), index=False)
        for key in LOGGED_METRICS:
            self.logger.record(f'eval/{key}', summary[key])

        if self.best is None or summary['reward'] > self.best[1]['reward']:
            self.best = (data, summary)
            self.model.save(os.path.join(self.run_dir, 'best_model.zip'))
            vecnormalize = self.model.get_vec_normalize_env()
            if vecnormalize is not None:
                vecnormalize.save(os.path.join(self.run_dir, 'best_vecnormalize.pkl'))
        print(
            f'Evaluation after {self.episodes} episodes: reward {summary["reward"]}, '
            f'HVAC electricity {summary["hvac_electricity_kWh"]} kWh, '
            f'comfort {summary["comfort_%_per_zone"]} % (best reward {self.best[1]["reward"]})'
        )
        return summary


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


def train(config: Dict[str, Any]) -> None:
    """Train an agent, evaluate it periodically and save the results.

    Args:
        config (Dict[str, Any]): Configuration (see :func:`load_config`).
    """
    run_dir = new_run_dir(config['name'])
    name = os.path.basename(run_dir)
    environment, training = config['environment'], config['training']
    algorithm = get_algorithm(config['algorithm'])

    env = make_env(environment['train_id'], f'{name}-train', environment['runperiod'])
    config['action_space'] = resolve_action_interface(config, env)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=None)

    agent_env, _, _ = make_agent_env(env, config['action_space'])
    venv = DummyVecEnv([lambda: Monitor(agent_env)])
    if training['normalize_observation'] or training['normalize_reward']:
        venv = VecNormalize(
            venv,
            norm_obs=training['normalize_observation'],
            norm_reward=training['normalize_reward'],
            gamma=config['algorithm_kwargs'].get('gamma', 0.99),
        )

    model = algorithm(
        config['policy'],
        venv,
        seed=training['seed'],
        device=training['device'],
        verbose=1,
        **build_algorithm_kwargs(config['algorithm_kwargs'], agent_env.action_space),
    )
    model.set_logger(configure(run_dir, ['stdout', 'csv']))

    eval_env = make_env(environment['eval_id'], f'{name}-eval', environment['runperiod'])
    _, observation_map, action_map = make_agent_env(eval_env, config['action_space'])

    def evaluate_agent() -> pd.DataFrame:
        policy = AgentPolicy(model, observation_map, action_map, model.get_vec_normalize_env())
        return run_episode(eval_env, policy)

    callback = PeriodicEvaluation(training['eval_every'], evaluate_agent, run_dir)
    total_timesteps = training['episodes'] * env.get_wrapper_attr('timestep_per_episode')
    print(f'Training {config["algorithm"]} ({config["action_space"]} actions) for '
          f'{training["episodes"]} episodes = {total_timesteps} steps. Results: {run_dir}')

    start = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    print(f'Training finished in {(time.time() - start) / 60:.1f} min.')

    model.save(os.path.join(run_dir, 'model.zip'))
    if isinstance(venv, VecNormalize):
        venv.save(os.path.join(run_dir, 'vecnormalize.pkl'))
    if not callback.rows or callback.rows[-1]['training_timesteps'] != model.num_timesteps:
        callback.evaluate()  # evaluation of the final agent
    model.logger.dump(model.num_timesteps)
    eval_env.close()
    venv.close()

    assert callback.best is not None
    data, summary = callback.best
    save_run(run_dir, data, {'algorithm': config['algorithm'], 'model': 'best', **summary})
    print_summaries([{'name': name, **summary}])
    print(f'Results saved in {run_dir}')


# -------------------------------- Evaluation -------------------------------- #


def evaluate(run_dir: str, model_name: str) -> None:
    """Run one evaluation episode with a saved agent and save its results.

    Args:
        run_dir (str): Folder of a training run.
        model_name (str): ``'best'`` or ``'final'``.
    """
    config = load_config(os.path.join(run_dir, 'config.yaml'))
    name = os.path.basename(os.path.normpath(run_dir))
    prefix = 'best_' if model_name == 'best' else ''
    environment = config['environment']

    env = make_env(environment['eval_id'], f'{name}-eval', environment['runperiod'])
    agent_env, observation_map, action_map = make_agent_env(env, config['action_space'])
    vecnormalize = None
    vecnormalize_path = os.path.join(run_dir, f'{prefix}vecnormalize.pkl')
    if os.path.exists(vecnormalize_path):
        vecnormalize = VecNormalize.load(vecnormalize_path, DummyVecEnv([lambda: agent_env]))
        vecnormalize.training = False
    model = get_algorithm(config['algorithm']).load(
        os.path.join(run_dir, f'{prefix}model.zip'), device=config['training']['device']
    )

    data = run_episode(env, AgentPolicy(model, observation_map, action_map, vecnormalize))
    env.close()
    summary = summarize(data)
    save_run(run_dir, data, {'algorithm': config['algorithm'], 'model': model_name, **summary})
    print_summaries([{'name': name, **summary}])
    print(f'Results saved in {run_dir}')


def main() -> None:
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
