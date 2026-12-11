"""End-to-end tests of the scripts: RL training and evaluation, baseline and figures."""

import json
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest
import yaml

pytest.importorskip('stable_baselines3')
pytest.importorskip('sb3_contrib')
optuna = pytest.importorskip('optuna')
matplotlib.use('Agg')

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
EXAMPLES = Path(__file__).resolve().parents[1] / 'docs' / 'examples'
sys.path.insert(0, str(SCRIPTS))

import plot_control  # noqa: E402
import plot_stats  # noqa: E402
import rl  # noqa: E402
import rl_tuning  # noqa: E402

from sinergym_lite.utils import evaluation  # noqa: E402
from sinergym_lite.utils.controllers import RadiantRBC  # noqa: E402

RUNPERIOD = [10, 1, 2023, 10, 1, 2023]  # one day
VARIANT_ID = 'Eplus-hp_hf_heating_residential-stockholm-{}-v1'


def short_config(**changes):
    """Configuration of scripts/config_rl.yaml for one-day episodes."""
    config = rl.load_config(str(SCRIPTS / 'config_rl.yaml'))
    config['algorithm_kwargs'] = {'n_steps': 48, 'batch_size': 48, 'n_epochs': 1}
    config['environment']['runperiod'] = RUNPERIOD
    for section, values in changes.items():
        if isinstance(values, dict):
            config[section].update(values)
        else:
            config[section] = values
    return config


def test_load_config(tmp_path):
    """Defaults of the configuration, default run name and rejection of unknown keys."""
    config = rl.load_config(str(SCRIPTS / 'config_rl.yaml'))
    assert config['evaluation'] == {'every': 5, 'episodes': 3, 'seed': 1000,
                                    'weather_noise': True, 'deterministic': True}
    path = tmp_path / 'config.yaml'
    path.write_text('algorithm: SAC\n')
    config = rl.load_config(str(path))
    assert config['name'] == 'sac' and config == {**rl.DEFAULTS, 'name': 'sac', 'algorithm': 'SAC'}
    path.write_text('algorithm: SAC\nevaluation:\n  episode: 2\n')
    with pytest.raises(ValueError, match='evaluation.episode'):
        rl.load_config(str(path))
    path.write_text('algorithm: SAC\ntraining:\n  episodes: 3\n  n_envs: 2\n')
    with pytest.raises(ValueError, match='multiple of training.n_envs'):
        rl.load_config(str(path))
    path.write_text('algorithm: SAC\ntraining:\n  n_envs: 0\n')
    with pytest.raises(ValueError, match='positive integer'):
        rl.load_config(str(path))


def test_action_interfaces():
    """Action interface selected for each environment and algorithm, and unsupported pairs."""
    expected = {
        ('discrete', 'PPO'): 'multidiscrete',
        ('discrete', 'DQN'): 'discrete',
        ('discrete', 'SAC'): 'box',
        ('continuous', 'PPO'): 'box',
        ('continuous', 'TD3'): 'box',
    }
    for (variant, algorithm), interface in expected.items():
        config = short_config(algorithm=algorithm)
        env = gym.make(VARIANT_ID.format(variant))
        assert rl.resolve_action_interface(config, env) == interface, (variant, algorithm)
        agent_env, _, action_map = rl.make_agent_env(env, {**config, 'agent': {
            **config['agent'], 'action_space': interface}})
        if interface == 'box':
            assert agent_env.action_space == gym.spaces.Box(-1, 1, (6,))
            assert env.action_space.contains(action_map(agent_env.action_space.sample()))
        env.close()
    config = short_config(algorithm='DQN')
    with pytest.raises(ValueError):
        rl.resolve_action_interface(config, gym.make(VARIANT_ID.format('continuous')))


@pytest.mark.parametrize('path', sorted(EXAMPLES.glob('*.yaml')), ids=lambda p: p.stem)
def test_example_configs(path):
    """The example configurations have known keys, observation variables of the environment,
    an action interface supported by the algorithm and valid algorithm arguments."""
    config = rl.load_config(str(path))
    env = rl.make_environment(config, config['name'])
    try:
        interface = rl.resolve_action_interface(config, env)
        agent_env, _, _ = rl.make_agent_env(env, config, interface)
        kwargs = rl.build_algorithm_kwargs(config['algorithm_kwargs'], agent_env.action_space)
        rl.get_algorithm(config['algorithm'])(config['policy'], agent_env, device='cpu',
                                              _init_setup_model=False, **kwargs)
    finally:
        env.close()


def test_train_evaluate_and_plot(tmp_path, monkeypatch):
    """rl.py training and evaluation files with both action interfaces, and the figures."""
    results = tmp_path / 'out' / 'results'
    monkeypatch.setattr(rl, 'RESULTS_DIR', str(results))

    # Baseline over the same period and seeds
    env = evaluation.make_env(env_name='rbc', runperiod=RUNPERIOD)
    datas, summary, table = evaluation.evaluate_policy(env, RadiantRBC(env), [1000, 1001])
    env.close()
    evaluation.save_run(str(results / 'rbc'), datas[0], summary, table)

    # Training: 2 episodes with random setpoints and some observation variables, one
    # evaluation of 2 episodes after each
    config = short_config(
        name='agent',
        environment={'random_setpoints': True},
        agent={'observation_variables': [
            'month', 'hour', 'outdoor_temperature', 'living_air_temperature',
            'living_air_temperature_setpoint', 'hvac_electricity_demand_rate']},
        training={'episodes': 2},
        evaluation={'every': 1, 'episodes': 2},
    )
    rl.train(config)

    run_dir = results / 'agent'
    for name in ['config.yaml', 'model.zip', 'vecnormalize.pkl', 'best_model.zip',
                 'best_vecnormalize.pkl', 'progress.csv', 'evaluations.csv', 'episode.csv',
                 'summary.json', 'episodes.csv']:
        assert (run_dir / name).is_file(), name
    saved = yaml.safe_load((run_dir / 'config.yaml').read_text())
    assert saved['agent']['action_space'] == 'multidiscrete'
    evaluations = pd.read_csv(run_dir / 'evaluations.csv')
    assert evaluations['training_episodes'].tolist() == [1, 2]
    assert (evaluations['episodes'] == 2).all()
    summary = json.loads((run_dir / 'summary.json').read_text())
    assert summary['model'] == 'best' and summary['seeds'] == [1000, 1001]
    assert summary['steps'] == len(datas[0])
    assert pd.read_csv(run_dir / 'episodes.csv')['seed'].tolist() == [1000, 1001]
    episode = pd.read_csv(run_dir / 'episode.csv')
    lows = episode[[f'{z}_air_temperature_comfort_low' for z in evaluation.ZONES]]
    assert lows.stack().nunique() > 1  # random setpoints

    # Evaluation of the saved final agent
    rl.evaluate(str(run_dir), 'final')
    assert json.loads((run_dir / 'summary.json').read_text())['model'] == 'final'

    # Continuous action space (Box interface), evaluated only at the end
    config = short_config(
        name='continuous', environment={'id': VARIANT_ID.format('continuous')},
        training={'episodes': 1}, evaluation={'every': 0, 'episodes': 1},
    )
    rl.train(config)
    saved = yaml.safe_load((results / 'continuous' / 'config.yaml').read_text())
    assert saved['agent']['action_space'] == 'box'
    assert len(pd.read_csv(results / 'continuous' / 'evaluations.csv')) == 1

    # Comparison figures: all the runs of the results folder, the reference first
    plt.close('all')
    plots = tmp_path / 'plots'
    monkeypatch.setattr(sys, 'argv', ['plot_stats.py', '--results-dir', str(results),
                                      '--output', str(plots)])
    plot_stats.main()
    for name in ['comparison.png', 'comparison.csv', 'timeseries.png', 'training.png']:
        assert (plots / name).is_file(), name
    table = pd.read_csv(plots / 'comparison.csv', index_col='name')
    assert table.index.tolist() == ['rbc', 'agent', 'continuous']
    assert table.loc['rbc', 'electricity_savings_%'] == 0
    # A folder of runs stands for the runs it contains
    folders = plot_stats.find_runs([str(results)], str(tmp_path), 'rbc')
    assert [Path(f).name for f in folders] == ['agent', 'continuous', 'rbc']

    # Figures of one run: training and the whole episode, with the rbc run
    monkeypatch.setattr(sys, 'argv', ['plot_control.py', 'agent', '--results-dir', str(results),
                                      '--output', str(plots / 'agent')])
    plot_control.main()
    assert sorted(p.name for p in (plots / 'agent').iterdir()) == ['episode.png', 'training.png']
    # A run without training logs, given by folder, and a period outside its episode
    monkeypatch.setattr(sys, 'argv', ['plot_control.py', str(results / 'rbc'), '--no-reference',
                                      '--start', '2023-01-10', '--output', str(plots / 'rbc')])
    plot_control.main()
    assert [p.name for p in (plots / 'rbc').iterdir()] == ['episode.png']
    monkeypatch.setattr(sys, 'argv', ['plot_control.py', 'rbc', '--results-dir', str(results),
                                      '--start', '2023-02-01', '--output', str(plots / 'rbc')])
    with pytest.raises(SystemExit, match='no data between 2023-02-01'):
        plot_control.main()

    # Every plot of every figure has a label on both axes
    for number in plt.get_fignums():
        for ax in plt.figure(number).get_axes():
            if ax.get_label() != '<colorbar>':
                assert ax.get_xlabel() and ax.get_ylabel(), (number, ax.get_title())
    plt.close('all')


def test_train_parallel_environments(tmp_path, monkeypatch):
    """Training with 2 environments in subprocesses: different weather in each one, episodes
    counted over both and evaluation when the count reaches a multiple of ``every``."""
    results = tmp_path / 'out' / 'results'
    monkeypatch.setattr(rl, 'RESULTS_DIR', str(results))
    config = short_config(
        name='parallel',
        training={'episodes': 4, 'n_envs': 2},
        evaluation={'every': 1, 'episodes': 1},
    )
    resolved = {**config, 'agent': {**config['agent'], 'action_space': 'multidiscrete'}}
    venv = rl.make_training_env(resolved, 'parallel-check')
    assert venv.num_envs == 2
    venv.close()

    rl.train(config)
    run_dir = results / 'parallel'
    evaluations = pd.read_csv(run_dir / 'evaluations.csv')
    assert evaluations['training_episodes'].tolist() == [2, 4]
    steps_per_episode = len(pd.read_csv(run_dir / 'episode.csv')) + 1
    assert evaluations['training_timesteps'].tolist() == [2 * steps_per_episode,
                                                          4 * steps_per_episode]
    returns = pd.read_csv(run_dir / 'progress.csv')['rollout/ep_rew_mean'].dropna()
    assert len(returns) > 0


# ---------------------------------- Tuning ---------------------------------- #


def write_tuning_config(path, **tuning):
    """Write a tuning configuration with one-day episodes and the given tuning keys."""
    path.write_text(yaml.safe_dump({
        'name': 'study',
        'algorithm': 'PPO',
        'algorithm_kwargs': {'batch_size': 48, 'n_epochs': 1},
        'environment': {'runperiod': RUNPERIOD},
        'training': {'episodes': 2},
        'evaluation': {'every': 1, 'episodes': 1, 'weather_noise': False},
        'tuning': tuning,
    }))
    return str(path)


def test_tuning_config(tmp_path):
    """Default tuning configuration, sampled trial configurations and invalid search spaces."""
    config, tuning = rl_tuning.load_tuning_config(str(SCRIPTS / 'config_rl_tuning.yaml'))
    assert config['name'] == 'ppo-tuning' and tuning['trials'] == 30

    # A sampled configuration is accepted by the algorithm
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
    trial_conf = rl_tuning.trial_config(config, trial, tuning['search_space'])
    assert trial_conf['name'] == 'ppo-tuning-trial-0'
    assert trial_conf['algorithm_kwargs']['policy_kwargs']['net_arch'] in (
        [64, 64], [128, 128], [256, 256])
    assert 1e-5 <= trial_conf['algorithm_kwargs']['learning_rate'] <= 1e-3
    env = rl.make_environment(trial_conf, 'tuning-check')
    try:
        agent_env, _, _ = rl.make_agent_env(env, trial_conf, 'multidiscrete')
        kwargs = rl.build_algorithm_kwargs(trial_conf['algorithm_kwargs'], agent_env.action_space)
        rl.get_algorithm('PPO')('MlpPolicy', agent_env, device='cpu', _init_setup_model=False,
                                **kwargs)
    finally:
        env.close()

    # Fixed values: integers, floats in YAML text (1e-3), lists as choices
    space = {'algorithm_kwargs.n_epochs': {'low': 1, 'high': 5},
             'algorithm_kwargs.learning_rate': {'low': '1e-5', 'high': '1e-3', 'log': True},
             'algorithm_kwargs.policy_kwargs.net_arch': [[32], [64, 64]],
             'environment.reward_kwargs.W_energy': [0.3, 0.5]}
    rl_tuning.check_search_space(space)
    fixed = optuna.trial.FixedTrial({
        'algorithm_kwargs.n_epochs': 3, 'algorithm_kwargs.learning_rate': 1e-4,
        'algorithm_kwargs.policy_kwargs.net_arch': '[64, 64]',
        'environment.reward_kwargs.W_energy': 0.3,
    })
    trial_conf = rl_tuning.trial_config(config, fixed, space)
    assert trial_conf['algorithm_kwargs']['policy_kwargs']['net_arch'] == [64, 64]
    assert trial_conf['environment']['reward_kwargs'] == {'W_energy': 0.3}

    for invalid in ({}, {'name': [1, 2]}, {'evaluation.episodes': [1, 2]},
                    {'agent.unknown': [1, 2]}, {'algorithm_kwargs.gamma': {'low': 1, 'high': 0}},
                    {'algorithm_kwargs.gamma': 0.99}, {'algorithm_kwargs.gamma': []}):
        with pytest.raises(ValueError):
            rl_tuning.check_search_space(invalid)
    path = write_tuning_config(tmp_path / 'tune.yaml', unknown=1,
                               search_space={'algorithm_kwargs.gamma': [0.9]})
    with pytest.raises(ValueError, match='tuning.unknown'):
        rl_tuning.load_tuning_config(path)


@pytest.mark.parametrize('path', sorted((EXAMPLES / 'tuning').glob('*.yaml')),
                         ids=lambda p: p.stem)
def test_example_tuning_configs(path, tmp_path, monkeypatch):
    """The example tuning configurations have a valid search space, sampler and pruner, and
    their sampled configurations are accepted by the algorithm."""
    monkeypatch.setattr(rl_tuning, 'TUNING_DIR', str(tmp_path))
    config, tuning = rl_tuning.load_tuning_config(str(path))
    sampler = rl_tuning.load_study(config, tuning).sampler  # sampler and pruner of the file
    study = optuna.create_study(sampler=sampler)  # in memory, to ask for trials
    env = rl.make_environment(config, config['name'])
    try:
        for _ in range(3):
            trial_conf = rl_tuning.trial_config(config, study.ask(), tuning['search_space'])
            interface = rl.resolve_action_interface(trial_conf, env)
            agent_env, _, _ = rl.make_agent_env(env, trial_conf, interface)
            kwargs = rl.build_algorithm_kwargs(trial_conf['algorithm_kwargs'],
                                               agent_env.action_space)
            rl.get_algorithm(trial_conf['algorithm'])(
                trial_conf['policy'], agent_env, device='cpu', _init_setup_model=False, **kwargs)
    finally:
        env.close()


def test_rl_tuning(tmp_path, monkeypatch):
    """Trials with their runs, results files, best configuration and continuation."""
    monkeypatch.setattr(rl_tuning, 'TUNING_DIR', str(tmp_path / 'tuning'))
    space = {'algorithm_kwargs.learning_rate': {'low': 1e-5, 'high': 1e-3, 'log': True},
             'algorithm_kwargs.n_steps': [48, 96]}
    path = write_tuning_config(tmp_path / 'tune.yaml', trials=2, sampler='RandomSampler',
                               pruner=None, search_space=space)
    rl_tuning.run_worker(path)

    folder = tmp_path / 'tuning' / 'study'
    trials = pd.read_csv(folder / 'trials.csv')
    assert trials['number'].tolist() == [0, 1]
    assert (trials['state'] == 'COMPLETE').all()
    for number in (0, 1):
        assert (folder / f'trial-{number}' / 'summary.json').is_file()
    best = trials.loc[trials['value'].idxmax()]
    best_config = rl.load_config(str(folder / 'best_config.yaml'))
    assert best_config['name'] == 'study-best'
    assert best_config['algorithm_kwargs']['n_steps'] == best['params_algorithm_kwargs.n_steps']
    summary = json.loads((folder / f'trial-{best["number"]}' / 'summary.json').read_text())
    assert summary['reward'] == pytest.approx(best['value'])

    # The study continues up to the new number of trials
    write_tuning_config(tmp_path / 'tune.yaml', trials=3, sampler='RandomSampler', pruner=None,
                        search_space=space)
    rl_tuning.run_worker(path)
    trials = pd.read_csv(folder / 'trials.csv')
    assert trials['number'].tolist() == [0, 1, 2]
    rates = trials['params_algorithm_kwargs.learning_rate']
    assert rates.nunique() == 3  # the continued study does not repeat the sampled values
    rl_tuning.run_worker(path)  # nothing left to run
    assert len(pd.read_csv(folder / 'trials.csv')) == 3


def test_plot_commands(tmp_path):
    """Plot commands of a run: by name or folder, with the rbc run only when it exists."""
    control = 'uv run python scripts/plot_control.py'
    stats = 'uv run python scripts/plot_stats.py'
    results = tmp_path / 'results'
    commands = evaluation.plot_commands(str(results / 'ppo-1'), str(results))
    assert commands == {'this run': f'{control} ppo-1', 'all runs': stats}

    (results / 'rbc').mkdir(parents=True)
    (results / 'rbc' / 'summary.json').write_text('{}')
    commands = evaluation.plot_commands(str(results / 'ppo-1'), str(results))
    assert commands['with rbc'] == f'{stats} rbc ppo-1'
    assert 'with rbc' not in evaluation.plot_commands(str(results / 'rbc'), str(results))

    other = tmp_path / 'other run'
    commands = evaluation.plot_commands(str(other), str(results))
    assert commands['this run'] == f"{control} '{other}'"
