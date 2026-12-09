"""End-to-end test of the scripts: RL training and evaluation, baseline and figures."""

import json
import sys
from pathlib import Path

import matplotlib
import pandas as pd
import pytest
import yaml

pytest.importorskip('stable_baselines3')
pytest.importorskip('sb3_contrib')
matplotlib.use('Agg')

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

import plot_results  # noqa: E402
import rl  # noqa: E402

from sinergym.utils import evaluation  # noqa: E402
from sinergym.utils.controllers import RadiantRBC  # noqa: E402

RUNPERIOD = [10, 1, 2023, 10, 1, 2023]  # one day


def test_train_evaluate_and_plot(tmp_path, monkeypatch):
    results = tmp_path / 'out' / 'results'
    monkeypatch.setattr(rl, 'RESULTS_DIR', str(results))

    # Baseline over the same period
    env = evaluation.make_env(env_name='rbc', runperiod=RUNPERIOD)
    data = evaluation.run_episode(env, RadiantRBC(env).act)
    env.close()
    evaluation.save_run(str(results / 'rbc'), data, evaluation.summarize(data))

    # Training: 2 episodes, one evaluation after each
    config = rl.load_config(str(SCRIPTS / 'config_rl.yaml'))
    config['name'] = 'agent'
    config['algorithm_kwargs'] = {'n_steps': 48, 'batch_size': 48, 'n_epochs': 1}
    config['environment']['runperiod'] = RUNPERIOD
    config['training'].update(episodes=2, eval_every=1)
    rl.train(config)

    run_dir = results / 'agent'
    for name in ['config.yaml', 'model.zip', 'vecnormalize.pkl', 'best_model.zip',
                 'best_vecnormalize.pkl', 'progress.csv', 'evaluations.csv', 'episode.csv',
                 'summary.json']:
        assert (run_dir / name).is_file(), name
    assert yaml.safe_load((run_dir / 'config.yaml').read_text())['action_space'] == 'multidiscrete'
    assert pd.read_csv(run_dir / 'evaluations.csv')['training_episodes'].tolist() == [1, 2]
    summary = json.loads((run_dir / 'summary.json').read_text())
    assert summary['model'] == 'best' and summary['steps'] == len(data)

    # Evaluation of the saved final agent
    rl.evaluate(str(run_dir), 'final')
    assert json.loads((run_dir / 'summary.json').read_text())['model'] == 'final'

    # Figures
    plots = tmp_path / 'plots'
    monkeypatch.setattr(sys, 'argv', ['plot_results.py', '--results-dir', str(results),
                                      '--output', str(plots), '--detail', 'agent'])
    plot_results.main()
    for name in ['comparison.png', 'comparison.csv', 'timeseries.png', 'training.png',
                 'detail_agent.png']:
        assert (plots / name).is_file(), name
    table = pd.read_csv(plots / 'comparison.csv', index_col='name')
    assert table.loc['rbc', 'electricity_savings_%'] == 0
