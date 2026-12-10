"""Tune the hyperparameters of an rl.py agent with Optuna.

Each trial trains an agent with ``rl.py`` on a configuration whose values are sampled from a
search space, and is scored with the mean evaluation reward of its best agent. The
evaluations made during the training are reported to Optuna, which stops unpromising trials
early (pruning). The configuration file has the keys of an ``rl.py`` configuration and a
``tuning`` section (see ``scripts/config_rl_tuning.yaml`` and
``docs/controllers/tuning.md``).

Usage:
    uv run python scripts/rl_tuning.py [--config scripts/config_rl_tuning.yaml] [--workers N]

The study is stored in ``out/tuning/<name>/study.db``: running the command again continues
it until ``tuning.trials`` trials have finished. ``--workers N`` runs N trials at once, in
N processes that share the study.

Results in ``out/tuning/<name>/``:
    study.db            Optuna study (SQLite)
    trials.csv          number, state, value, parameters and metrics of every trial
    best_config.yaml    rl.py configuration of the best trial
    trial-<n>/          training run of trial n (files of rl.py)
    worker-<i>.log      output of the additional worker processes
"""

import argparse
import copy
import json
import os
import shlex
import subprocess
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import rl
import yaml
from optuna.study import MaxTrialsCallback
from optuna.trial import FrozenTrial, TrialState

from sinergym_lite.utils.constants import OUTPUT_DIR
from sinergym_lite.utils.evaluation import describe_runperiod, plot_commands, print_header
from sinergym_lite.utils.logger import (
    TerminalLogger,
    console,
    key_values,
    rule,
    style,
    success,
    table,
)

# Configuration file used without --config
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'config_rl_tuning.yaml')

# Folder of the studies (one sub-folder per study)
TUNING_DIR = os.path.join(OUTPUT_DIR, 'tuning')

# Default values of the tuning section
TUNING_DEFAULTS: Dict[str, Any] = {
    'trials': 20,
    'sampler': 'TPESampler',
    'sampler_kwargs': {},
    'pruner': 'MedianPruner',
    'pruner_kwargs': {},
    'seed': 0,
    'search_space': {},
}

# Configuration sections whose values can be tuned
TUNABLE_SECTIONS = ('policy', 'algorithm_kwargs', 'environment', 'agent', 'training')

# States of the finished trials
FINISHED = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)
# Trial states counted in tuning.trials: running trials are included, so that parallel
# workers do not start more trials than tuning.trials
STARTED = (*FINISHED, TrialState.RUNNING)

# Metrics of the best agent of each trial saved in trials.csv
TRIAL_METRICS = ('reward_std', 'hvac_electricity_kWh', 'violation_Kh', 'comfort_%_per_zone',
                 'training_episodes')

logger = TerminalLogger().getLogger(name='TUNING', level='INFO')


# ------------------------------- Configuration ------------------------------- #


def load_tuning_config(path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read a tuning configuration file.

    Args:
        path (str): YAML file with the keys of an ``rl.py`` configuration and a ``tuning``
            section.

    Returns:
        Tuple[Dict[str, Any], Dict[str, Any]]: Base ``rl.py`` configuration (see
        :func:`rl.complete_config`) and tuning settings (``TUNING_DEFAULTS`` with the values
        of the file).

    Raises:
        ValueError: If the ``rl.py`` configuration is not valid, a tuning key is unknown,
            the search space is empty or one of its entries is not valid (see
            :func:`check_search_space`).
    """
    with open(path) as f:
        loaded = yaml.safe_load(f) or {}
    tuning = loaded.pop('tuning', None) or {}
    config = rl.complete_config(loaded, path)
    unknown = set(tuning) - set(TUNING_DEFAULTS)
    if unknown:
        raise ValueError(f'{path}: unknown keys {sorted(f"tuning.{k}" for k in unknown)}.')
    tuning = {**copy.deepcopy(TUNING_DEFAULTS), **tuning}
    for key in ('sampler_kwargs', 'pruner_kwargs', 'search_space'):
        tuning[key] = tuning[key] or {}
    check_search_space(tuning['search_space'], path)
    return config, tuning


def check_search_space(search_space: Dict[str, Any], source: str = 'configuration') -> None:
    """Check the entries of a search space.

    Args:
        search_space (Dict[str, Any]): ``{dotted path: distribution}`` (see
            :func:`suggest`).
        source (str): Name of the configuration in the error messages. Defaults to
            ``'configuration'``.

    Raises:
        ValueError: If the search space is empty, a path is not a value of a section of
            ``TUNABLE_SECTIONS`` (``policy`` itself) or a distribution is not valid.
    """
    if not search_space:
        raise ValueError(f'{source}: tuning.search_space is empty.')
    for path, spec in search_space.items():
        section, *keys = path.split('.')
        if section not in TUNABLE_SECTIONS or (section == 'policy') == bool(keys):
            raise ValueError(
                f'{source}: tuning.search_space.{path} is not a value of the sections '
                f'{list(TUNABLE_SECTIONS)}.'
            )
        defaults = rl.DEFAULTS[section]
        if isinstance(defaults, dict) and defaults and keys[0] not in defaults:
            raise ValueError(f'{source}: tuning.search_space.{path}: unknown key '
                             f'{section}.{keys[0]}.')
        _distribution(path, spec, None, source)


def _number(value: Any) -> Any:
    """Convert a numeric string (e.g. ``'1e-5'``, which YAML reads as text) to a float.

    Args:
        value (Any): Value of the YAML file.

    Returns:
        Any: The float, or the value unchanged if it is not a numeric string.
    """
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _distribution(path: str, spec: Any, trial: Optional[optuna.trial.BaseTrial],
                  source: str = 'configuration') -> Any:
    """Sample a value of a search space entry, or only check the entry.

    Args:
        path (str): Dotted path of the value, used as parameter name.
        spec (Any): Distribution (see :func:`suggest`).
        trial (Optional[optuna.trial.BaseTrial]): Trial that samples the value; None only
            checks the distribution.
        source (str): Name of the configuration in the error messages. Defaults to
            ``'configuration'``.

    Returns:
        Any: Sampled value (None when checking).

    Raises:
        ValueError: If the distribution is not valid.
    """
    if isinstance(spec, dict) and 'choices' in spec:
        spec = spec['choices']
    if isinstance(spec, list):
        if not spec:
            raise ValueError(f'{source}: tuning.search_space.{path} has no choices.')
        if trial is None:
            return None
        if all(v is None or isinstance(v, (bool, int, float, str)) for v in spec):
            return trial.suggest_categorical(path, spec)
        # Lists and dicts (e.g. net_arch) are sampled as their JSON text
        return json.loads(trial.suggest_categorical(path, [json.dumps(v) for v in spec]))
    if isinstance(spec, dict) and {'low', 'high'} <= set(spec):
        unknown = set(spec) - {'low', 'high', 'log', 'step', 'type'}
        low, high = _number(spec['low']), _number(spec['high'])
        kind = spec.get('type') or (
            'int' if isinstance(low, int) and isinstance(high, int) else 'float')
        if unknown or kind not in ('int', 'float') or not low < high:
            raise ValueError(
                f'{source}: tuning.search_space.{path} must be {{low, high}} with low < high '
                f'and optional log, step and type (int or float), got {spec}.'
            )
        if trial is None:
            return None
        log = bool(spec.get('log', False))
        if kind == 'int':
            return trial.suggest_int(path, int(low), int(high), step=int(spec.get('step', 1)),
                                     log=log)
        step = _number(spec.get('step'))
        return trial.suggest_float(path, float(low), float(high),
                                   step=None if step is None else float(step), log=log)
    raise ValueError(
        f'{source}: tuning.search_space.{path} must be a list of choices or '
        f'{{low, high}}, got {spec!r}.'
    )


def suggest(trial: optuna.trial.BaseTrial, path: str, spec: Any) -> Any:
    """Sample the value of a search space entry.

    - List (or ``{choices: [...]}``): one of the values. Lists and dicts can be choices.
    - ``{low, high}``: integer if both bounds are integers, float otherwise (``type: int``
      or ``type: float`` forces it), with optional ``log: true`` (log-uniform) and
      ``step``.

    Args:
        trial (optuna.trial.BaseTrial): Trial.
        path (str): Dotted path of the value, used as parameter name.
        spec (Any): Distribution.

    Returns:
        Any: Sampled value.

    Raises:
        ValueError: If the distribution is not valid.
    """
    return _distribution(path, spec, trial)


def set_value(config: Dict[str, Any], path: str, value: Any) -> None:
    """Set a value of a configuration by its dotted path, creating missing dicts.

    Args:
        config (Dict[str, Any]): Configuration, modified in place.
        path (str): Dotted path, e.g. ``'algorithm_kwargs.policy_kwargs.net_arch'``.
        value (Any): Value.
    """
    *parents, key = path.split('.')
    node = config
    for parent in parents:
        node = node.setdefault(parent, {})
    node[key] = value


def trial_config(base: Dict[str, Any], trial: optuna.trial.BaseTrial,
                 search_space: Dict[str, Any]) -> Dict[str, Any]:
    """Configuration of a trial: the base configuration with the sampled values.

    Args:
        base (Dict[str, Any]): Base ``rl.py`` configuration.
        trial (optuna.trial.BaseTrial): Trial.
        search_space (Dict[str, Any]): ``{dotted path: distribution}``.

    Returns:
        Dict[str, Any]: Configuration named ``<name>-trial-<number>``.

    Raises:
        ValueError: If the resulting configuration is not valid (see
            :func:`rl.complete_config`).
    """
    config = copy.deepcopy(base)
    for path, spec in search_space.items():
        set_value(config, path, suggest(trial, path, spec))
    config['name'] = f'{base["name"]}-trial-{trial.number}'
    return rl.complete_config(config, f'trial {trial.number}')


# ---------------------------------- Study ---------------------------------- #


def study_dir(config: Dict[str, Any]) -> str:
    """Folder of the study of a configuration.

    Args:
        config (Dict[str, Any]): Base ``rl.py`` configuration.

    Returns:
        str: ``TUNING_DIR/<name>``.
    """
    return os.path.join(TUNING_DIR, config['name'])


def load_study(config: Dict[str, Any], tuning: Dict[str, Any], worker: int = 0) -> optuna.Study:
    """Create the study of a configuration, or load it if it exists.

    Args:
        config (Dict[str, Any]): Base ``rl.py`` configuration.
        tuning (Dict[str, Any]): Tuning settings.
        worker (int): Index of the worker process. Defaults to 0. The sampler is seeded
            from ``tuning.seed``, the worker and the number of trials of the study, so that
            parallel workers and continued studies do not repeat the sampled values.

    Returns:
        optuna.Study: Study ``<name>`` stored in ``study.db``, which maximizes the value.

    Raises:
        ValueError: If the sampler or the pruner is not a class of Optuna.
    """
    folder = study_dir(config)
    os.makedirs(folder, exist_ok=True)
    # Running trials without heartbeat for 2 minutes (stopped process) are marked as failed;
    # the heartbeat is an experimental feature of Optuna
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', optuna.exceptions.ExperimentalWarning)
        storage = optuna.storages.RDBStorage(
            f'sqlite:///{os.path.join(folder, "study.db")}', heartbeat_interval=60,
            grace_period=120,
        )
    sampler_class = getattr(optuna.samplers, tuning['sampler'], None)
    if sampler_class is None:
        raise ValueError(f'Unknown sampler {tuning["sampler"]!r} (not in optuna.samplers).')
    if tuning['pruner']:
        pruner_class = getattr(optuna.pruners, tuning['pruner'], None)
        if pruner_class is None:
            raise ValueError(f'Unknown pruner {tuning["pruner"]!r} (not in optuna.pruners).')
        pruner = pruner_class(**tuning['pruner_kwargs'])
    else:
        pruner = optuna.pruners.NopPruner()
    study = optuna.create_study(study_name=config['name'], storage=storage, pruner=pruner,
                                direction='maximize', load_if_exists=True)
    seed = np.random.SeedSequence([tuning['seed'], worker, len(study.trials)])
    study.sampler = sampler_class(**{'seed': int(seed.generate_state(1)[0]),
                                     **tuning['sampler_kwargs']})
    return study


def finished_trials(study: optuna.Study) -> List[FrozenTrial]:
    """Trials of a study counted in ``tuning.trials``.

    Args:
        study (optuna.Study): Study.

    Returns:
        List[FrozenTrial]: Completed, pruned and failed trials.
    """
    return study.get_trials(deepcopy=False, states=FINISHED)


def _write(path: str, text: str) -> None:
    """Write a text file atomically (other workers may write it at the same time).

    Args:
        path (str): File.
        text (str): Content.
    """
    temporary = f'{path}.{os.getpid()}.tmp'
    with open(temporary, 'w') as f:
        f.write(text)
    os.replace(temporary, path)


def save_results(study: optuna.Study, config: Dict[str, Any]) -> None:
    """Write ``trials.csv`` and ``best_config.yaml`` in the folder of the study.

    Args:
        study (optuna.Study): Study.
        config (Dict[str, Any]): Base ``rl.py`` configuration.
    """
    folder = study_dir(config)
    trials = study.trials_dataframe(attrs=('number', 'state', 'value', 'duration', 'params',
                                           'user_attrs'))
    _write(os.path.join(folder, 'trials.csv'), trials.to_csv(index=False))
    best = best_trial(study)
    if best is None:
        return
    with open(os.path.join(best.user_attrs['run_dir'], 'config.yaml')) as f:
        best_config = yaml.safe_load(f)
    best_config['name'] = f'{config["name"]}-best'
    header = (f'# Best configuration of the study {config["name"]}: trial {best.number}, '
              f'mean evaluation reward {best.value:.2f}\n')
    _write(os.path.join(folder, 'best_config.yaml'),
           header + yaml.safe_dump(best_config, sort_keys=False, default_flow_style=None))


def best_trial(study: optuna.Study) -> Optional[FrozenTrial]:
    """Completed trial with the highest value.

    Args:
        study (optuna.Study): Study.

    Returns:
        Optional[FrozenTrial]: Best trial, or None if no trial has completed.
    """
    completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    return max(completed, key=lambda t: t.value) if completed else None


# --------------------------------- Workers --------------------------------- #


def run_worker(config_path: str, worker: int = 0) -> None:
    """Run trials of the study of a configuration until ``tuning.trials`` have finished.

    Args:
        config_path (str): Tuning configuration file.
        worker (int): Index of the worker process. Defaults to 0.
    """
    config, tuning = load_tuning_config(config_path)
    study = load_study(config, tuning, worker)

    def objective(trial: optuna.Trial) -> float:
        """Train the agent of a trial.

        Args:
            trial (optuna.Trial): Trial.

        Returns:
            float: Mean evaluation reward of the best agent.

        Raises:
            optuna.TrialPruned: If an intermediate evaluation is not promising.
        """
        trial_conf = trial_config(config, trial, tuning['search_space'])
        run_dir = os.path.join(study_dir(config), f'trial-{trial.number}')
        trial.set_user_attr('run_dir', run_dir)
        params = ', '.join(f'{k}={v}' for k, v in trial.params.items())
        logger.info(f'Trial {trial.number}: {params}')
        pruned = False

        def report(episodes: int, summary: Dict[str, Any]) -> bool:
            """Report an intermediate evaluation to Optuna.

            Args:
                episodes (int): Completed training episodes (step of the report).
                summary (Dict[str, Any]): Mean metrics of the evaluation.

            Returns:
                bool: False if the trial must be pruned (the training stops).
            """
            nonlocal pruned
            trial.report(summary['reward'], step=episodes)
            pruned = trial.should_prune()
            return not pruned

        summary = rl.train(trial_conf, run_dir, on_evaluation=report, show_results=False)
        for key in TRIAL_METRICS:
            if summary.get(key) is not None:
                trial.set_user_attr(key, summary[key])
        if pruned:
            raise optuna.TrialPruned()
        return float(summary['reward'])

    def log_trial(study: optuna.Study, trial: FrozenTrial) -> None:
        """Log a finished trial and save the results of the study.

        Args:
            study (optuna.Study): Study.
            trial (FrozenTrial): Finished trial.
        """
        best = best_trial(study)
        value = f'{trial.value:.2f}' if trial.value is not None else '-'
        state = trial.state.name.lower()
        colour = {'complete': 'green', 'pruned': 'yellow'}.get(state, 'red')
        logger.info(
            f'Trial {trial.number} {style(state, colour, "bold")}: value {value}'
            + (f'; best: trial {best.number} ({best.value:.2f})' if best else '')
            + style(f' ({len(finished_trials(study))}/{tuning["trials"]} trials)', 'dim')
        )
        save_results(study, config)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', optuna.exceptions.ExperimentalWarning)
        optuna.storages.fail_stale_trials(study)  # trials of stopped processes
    remaining = tuning['trials'] - len(study.get_trials(deepcopy=False, states=STARTED))
    if remaining <= 0:
        logger.info(f'The study has already {tuning["trials"]} trials.')
        return
    study.optimize(
        objective,
        n_trials=remaining,
        callbacks=[MaxTrialsCallback(tuning['trials'], states=STARTED), log_trial],
        # Hyperparameters rejected by the algorithm fail the trial, not the study
        catch=(ValueError, AssertionError),
    )


def _display_path(path: str) -> str:
    """Path relative to the working directory if it is inside it, absolute otherwise.

    Args:
        path (str): Path.

    Returns:
        str: Path to show in a command.
    """
    relative = os.path.relpath(path)
    return os.path.abspath(path) if relative.startswith('..') else relative


def print_study(study: optuna.Study, config: Dict[str, Any], top: int = 10) -> None:
    """Print the best trials of a study and the files of its results.

    Args:
        study (optuna.Study): Study.
        config (Dict[str, Any]): Base ``rl.py`` configuration.
        top (int): Number of trials in the table. Defaults to 10.
    """
    console()
    rule('Results')
    states = pd.Series([t.state.name.lower() for t in study.trials]).value_counts()
    console('  ' + ', '.join(f'{n} {state}' for state, n in states.items()))
    completed = sorted(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)),
                       key=lambda t: t.value, reverse=True)
    if not completed:
        console('  No completed trials.')
        return
    params = list(completed[0].params)
    # Columns named by the last key of the paths if they are unique
    names = [p.split('.')[-1] for p in params]
    names = names if len(set(names)) == len(names) else params
    rows = [[t.number, t.value, *(t.params.get(p) for p in params)] for t in completed[:top]]
    console()
    table(rows, header=['trial', 'value', *names])
    folder = study_dir(config)
    best = completed[0]
    console()
    success(f'Results saved in {folder}')
    console(f'Best trial: {best.number}, mean evaluation reward {best.value:.2f}')
    key_values({
        'configuration': os.path.join(folder, 'best_config.yaml'),
        'retrain': 'uv run python scripts/rl.py --config '
                   + shlex.quote(_display_path(os.path.join(folder, 'best_config.yaml'))),
    })
    console('Plot commands of the best trial:')
    commands = plot_commands(best.user_attrs['run_dir'])
    key_values({k: v for k, v in commands.items() if k != 'all runs'})


def main() -> None:
    """Read the command-line arguments and run the study."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--config', default=DEFAULT_CONFIG, help='YAML configuration file')
    parser.add_argument('--workers', type=int, default=1,
                        help='trials run at once, one per process (default: 1)')
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.worker is not None:  # additional worker started by the main process
        run_worker(args.config, args.worker)
        return

    config, tuning = load_tuning_config(args.config)
    study = load_study(config, tuning)  # created before the workers start
    folder = study_dir(config)
    print_header(f'Tuning {config["algorithm"]} · {config["name"]}', {
        'environment': config['environment']['id'],
        'run period': describe_runperiod(config['environment']['runperiod']),
        'trials': f'{tuning["trials"]} ({len(finished_trials(study))} finished), '
                  f'{args.workers} at once',
        'training': f'{config["training"]["episodes"]} episodes per trial',
        'sampler': tuning['sampler'],
        'pruner': tuning['pruner'] or 'none',
        'search space': ', '.join(tuning['search_space']),
        'results': folder,
    })

    workers: List[subprocess.Popen] = []
    try:
        for i in range(1, args.workers):
            log = open(os.path.join(folder, f'worker-{i}.log'), 'w')
            workers.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), '--config', args.config,
                 '--worker', str(i)],
                stdout=log, stderr=subprocess.STDOUT,
            ))
            time.sleep(1)  # the workers do not create their trials at the same time
        if workers:
            logger.info(f'{len(workers)} additional workers, output in {folder}/worker-<i>.log')
        run_worker(args.config, 0)
        for worker in workers:
            worker.wait()
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()

    print_study(study, config)


if __name__ == '__main__':
    main()
