# scripts/rl_tuning.py

Tune the hyperparameters of an rl.py agent with Optuna.

Each trial trains an agent with `rl.py` on a configuration whose values are sampled from a
search space, and is scored with the mean evaluation reward of its best agent. The
evaluations made during the training are reported to Optuna, which stops unpromising trials
early (pruning). The configuration file has the keys of an `rl.py` configuration and a
`tuning` section (see `scripts/config_rl_tuning.yaml` and
`docs/controllers/tuning.md`).

Usage:

```text
uv run python scripts/rl_tuning.py [--config scripts/config_rl_tuning.yaml] [--workers N]
```

The study is stored in `out/tuning/<name>/study.db`: running the command again continues
it until `tuning.trials` trials have finished. `--workers N` runs N trials at once, in
N processes that share the study.

Results in `out/tuning/<name>/`:

```text
study.db            Optuna study (SQLite)
trials.csv          number, state, value, parameters and metrics of every trial
best_config.yaml    rl.py configuration of the best trial
trial-<n>/          training run of trial n (files of rl.py)
worker-<i>.log      output of the additional worker processes
```

Source: [scripts/rl_tuning.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rl_tuning.py)

**Contents**

- [Constants](#constants)
- [`load_tuning_config`](#load_tuning_config)
- [`check_search_space`](#check_search_space)
- [`suggest`](#suggest)
- [`set_value`](#set_value)
- [`trial_config`](#trial_config)
- [`study_dir`](#study_dir)
- [`load_study`](#load_study)
- [`finished_trials`](#finished_trials)
- [`save_results`](#save_results)
- [`best_trial`](#best_trial)
- [`run_worker`](#run_worker)
- [`print_study`](#print_study)
- [`main`](#main)

## Constants

| Name | Value | Description |
|---|---|---|
| `DEFAULT_CONFIG` |  | Configuration file used without --config |
| `TUNING_DIR` | `os.path.join(OUTPUT_DIR, 'tuning')` | Folder of the studies (one sub-folder per study) |
| `TUNING_DEFAULTS` |  | Default values of the tuning section |
| `TUNABLE_SECTIONS` |  | Configuration sections whose values can be tuned |
| `FINISHED` | `(TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)` | States of the finished trials |
| `STARTED` | `(*FINISHED, TrialState.RUNNING)` | Trial states counted in tuning.trials: running trials are included, so that parallel workers do not start more trials than tuning.trials |
| `TRIAL_METRICS` |  | Metrics of the best agent of each trial saved in trials.csv |

## Functions

### `load_tuning_config`

```python
def load_tuning_config(path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]
```

Read a tuning configuration file.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `path` | `str` | YAML file with the keys of an `rl.py` configuration and a `tuning` section. |

**Returns** `Tuple[Dict[str, Any], Dict[str, Any]]`: Base `rl.py` configuration (see `rl.complete_config`) and tuning settings (`TUNING_DEFAULTS` with the values of the file).

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the `rl.py` configuration is not valid, a tuning key is unknown, the search space is empty or one of its entries is not valid (see `check_search_space`). |

### `check_search_space`

```python
def check_search_space(
    search_space: Dict[str, Any],
    source: str = 'configuration',
) -> None
```

Check the entries of a search space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `search_space` | `Dict[str, Any]` | `{dotted path: distribution}` (see `suggest`). |
| `source` | `str` | Name of the configuration in the error messages. Defaults to `'configuration'`. |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the search space is empty, a path is not a value of a section of `TUNABLE_SECTIONS` (`policy` itself) or a distribution is not valid. |

### `suggest`

```python
def suggest(trial: optuna.trial.BaseTrial, path: str, spec: Any) -> Any
```

Sample the value of a search space entry.

- List (or `{choices: [...]}`): one of the values. Lists and dicts can be choices.
- `{low, high}`: integer if both bounds are integers, float otherwise (`type: int`
  or `type: float` forces it), with optional `log: true` (log-uniform) and
  `step`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `trial` | `optuna.trial.BaseTrial` | Trial. |
| `path` | `str` | Dotted path of the value, used as parameter name. |
| `spec` | `Any` | Distribution. |

**Returns** `Any`: Sampled value.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the distribution is not valid. |

### `set_value`

```python
def set_value(config: Dict[str, Any], path: str, value: Any) -> None
```

Set a value of a configuration by its dotted path, creating missing dicts.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Configuration, modified in place. |
| `path` | `str` | Dotted path, e.g. `'algorithm_kwargs.policy_kwargs.net_arch'`. |
| `value` | `Any` | Value. |

### `trial_config`

```python
def trial_config(
    base: Dict[str, Any],
    trial: optuna.trial.BaseTrial,
    search_space: Dict[str, Any],
) -> Dict[str, Any]
```

Configuration of a trial: the base configuration with the sampled values.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `base` | `Dict[str, Any]` | Base `rl.py` configuration. |
| `trial` | `optuna.trial.BaseTrial` | Trial. |
| `search_space` | `Dict[str, Any]` | `{dotted path: distribution}`. |

**Returns** `Dict[str, Any]`: Configuration named `<name>-trial-<number>`.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the resulting configuration is not valid (see `rl.complete_config`). |

### `study_dir`

```python
def study_dir(config: Dict[str, Any]) -> str
```

Folder of the study of a configuration.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Base `rl.py` configuration. |

**Returns** `str`: `TUNING_DIR/<name>`.

### `load_study`

```python
def load_study(
    config: Dict[str, Any],
    tuning: Dict[str, Any],
    worker: int = 0,
) -> optuna.Study
```

Create the study of a configuration, or load it if it exists.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Base `rl.py` configuration. |
| `tuning` | `Dict[str, Any]` | Tuning settings. |
| `worker` | `int` | Index of the worker process. Defaults to 0. The sampler is seeded from `tuning.seed`, the worker and the number of trials of the study, so that parallel workers and continued studies do not repeat the sampled values. |

**Returns** `optuna.Study`: Study `<name>` stored in `study.db`, which maximizes the value.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the sampler or the pruner is not a class of Optuna. |

### `finished_trials`

```python
def finished_trials(study: optuna.Study) -> List[FrozenTrial]
```

Trials of a study counted in `tuning.trials`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `study` | `optuna.Study` | Study. |

**Returns** `List[FrozenTrial]`: Completed, pruned and failed trials.

### `save_results`

```python
def save_results(study: optuna.Study, config: Dict[str, Any]) -> None
```

Write `trials.csv` and `best_config.yaml` in the folder of the study.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `study` | `optuna.Study` | Study. |
| `config` | `Dict[str, Any]` | Base `rl.py` configuration. |

### `best_trial`

```python
def best_trial(study: optuna.Study) -> Optional[FrozenTrial]
```

Completed trial with the highest value.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `study` | `optuna.Study` | Study. |

**Returns** `Optional[FrozenTrial]`: Best trial, or None if no trial has completed.

### `run_worker`

```python
def run_worker(config_path: str, worker: int = 0) -> None
```

Run trials of the study of a configuration until `tuning.trials` have finished.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config_path` | `str` | Tuning configuration file. |
| `worker` | `int` | Index of the worker process. Defaults to 0. |

### `print_study`

```python
def print_study(study: optuna.Study, config: Dict[str, Any], top: int = 10) -> None
```

Print the best trials of a study and the files of its results.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `study` | `optuna.Study` | Study. |
| `config` | `Dict[str, Any]` | Base `rl.py` configuration. |
| `top` | `int` | Number of trials in the table. Defaults to 10. |

### `main`

```python
def main() -> None
```

Read the command-line arguments and run the study.
