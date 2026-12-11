# Hyperparameter tuning

[scripts/rl_tuning.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rl_tuning.py)
searches the hyperparameters of an [`rl.py`](rl.md) agent with
[Optuna](https://optuna.org/). Each trial trains an agent with values sampled from a search
space; the evaluations made during the training score the trial and stop unpromising trials
early.

**Contents**

- [Usage](#usage)
- [Configuration](#configuration)
- [Search space](#search-space)
- [Trials, value and pruning](#trials-value-and-pruning)
- [Continuing a study and parallel trials](#continuing-a-study-and-parallel-trials)
- [Outputs](#outputs)
- [Examples](#examples)

## Usage

```bash
uv run python scripts/rl_tuning.py --config scripts/config_rl_tuning.yaml    # run the study
uv run python scripts/rl_tuning.py --workers 4                               # 4 trials at once
uv run python scripts/rl.py --config out/tuning/ppo-tuning/best_config.yaml  # retrain the best
```

At the end, the script prints the best trials and the commands that retrain and plot the
best one.

## Configuration

The file (default
[scripts/config_rl_tuning.yaml](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/config_rl_tuning.yaml))
is an [`rl.py` configuration](rl.md#configuration), shared by all the trials, with a `tuning`
section:

| Key | Description | Default |
|---|---|---|
| `trials` | Trials of the study (completed, pruned and failed). | 20 |
| `sampler` | Class of [`optuna.samplers`](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html), e.g. `TPESampler`, `RandomSampler`, `CmaEsSampler`, `GPSampler`. | `TPESampler` |
| `sampler_kwargs` | Arguments of the sampler. | `{}` |
| `seed` | Seed of the sampler, combined with the worker index and the number of trials already in the study, so that parallel workers and continued studies do not repeat values. | 0 |
| `pruner` | Class of [`optuna.pruners`](https://optuna.readthedocs.io/en/stable/reference/pruners.html), e.g. `MedianPruner`, `SuccessiveHalvingPruner`, `HyperbandPruner`; `null` disables pruning. | `MedianPruner` |
| `pruner_kwargs` | Arguments of the pruner. Its steps are training episodes. | `{}` |
| `search_space` | Values sampled in each trial (see below). | required |

`name` names the study and its folder `out/tuning/<name>/`. The `rl.py` settings fix the
cost of a trial: `training.episodes` and `environment.runperiod` set its length,
`evaluation.every` the intermediate evaluations seen by the pruner and `evaluation.episodes`
the cost and noise of each evaluation. `training.n_envs` simulates the episodes of a trial
in parallel ([Parallel environments](rl.md#parallel-environments)).

## Search space

`search_space` maps the dotted path of a configuration value to a distribution:

```yaml
search_space:
  algorithm_kwargs.learning_rate: {low: 1.0e-5, high: 1.0e-3, log: true}   # float, log-uniform
  algorithm_kwargs.n_epochs: {low: 5, high: 20}                           # integer
  algorithm_kwargs.batch_size: [64, 128, 256]                             # one of the values
  algorithm_kwargs.policy_kwargs.net_arch: [[64, 64], [256, 256]]         # lists as values
  algorithm_kwargs.ent_coef: {low: 0.0, high: 0.01, step: 0.001}        # float with step
  agent.normalize_reward: [true, false]
```

| Distribution | Sampled value |
|---|---|
| `[a, b, c]` or `{choices: [a, b, c]}` | One of the values; lists and dicts are allowed. |
| `{low, high}` | Integer if both bounds are integers, float otherwise (`type: int` or `type: float` forces it). Optional `log: true` (log-uniform) and `step`. |

Any value of the sections `algorithm_kwargs`, `environment`, `agent` and `training`, and
`policy`, can be tuned; missing intermediate keys are created (e.g.
`algorithm_kwargs.policy_kwargs.net_arch`). The parameter names of Optuna are the dotted
paths. Unknown sections or keys and invalid distributions raise an error before the study
starts.

The value of a trial is computed with its own reward function: values that change the
reward (`environment.reward`, `environment.reward_kwargs`) make the trials not comparable.

## Trials, value and pruning

- Trial `n` trains an agent with `rl.py` on the base configuration with the sampled values,
  named `<name>-trial-<n>`, in `out/tuning/<name>/trial-<n>/`.
- Its value is the mean evaluation reward of its best agent (the reward of
  `summary.json`), which the study maximizes. All the trials are evaluated with the same
  seeds (`evaluation.seed`), so their values are comparable.
- Each periodic evaluation (`evaluation.every`) is reported to the pruner, at the step of the
  completed training episodes. When the pruner stops a trial, its training ends and the
  trial is saved as pruned, with the value of its last evaluation. With `MedianPruner`, a
  trial is pruned when its evaluation is worse than the median of the previous trials at the
  same step, after `n_startup_trials` trials and `n_warmup_steps` episodes.
- Trials whose hyperparameters are rejected by the algorithm (`ValueError` or
  `AssertionError`) are saved as failed and the study continues.

The evaluation seeds take part in the selection of the hyperparameters: to estimate the
performance of the selected configuration, retrain it with `rl.py` and another
`evaluation.seed` in `best_config.yaml`.

## Continuing a study and parallel trials

The study is stored in `out/tuning/<name>/study.db`. Running the command again continues it
until it has `tuning.trials` trials; raising `trials` adds trials to a finished study. The
same name with another search space continues the same study: use another name for a new
study.

`--workers N` runs N trials at once, in N processes that share the study: the first one
writes to the terminal and the others to `worker-<i>.log`. Each trial simulates
`training.n_envs` environments at a time, so `N * n_envs` should not exceed the CPU cores.
The running trial of a stopped process is saved as failed when the study continues.

The study can also be inspected with
[optuna-dashboard](https://optuna-dashboard.readthedocs.io/) (optimization history,
parameter importances, intermediate values):

```bash
uvx optuna-dashboard sqlite:///out/tuning/ppo-tuning/study.db
```

## Outputs

`out/tuning/<name>/`:

| File | Content |
|---|---|
| `study.db` | Optuna study (SQLite) |
| `trials.csv` | Number, state, value, duration, parameters (`params_<path>`) and metrics of the best agent (`user_attrs_<metric>`) of every trial |
| `best_config.yaml` | `rl.py` configuration of the best trial, named `<name>-best` |
| `trial-<n>/` | Training run of trial `n`, with the files of `rl.py` ([Outputs](rl.md#outputs)) |
| `worker-<i>.log` | Output of the additional workers (`--workers`) |

`trials.csv` and `best_config.yaml` are updated after every trial.

## Examples

| Example | Setting |
|---|---|
| [quick_tune.yaml](../examples/tuning/quick_tune.yaml) | Short study to check a setup: 2-week episodes, 6 random trials without pruning |
| [sac_continuous.yaml](../examples/tuning/sac_continuous.yaml) | SAC on the continuous environment, tuned on January, `MedianPruner` |
| [ppo_hyperband.yaml](../examples/tuning/ppo_hyperband.yaml) | PPO with 4 training environments per trial, `HyperbandPruner` and settings of the agent |
| [sac_season.yaml](../examples/tuning/sac_season.yaml), [ppo_season.yaml](../examples/tuning/ppo_season.yaml) | SAC and PPO on the continuous environment over full heating seasons ([RL control](rl-control.md)) |

The default configuration
[scripts/config_rl_tuning.yaml](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/config_rl_tuning.yaml)
tunes PPO over the heating season.
