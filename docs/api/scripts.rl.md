# scripts/rl.py

Train and evaluate a stable-baselines3 or sb3-contrib agent.

The algorithm, its hyperparameters, the environment, the observation and action spaces of
the agent, and the training and evaluation settings are read from a YAML file (see
`scripts/config_rl.yaml` and `docs/controllers/rl.md`).

Usage:

```text
uv run python scripts/rl.py [--config scripts/config_rl.yaml]
uv run python scripts/rl.py --evaluate out/results/<name> [--model best|final]
```

Training writes in `out/results/<name>/`:

```text
config.yaml                             configuration of the run, with the defaults
model.zip, vecnormalize.pkl             agent at the end of the training
best_model.zip, best_vecnormalize.pkl   agent with the highest mean evaluation reward
progress.csv                            training log of stable-baselines3
evaluations.csv                         mean metrics of each evaluation
episode.csv                             first evaluation episode of the best agent
summary.json, episodes.csv              mean and per-episode metrics of that evaluation
```

`--evaluate` evaluates a saved agent with the evaluation settings of its configuration
and rewrites `episode.csv`, `summary.json` and `episodes.csv`.

Source: [scripts/rl.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rl.py)

**Contents**

- [Constants](#constants)
- [`AgentPolicy`](#agentpolicy)
  - [`reset`](#agentpolicyreset)
  - [`__call__`](#agentpolicy__call__)
- [`PeriodicEvaluation`](#periodicevaluation)
  - [`evaluate`](#periodicevaluationevaluate)
- [`ConsoleOutputFormat`](#consoleoutputformat)
  - [`write`](#consoleoutputformatwrite)
  - [`close`](#consoleoutputformatclose)
- [`load_config`](#load_config)
- [`complete_config`](#complete_config)
- [`get_algorithm`](#get_algorithm)
- [`build_algorithm_kwargs`](#build_algorithm_kwargs)
- [`make_environment`](#make_environment)
- [`action_interfaces`](#action_interfaces)
- [`make_agent_env`](#make_agent_env)
- [`resolve_action_interface`](#resolve_action_interface)
- [`make_training_env`](#make_training_env)
- [`evaluation_seeds`](#evaluation_seeds)
- [`new_run_dir`](#new_run_dir)
- [`train`](#train)
- [`evaluate`](#evaluate)
- [`main`](#main)

## Constants

| Name | Value | Description |
|---|---|---|
| `DEFAULT_CONFIG` |  | Configuration file used without --config |
| `DEFAULTS` |  | Default values of the configuration (sections and keys) |
| `LOGGED_METRICS` |  | Metrics of the evaluations written to the training log |

## Classes

### `AgentPolicy`

```python
class AgentPolicy(
    model: BaseAlgorithm,
    observation_map: Callable[[np.ndarray], np.ndarray],
    action_map: Callable[[Any], Any],
    vecnormalize: Optional[VecNormalize] = None,
    deterministic: bool = True,
)
```

Policy of a trained agent, as a function observation -> action of the environment.

It can be evaluated with `sinergym_lite.utils.evaluation.run_episode` and
`sinergym_lite.utils.evaluation.evaluate_policy`.

Create the policy.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `model` | `BaseAlgorithm` | Trained agent. |
| `observation_map` | `Callable[[np.ndarray], np.ndarray]` | Observation of the environment -> observation of the agent. |
| `action_map` | `Callable[[Any], Any]` | Action of the agent -> action of the environment. |
| `vecnormalize` | `Optional[VecNormalize]` | Observation normalisation of the agent. Defaults to None (no normalisation). |
| `deterministic` | `bool` | Use the deterministic action. Defaults to True. |

#### `AgentPolicy.reset`

```python
def reset() -> None
```

Reset the hidden state of recurrent policies (start of an episode).

#### `AgentPolicy.__call__`

```python
def __call__(observation: np.ndarray) -> Any
```

Select the action of the agent for an observation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `observation` | `np.ndarray` | Observation of the environment. |

**Returns** `Any`: Action of the environment.

### `PeriodicEvaluation`

```python
class PeriodicEvaluation(
    every: int,
    evaluate: Callable[[], Evaluation],
    run_dir: str,
    total_episodes: int,
    on_evaluation: Optional[EvaluationHook] = None,
)
```

Bases: `BaseCallback`

Evaluate the agent every `every` training episodes and save the best one.

Create the callback.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `every` | `int` | Training episodes between evaluations (0: no periodic evaluation). |
| `evaluate` | `Callable[[], Evaluation]` | Evaluates the current agent and returns the data of each episode, the mean metrics and the per-episode metrics (see `sinergym_lite.utils.evaluation.evaluate_policy`). |
| `run_dir` | `str` | Folder of the run. |
| `total_episodes` | `int` | Training episodes, used to estimate the remaining time. |
| `on_evaluation` | `Optional[EvaluationHook]` | Called after each periodic evaluation with the completed training episodes and the mean metrics; the training stops if it returns False. Defaults to None. |

#### `PeriodicEvaluation.evaluate`

```python
def evaluate() -> Dict[str, Any]
```

Run one evaluation, log it and save the agent if it is the best one so far.

**Returns** `Dict[str, Any]`: Mean metrics of the evaluation.

### `ConsoleOutputFormat`

```python
class ConsoleOutputFormat
```

Bases: `KVWriter`

stable-baselines3 log writer to the console.

Writes one coloured line per group of keys (`rollout`, `time`, `train`...).

#### `ConsoleOutputFormat.write`

```python
def write(
    key_values: Dict[str, Any],
    key_excluded: Dict[str, Tuple[str, ...]],
    step: int = 0,
) -> None
```

Write the numeric and text values of a log dump.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `key_values` | `Dict[str, Any]` | Logged values, keyed by `group/name`. |
| `key_excluded` | `Dict[str, Tuple[str, ...]]` | Output formats excluded for each key; keys excluded from `stdout` are not written. |
| `step` | `int` | Timestep of the dump. Defaults to 0. |

#### `ConsoleOutputFormat.close`

```python
def close() -> None
```

Close the writer (nothing to release).

## Functions

### `load_config`

```python
def load_config(path: str) -> Dict[str, Any]
```

Read a configuration file and fill in the default values.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `path` | `str` | YAML configuration file. |

**Returns** `Dict[str, Any]`: Configuration (see `complete_config`).

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the configuration is not valid (see `complete_config`). |

### `complete_config`

```python
def complete_config(
    loaded: Dict[str, Any],
    source: str = 'configuration',
) -> Dict[str, Any]
```

Fill in the default values of a configuration and check it.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `loaded` | `Dict[str, Any]` | Configuration read from a YAML file. |
| `source` | `str` | Name of the configuration in the error messages. Defaults to `'configuration'`. |

**Returns** `Dict[str, Any]`: Configuration with all the keys of `DEFAULTS`, `name` and `algorithm`.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If `algorithm` is missing, a key is unknown, `training.n_envs` is not a positive integer or `training.episodes` is not a multiple of it. |

### `get_algorithm`

```python
def get_algorithm(name: str) -> Type[BaseAlgorithm]
```

Return an algorithm class of stable-baselines3 or sb3-contrib by name.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `name` | `str` | Class name, e.g. `'PPO'`, `'SAC'` or `'QRDQN'`. |

**Returns** `Type[BaseAlgorithm]`: The class.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If no package defines it. |

### `build_algorithm_kwargs`

```python
def build_algorithm_kwargs(
    kwargs: Dict[str, Any],
    action_space: gym.Space,
) -> Dict[str, Any]
```

Convert the values of `algorithm_kwargs` that must be Python objects.

- `policy_kwargs.activation_fn`: name of a `torch.nn` module, e.g. `"ReLU"`.
- `policy_kwargs.optimizer_class`: name of a `torch.optim` class, e.g. `"Adam"`.
- `action_noise`: ``{type: NormalActionNoise \| OrnsteinUhlenbeckActionNoise,
  sigma: float}`, for `Box`` action spaces.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `kwargs` | `Dict[str, Any]` | `algorithm_kwargs` of the configuration. |
| `action_space` | `gym.Space` | Action space of the agent. |

**Returns** `Dict[str, Any]`: Keyword arguments of the algorithm.

### `make_environment`

```python
def make_environment(
    config: Dict[str, Any],
    name: str,
    evaluation: bool = False,
    show_progress: bool = True,
) -> gym.Env
```

Create the training or evaluation environment of a configuration.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Configuration. |
| `name` | `str` | Name of the environment (output folder). |
| `evaluation` | `bool` | Use the weather noise setting of the evaluation. Defaults to False. |
| `show_progress` | `bool` | Show a progress bar of each episode. Defaults to True. |

**Returns** `gym.Env`: Environment (registered environment and, if enabled, random setpoints).

### `action_interfaces`

```python
def action_interfaces(
    space: gym.Space,
) -> Dict[str, Optional[Callable[[gym.Env], gym.Env]]]
```

Action spaces that can be exposed to the agent for an environment action space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `space` | `gym.Space` | Action space of the environment. |

**Returns** `Dict[str, Optional[Callable[[gym.Env], gym.Env]]]`: `{interface: action wrapper}` in order of preference (None: the space is used as it is).

**Raises**

| Exception | Condition |
|---|---|
| `TypeError` | If the space is not `MultiDiscrete` or `Box`. |

### `make_agent_env`

```python
def make_agent_env(
    env: gym.Env,
    config: Dict[str, Any],
    interface: Optional[str] = None,
) -> Tuple[gym.Env, Callable[[np.ndarray], np.ndarray], Callable[[Any], Any]]
```

Wrap an environment with the observation and action spaces of the agent.

Observation: the variables of `agent.observation_variables` (all if null) and, if
`agent.datetime_encoding` is true and the date is observed, the sine/cosine encoding
of the date. Action: the interface `agent.action_space`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment. |
| `config` | `Dict[str, Any]` | Configuration. |
| `interface` | `Optional[str]` | Action interface. Defaults to `agent.action_space`. |

**Returns** `Tuple[gym.Env, Callable[[np.ndarray], np.ndarray], Callable[[Any], Any]]`: Wrapped environment, map from observations of `env` to observations of the agent, and map from actions of the agent to actions of `env`.

### `resolve_action_interface`

```python
def resolve_action_interface(config: Dict[str, Any], env: gym.Env) -> str
```

Select the action space exposed to the agent.

With `agent.action_space = "auto"`, the first interface of `action_interfaces`
supported by the algorithm is selected.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Configuration. |
| `env` | `gym.Env` | Environment. |

**Returns** `str`: Interface name.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the requested interface is not available for the environment or the algorithm supports none of the candidates. |

### `make_training_env`

```python
def make_training_env(config: Dict[str, Any], name: str) -> VecEnv
```

Create the vectorised training environment.

`training.n_envs` environments, each wrapped with the spaces of the agent
(`make_agent_env`) and `Monitor`. One environment runs in this process
(`DummyVecEnv`); several run in parallel, one per subprocess (`SubprocVecEnv`), named
`<name>-0`, `<name>-1`... and without progress bars.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Configuration, with the action interface resolved. |
| `name` | `str` | Name of the environment (output folder). |

**Returns** `VecEnv`: Training environment.

### `evaluation_seeds`

```python
def evaluation_seeds(config: Dict[str, Any]) -> List[int]
```

Seeds of the evaluation episodes.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Configuration. |

**Returns** `List[int]`: `evaluation.seed + i` for `i` in `range(evaluation.episodes)`.

### `new_run_dir`

```python
def new_run_dir(name: str) -> str
```

Create the folder of a new run, adding a numeric suffix if `name` is in use.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `name` | `str` | Run name. |

**Returns** `str`: Path of the created folder.

### `train`

```python
def train(
    config: Dict[str, Any],
    run_dir: Optional[str] = None,
    on_evaluation: Optional[EvaluationHook] = None,
    show_results: bool = True,
) -> Dict[str, Any]
```

Train an agent, evaluate it periodically and save the results.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `config` | `Dict[str, Any]` | Configuration (see `load_config`). |
| `run_dir` | `Optional[str]` | Folder of the run. Defaults to a new folder `RESULTS_DIR/<name>` (see `new_run_dir`), whose name is also used for the environments; with a given folder, `name` is used. |
| `on_evaluation` | `Optional[EvaluationHook]` | Called after each periodic evaluation with the completed training episodes and the mean metrics; the training stops if it returns False. Defaults to None. |
| `show_results` | `bool` | Print the metrics of the best agent and the plot commands at the end. Defaults to True. |

**Returns** `Dict[str, Any]`: Mean metrics of the evaluation of the best agent, with `training_episodes` and `training_timesteps`.

### `evaluate`

```python
def evaluate(run_dir: str, model_name: str) -> None
```

Evaluate a saved agent and save the results.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run_dir` | `str` | Folder of a training run. |
| `model_name` | `str` | `'best'` or `'final'`. |

### `main`

```python
def main() -> None
```

Read the command-line arguments and train an agent or evaluate a saved one.
