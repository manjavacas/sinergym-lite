# sinergym_lite.utils.evaluation

Run episodes of the hp_hf_heating_residential environments, compute metrics and save results.

A run is stored in `RESULTS_DIR/<name>/` with:

- `episode.csv`: one row per simulation step of the first episode (see `run_episode`).
- `summary.json`: metrics, averaged over the episodes (see `summarize` and
  `aggregate`).
- `episodes.csv`: metrics of each episode, with its seed.

Source: [sinergym_lite/utils/evaluation.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/evaluation.py)

**Contents**

- [Constants](#constants)
- [`make_env`](#make_env)
- [`run_episode`](#run_episode)
- [`comfort_bounds`](#comfort_bounds)
- [`control_step_rewards`](#control_step_rewards)
- [`compressor_starts`](#compressor_starts)
- [`summarize`](#summarize)
- [`aggregate`](#aggregate)
- [`evaluate_policy`](#evaluate_policy)
- [`save_run`](#save_run)
- [`load_run`](#load_run)
- [`log_episode`](#log_episode)
- [`print_summaries`](#print_summaries)
- [`describe_runperiod`](#describe_runperiod)
- [`describe_seeds`](#describe_seeds)
- [`print_header`](#print_header)
- [`plot_commands`](#plot_commands)
- [`print_results`](#print_results)

## Constants

| Name | Value | Description |
|---|---|---|
| `RESULTS_DIR` | `os.path.join(OUTPUT_DIR, 'results')` | Folder of the runs saved by the scripts (one sub-folder per run) |
| `ENV_ID` | `'Eplus-hp_hf_heating_residential-stockholm-discrete-v1'` | Environment evaluated by default |
| `ZONES` | `('living', 'kitchen', 'bed1', 'bed2', 'bed3')` | Zones with an agent-controlled circuit, in the order of the valves of the action |
| `BATHROOMS` | `('bath', 'bath2', 'bath3')` | Zones with a thermostat-controlled circuit |
| `PUMPS` |  | Electric power of the pumps: heating water loop and heat pump loop |
| `BUFFER_VOLUME` | `200.0` | Water volume [L] that the heat pump heats in its on/off cycles: the buffer tank |
| `CYCLE_TEMPERATURE_SWING` | `5.0` | Temperature swing [K] of the buffer tank in each on/off cycle of the heat pump |
| `WATER_HEAT_CAPACITY` | `4186.0` | Volumetric heat capacity of water [J/(L K)] |
| `COMFORT` | `(19.0, 21.0)` | Comfort range of the air temperature [C], used when the data has no comfort columns |
| `INFO_KEYS` |  | Reward terms added to each row of the episode data |
| `EVAL_SEED`, `EVAL_EPISODES` | `1000`, `3` | Evaluation protocol of the scripts: episode i uses the seed EVAL_SEED + i |

## Functions

### `make_env`

```python
def make_env(
    env_id: str = ENV_ID,
    env_name: Optional[str] = None,
    runperiod: Optional[Sequence[int]] = None,
    weather_noise: bool = True,
    simulation_steps_per_hour: Optional[int] = None,
    actions_per_hour: Optional[int] = None,
    reward: Optional[Union[str, type]] = None,
    reward_kwargs: Optional[Dict[str, Any]] = None,
    random_setpoints: Union[bool, Dict[str, Any], None] = None,
    show_progress: bool = True,
) -> gym.Env
```

Create a registered environment, optionally with other settings.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env_id` | `str` | Environment id. Defaults to `ENV_ID`. |
| `env_name` | `Optional[str]` | Name of the environment and of its output folder. Defaults to the registered one. |
| `runperiod` | `Optional[Sequence[int]]` | `(start_day, start_month, start_year, end_day, end_month, end_year)`. Defaults to the registered one. |
| `weather_noise` | `bool` | Apply the registered weather noise. Defaults to True. |
| `simulation_steps_per_hour` | `Optional[int]` | Simulation steps per hour. Defaults to the registered value. |
| `actions_per_hour` | `Optional[int]` | Agent actions per hour. Defaults to the registered value. |
| `reward` | `Optional[Union[str, type]]` | Reward class, or its path `'module:Class'`. Defaults to the registered one. |
| `reward_kwargs` | `Optional[Dict[str, Any]]` | Arguments that replace some of the registered reward arguments. Defaults to None. |
| `random_setpoints` | `Union[bool, Dict[str, Any], None]` | Wrap the environment with `RandomSetpoints`: True (default arguments) or a dict of arguments. Defaults to None (fixed comfort range). |
| `show_progress` | `bool` | Show a progress bar of each episode in the terminal. Defaults to True. |

**Returns** `gym.Env`: The environment.

### `run_episode`

```python
def run_episode(
    env: gym.Env,
    policy: Callable[[np.ndarray], Any],
    seed: Optional[int] = None,
) -> pd.DataFrame
```

Run one episode and return its data, one row per simulation step.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment, created with `gym.make` or `make_env`. |
| `policy` | `Callable[[np.ndarray], Any]` | Function observation -> action. It receives the observations of `env` and returns actions of `env.action_space`. Its `reset` method, if any, is called before the episode. |
| `seed` | `Optional[int]` | Seed of `env.reset`. Defaults to None. |

**Returns** `pd.DataFrame`: One row per simulation step, indexed by the date and time at the end of the step. Columns: the observation of the simulator at the end of the step (`observation_variables` of the unwrapped environment), the actuator values applied during the step (`action_variables`), `reward` and the reward terms (`INFO_KEYS`) of the step, and the comfort range of each temperature variable of the reward (`<variable>_comfort_low` and `<variable>_comfort_high`). `attrs` holds `step_size` (simulation step [s]), `control_step_size` [s], `seed` and `run_time` [s].

### `comfort_bounds`

```python
def comfort_bounds(
    data: pd.DataFrame,
    zones: Sequence[str] = ZONES,
    default: Tuple[float, float] = COMFORT,
) -> Tuple[np.ndarray, np.ndarray]
```

Lower and upper comfort bounds of the air temperature of each zone and step.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `data` | `pd.DataFrame` | Episode data. |
| `zones` | `Sequence[str]` | Zones. Defaults to `ZONES`. |
| `default` | `Tuple[float, float]` | Range used when the data has no comfort columns. Defaults to `COMFORT`. |

**Returns** `Tuple[np.ndarray, np.ndarray]`: Arrays of shape (steps, zones) with the bounds.

### `control_step_rewards`

```python
def control_step_rewards(
    data: pd.DataFrame,
    step_size: Optional[float] = None,
    control_step_size: Optional[float] = None,
) -> pd.Series
```

Reward of each control step: the one of its last simulation step.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `data` | `pd.DataFrame` | Episode data (one row per simulation step) returned by `run_episode` or read with `load_run`. |
| `step_size` | `Optional[float]` | Simulation step [s]. Defaults to `data.attrs['step_size']`. |
| `control_step_size` | `Optional[float]` | Control step [s]. Defaults to `data.attrs['control_step_size']`, or the simulation step if missing. |

**Returns** `pd.Series`: Reward of each control step, indexed by the date of its end.

### `compressor_starts`

```python
def compressor_starts(
    data: pd.DataFrame,
    step_size: Optional[float] = None,
    volume: float = BUFFER_VOLUME,
    swing: float = CYCLE_TEMPERATURE_SWING,
) -> pd.Series
```

Estimate the compressor starts of the heat pump in each simulation step.

Below its minimum part-load ratio, EnergyPlus runs the heat pump in on/off cycles within
the step and reports the fraction of the step with the compressor on
(`heat_pump_cycling_ratio`, `r`). Each cycle heats `volume` litres of water by
`swing` kelvin at the net rate `P - Q` and lets them cool at the rate `Q`, where
`Q` is the heat delivered (`heat_pump_heating_rate`) and `P = Q / r` the output
while running, so a step of `dt` seconds has `r (1 - r) P dt / (c volume swing)`
cycles (`c` = `WATER_HEAT_CAPACITY`). A step in which the heat pump runs without
cycling after a step off adds one start.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `data` | `pd.DataFrame` | Episode data (one row per simulation step) returned by `run_episode` or read with `load_run`, with the columns `heat_pump_cycling_ratio`, `heat_pump_heating_rate` and `heat_pump_part_load_ratio`. |
| `step_size` | `Optional[float]` | Simulation step [s]. Defaults to `data.attrs['step_size']`. |
| `volume` | `float` | Water volume heated in each cycle [L]. Defaults to `BUFFER_VOLUME`. |
| `swing` | `float` | Temperature swing of the water in each cycle [K]. Defaults to `CYCLE_TEMPERATURE_SWING`. |

**Returns** `pd.Series`: Estimated starts of each step (not an integer).

### `summarize`

```python
def summarize(
    data: pd.DataFrame,
    step_size: Optional[float] = None,
    control_step_size: Optional[float] = None,
    zones: Sequence[str] = ZONES,
) -> Dict[str, Any]
```

Compute the metrics of an episode.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `data` | `pd.DataFrame` | Episode data returned by `run_episode` or read with `load_run`. |
| `step_size` | `Optional[float]` | Simulation step [s] (time between rows). Defaults to `data.attrs['step_size']`. |
| `control_step_size` | `Optional[float]` | Control step [s]. Defaults to `data.attrs['control_step_size']`. |
| `zones` | `Sequence[str]` | Zones evaluated for comfort. Defaults to `ZONES`. |

**Returns** `Dict[str, Any]`: Metrics. Energies in kWh, temperatures in C, percentages of the simulation steps, `pump_electricity_kWh` = electricity of the pumps in `PUMPS` found in the data, `heat_pump_cycling_%` = steps with the heat pump cycling below its minimum part-load ratio and `heat_pump_starts` = estimated compressor starts (`compressor_starts`), both None without `heat_pump_cycling_ratio`, `violation_Kh` = sum over zones and steps of the distance to the comfort range (see `comfort_bounds`) multiplied by the step length in hours, and `reward` = sum of the rewards of the control steps (`control_step_rewards`).

### `aggregate`

```python
def aggregate(summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]
```

Combine the metrics of several episodes.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `summaries` | `Sequence[Dict[str, Any]]` | Metrics of each episode (`summarize`). |

**Returns** `Dict[str, Any]`: Mean of each numeric metric (rounded to 2 decimals) and the value of the first episode for the other ones and for the metrics equal in all episodes, plus `episodes` (number of episodes) and `reward_std` (standard deviation of the reward over the episodes).

### `evaluate_policy`

```python
def evaluate_policy(
    env: gym.Env,
    policy: Callable[[np.ndarray], Any],
    seeds: Sequence[int],
) -> Tuple[List[pd.DataFrame], Dict[str, Any], pd.DataFrame]
```

Run one episode per seed.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment. |
| `policy` | `Callable[[np.ndarray], Any]` | Policy (see `run_episode`). |
| `seeds` | `Sequence[int]` | Seed of each episode. |

**Returns** `Tuple[List[pd.DataFrame], Dict[str, Any], pd.DataFrame]`: Data of each episode, metrics averaged over the episodes (`aggregate`, with `seeds`) and a table with the metrics of each episode (one row per seed).

### `save_run`

```python
def save_run(
    run_dir: str,
    data: pd.DataFrame,
    summary: Dict[str, Any],
    episodes: Optional[pd.DataFrame] = None,
) -> None
```

Write `episode.csv`, `summary.json` and `episodes.csv` in a run folder.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run_dir` | `str` | Folder of the run, usually `RESULTS_DIR/<name>`. The folder name is stored as `name` in `summary.json`. |
| `data` | `pd.DataFrame` | Data of one episode. |
| `summary` | `Dict[str, Any]` | Metrics. |
| `episodes` | `Optional[pd.DataFrame]` | Metrics of each episode. Defaults to None (no `episodes.csv`). |

### `load_run`

```python
def load_run(run_dir: str) -> Tuple[pd.DataFrame, Dict[str, Any]]
```

Read the episode data and the metrics of a run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run_dir` | `str` | Folder of the run. |

**Returns** `Tuple[pd.DataFrame, Dict[str, Any]]`: Episode data (indexed by date and time) and metrics.

### `log_episode`

```python
def log_episode(
    title: str,
    summary: Dict[str, Any],
    run_time: Optional[float] = None,
    note: str = '',
) -> None
```

Log the main metrics of an episode or an evaluation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `title` | `str` | Text before the metrics, e.g. `'Episode 1/3 (seed 1000)'`. |
| `summary` | `Dict[str, Any]` | Metrics (see `summarize` and `aggregate`). |
| `run_time` | `Optional[float]` | Run time [s], shown if given. Defaults to None. |
| `note` | `str` | Text added at the end. Defaults to `''`. |

### `print_summaries`

```python
def print_summaries(summaries: Sequence[Dict[str, Any]]) -> None
```

Print metrics side by side, one column per run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `summaries` | `Sequence[Dict[str, Any]]` | Metrics with a `name` key. |

### `describe_runperiod`

```python
def describe_runperiod(runperiod: Optional[Sequence[int]]) -> str
```

Text of a run period: `'2023-01-01 to 2023-01-31'`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `runperiod` | `Optional[Sequence[int]]` | `[D, M, Y, D, M, Y]`, or None for the run period of the building model. |

**Returns** `str`: Start and end dates, or `'heating season'` if `runperiod` is empty.

### `describe_seeds`

```python
def describe_seeds(seeds: Sequence[int]) -> str
```

Text of a list of episode seeds: `'3 episodes, seeds 1000-1002'`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `seeds` | `Sequence[int]` | Consecutive seeds. |

**Returns** `str`: Description.

### `print_header`

```python
def print_header(title: str, settings: Dict[str, Any]) -> None
```

Print the title and the settings of a run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `title` | `str` | Title. |
| `settings` | `Dict[str, Any]` | Settings, printed as `key  value` lines. |

### `plot_commands`

```python
def plot_commands(
    run_dir: str,
    results_dir: Optional[str] = None,
    reference: str = 'rbc',
) -> Dict[str, str]
```

Commands of `scripts/plot_control.py` and `scripts/plot_stats.py` that plot a run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run_dir` | `str` | Folder of the run. |
| `results_dir` | `Optional[str]` | Folder of the runs. Defaults to `RESULTS_DIR`. |
| `reference` | `str` | Reference run of the comparison. Defaults to `'rbc'`. |

**Returns** `Dict[str, str]`: Description and command: the run in detail, the run compared with the reference run (if the reference run exists and is another run) and all the runs.

### `print_results`

```python
def print_results(summaries: Sequence[Dict[str, Any]], run_dir: str) -> None
```

Print the metrics of a run (see `print_summaries`), its results folder and the
commands that plot it (see `plot_commands`).

**Arguments**

| Name | Type | Description |
|---|---|---|
| `summaries` | `Sequence[Dict[str, Any]]` | Metrics with a `name` key. |
| `run_dir` | `str` | Results folder. |
