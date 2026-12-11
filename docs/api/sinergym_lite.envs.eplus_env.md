# sinergym_lite.envs.eplus_env

Gymnasium environment backed by an EnergyPlus simulation.

Source: [sinergym_lite/envs/eplus_env.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/envs/eplus_env.py)

**Contents**

- [`EplusEnv`](#eplusenv)
  - [`reset`](#eplusenvreset)
  - [`step`](#eplusenvstep)
  - [`close`](#eplusenvclose)
  - [`update_context`](#eplusenvupdate_context)
  - [`action_space`](#eplusenvaction_space)
  - [`observation_space`](#eplusenvobservation_space)
  - [`is_running`](#eplusenvis_running)
  - [`runperiod`](#eplusenvrunperiod)
  - [`episode_length`](#eplusenvepisode_length)
  - [`timestep_per_episode`](#eplusenvtimestep_per_episode)
  - [`step_size`](#eplusenvstep_size)
  - [`simulation_step_size`](#eplusenvsimulation_step_size)
  - [`zone_names`](#eplusenvzone_names)
  - [`workspace_path`](#eplusenvworkspace_path)
  - [`episode_path`](#eplusenvepisode_path)
  - [`building_path`](#eplusenvbuilding_path)
  - [`weather_path`](#eplusenvweather_path)

## Classes

### `EplusEnv`

```python
class EplusEnv(
    building_file: str,
    weather_files: Union[str, List[str]],
    action_space: gym.spaces.Box = gym.spaces.Box(low=0, high=0, shape=(0,), dtype=np.float32),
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
    show_progress: bool = True,
)
```

Bases: `gym.Env`

Gymnasium environment where each episode is one EnergyPlus run.

`reset` prepares the episode folder (building model and weather file) and starts
EnergyPlus in a background thread; `step` applies one action during one control step
and returns the observation at its end.

The simulation step is set by the building model (`timesteps_per_hour`) and the
control step by `actions_per_hour`: each action is held during
`simulation_steps_per_action` simulation steps. The observation and the reward of a
control step are those of its last simulation step; the observations and rewards of
every simulation step are returned in `info['substeps']`.

Observations are `float32` arrays ordered as `observation_variables` (time
variables, then output variables, then meters). Actions are ordered as
`action_variables`.

Create the building model, the EnergyPlus simulator and the spaces.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `building_file` | `str` | epJSON file name in `sinergym_lite/data/buildings` (or a path). |
| `weather_files` | `Union[str, List[str]]` | EPW file name(s) in `sinergym_lite/data/weather`. With a list, one file is sampled per episode. |
| `action_space` | `gym.spaces.Box` | Action space; one dimension per actuator. Defaults to an empty space (no control). |
| `time_variables` | `List[str]` | EnergyPlus `api.exchange` time methods to observe (e.g. `'month'`, `'hour'`). Defaults to []. |
| `variables` | `Dict[str, Tuple[str, str]]` | Output variables to observe: `{name: (EnergyPlus variable, key)}`. Defaults to {}. |
| `meters` | `Dict[str, str]` | Meters to observe: `{name: EnergyPlus meter}`. Defaults to {}. |
| `actuators` | `Dict[str, Tuple[str, str, str]]` | Actuators controlled by the agent: `{name: (component type, control type, actuator key)}`. Defaults to {}. |
| `context` | `Dict[str, Tuple[str, str, str]]` | Actuators not controlled by the agent that can be changed during the episode with `update_context`, with the same format as `actuators`. Defaults to {}. |
| `initial_context` | `Optional[List[float]]` | Context values applied at every reset. Defaults to None. |
| `weather_variability` | `Optional[WeatherVariability]` | Ornstein-Uhlenbeck noise added to EPW columns at every reset: `{column: (sigma, mu, tau)}`, `{column: (sigma, mu, tau, (min, max))}` or `{column: {'sigma', 'tau', 'mu', 'mode', 'range', 'group'}}` (see `parse_weather_variability`). Defaults to None (no noise). |
| `actions_per_hour` | `Optional[int]` | Agent actions per hour. It must divide the simulation steps per hour of the building model. Defaults to None (one action per simulation step). |
| `reward` | `Type[BaseReward]` | Reward class. Defaults to LinearReward. |
| `reward_kwargs` | `Dict[str, Any]` | Arguments of the reward class. Defaults to {}. |
| `max_ep_store` | `int` | Number of most recent episode folders kept on disk. Defaults to 10. |
| `env_name` | `str` | Name of the environment and of its output folder. Defaults to `'eplus-env-v1'`. |
| `building_config` | `Optional[Dict[str, Any]]` | Changes applied to the building model, e.g. `{'runperiod': [d, m, y, d, m, y], 'timesteps_per_hour': 4}`. Defaults to None. |
| `seed` | `Optional[int]` | Seed of the random generator (weather selection, weather noise and wrappers that use `np_random`). `reset(seed=...)` reseeds it. Defaults to None. |
| `show_progress` | `bool` | Show a progress bar of each episode in the terminal. Defaults to True. |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the arguments are not consistent (see `_check_eplus_env`). |

#### `EplusEnv.reset`

```python
def reset(
    seed: Optional[int] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]
```

Stop the running episode (if any) and start a new one.

The first observation is taken at the end of the first control step, simulated
with the actuator values of the building model.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `seed` | `Optional[int]` | Seed of the random generator. Defaults to None (the generator continues its sequence). |
| `options` | `Optional[Dict[str, Any]]` | `weather_variability` and/or `initial_context` for this episode; the keys left out take the constructor values (`{'weather_variability': None}` disables the weather noise of the episode). Defaults to None (the constructor values). |

**Returns** `Tuple[np.ndarray, Dict[str, Any]]`: First observation and info dict.

**Raises**

| Exception | Condition |
|---|---|
| `RuntimeError` | If EnergyPlus stops or does not answer before the first observation. |

#### `EplusEnv.step`

```python
def step(action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]
```

Apply an action during one control step.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `np.ndarray` | Action contained in `action_space`. |

**Returns** `Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]`: Observation at the end of the control step, reward, terminated (always False), truncated (True when the run period is over) and info. The reward is the one of the last simulation step. `info` contains the date, `action`, `timestep` (control steps since reset), `simulation_timestep` (simulation steps since the start of the episode), the reward terms of the last simulation step and `substeps`: one dict per simulation step with `simulation_timestep`, `observation`, `reward` and the reward terms. When the run period is over, no simulation step is run: the last observation is returned again and `substeps` is empty.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the action is not in the action space. |
| `RuntimeError` | If EnergyPlus failed. |

#### `EplusEnv.close`

```python
def close() -> None
```

Stop the running episode.

#### `EplusEnv.update_context`

```python
def update_context(
    context_values: Union[np.ndarray, List[float], Dict[str, float]],
) -> None
```

Set the value of the context actuators.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `context_values` | `Union[np.ndarray, List[float], Dict[str, float]]` | One value per context variable, in the order of `context_variables`, or a dict `{name: value}` that updates only some of them (requires a previous full update or `initial_context`). |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If a partial update is requested before any full update. |

#### `EplusEnv.action_space`

```python
EplusEnv.action_space  # property -> gym.spaces.Space[Any]
```

Action space of the environment.

**Returns** `gym.spaces.Space[Any]`: Action space, one dimension per actuator.

#### `EplusEnv.observation_space`

```python
EplusEnv.observation_space  # property -> gym.spaces.Space[Any]
```

Observation space of the environment.

**Returns** `gym.spaces.Space[Any]`: `Box` with one dimension per observation variable.

#### `EplusEnv.is_running`

```python
EplusEnv.is_running  # property -> bool
```

Whether an EnergyPlus episode is running.

**Returns** `bool`: True while the simulation thread of the episode is running.

#### `EplusEnv.runperiod`

```python
EplusEnv.runperiod  # property -> Dict[str, int]
```

Run period of an episode.

**Returns** `Dict[str, int]`: Start and end dates, start weekday and simulation steps per hour (see `get_eplus_runperiod`).

#### `EplusEnv.episode_length`

```python
EplusEnv.episode_length  # property -> float
```

Length of an episode.

**Returns** `float`: Episode length [s].

#### `EplusEnv.timestep_per_episode`

```python
EplusEnv.timestep_per_episode  # property -> int
```

Number of control steps of an episode.

The first control step is simulated by `reset`, so an episode has
`timestep_per_episode - 1` transitions.

**Returns** `int`: Control steps per episode.

#### `EplusEnv.step_size`

```python
EplusEnv.step_size  # property -> float
```

Length of a control step.

**Returns** `float`: Control step [s].

#### `EplusEnv.simulation_step_size`

```python
EplusEnv.simulation_step_size  # property -> float
```

Length of a simulation step.

**Returns** `float`: Simulation step [s].

#### `EplusEnv.zone_names`

```python
EplusEnv.zone_names  # property -> List[str]
```

Thermal zones of the building.

**Returns** `List[str]`: Names of the `Zone` objects of the building model.

#### `EplusEnv.workspace_path`

```python
EplusEnv.workspace_path  # property -> str
```

Output folder of the environment.

**Returns** `str`: Path of the `<env_name>-res<N>` folder.

#### `EplusEnv.episode_path`

```python
EplusEnv.episode_path  # property -> Optional[str]
```

Folder of the current episode.

**Returns** `Optional[str]`: Path of the `episode-<N>` folder ('' before the first reset).

#### `EplusEnv.building_path`

```python
EplusEnv.building_path  # property -> str
```

Source building model.

**Returns** `str`: Path of the epJSON file the environment was created from (the model of each episode is written to the episode folder).

#### `EplusEnv.weather_path`

```python
EplusEnv.weather_path  # property -> str
```

Weather file of the current episode, before weather noise.

**Returns** `str`: Path of the EPW file drawn for the current episode.
