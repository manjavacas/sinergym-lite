# sinergym_lite.config.modeling

Building model, weather and output folder management for the sinergym-lite environments.

Defines `ModelJSON`, which prepares the epJSON model and EPW weather file of each episode.

Source: [sinergym_lite/config/modeling.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/config/modeling.py)

**Contents**

- [`ModelJSON`](#modeljson)
  - [`adapt_building_to_epw`](#modeljsonadapt_building_to_epw)
  - [`adapt_building_to_variables`](#modeljsonadapt_building_to_variables)
  - [`adapt_building_to_meters`](#modeljsonadapt_building_to_meters)
  - [`adapt_building_to_config`](#modeljsonadapt_building_to_config)
  - [`save_building_model`](#modeljsonsave_building_model)
  - [`update_weather_path`](#modeljsonupdate_weather_path)
  - [`apply_weather_variability`](#modeljsonapply_weather_variability)
  - [`get_schedulers`](#modeljsonget_schedulers)
  - [`get_eplus_runperiod`](#modeljsonget_eplus_runperiod)
  - [`get_runperiod_len`](#modeljsonget_runperiod_len)
  - [`set_episode_working_dir`](#modeljsonset_episode_working_dir)
  - [`building_path`](#modeljsonbuilding_path)
  - [`weather_path`](#modeljsonweather_path)
  - [`ddy_path`](#modeljsonddy_path)
  - [`idd_path`](#modeljsonidd_path)

## Classes

### `ModelJSON`

```python
class ModelJSON(
    env_name: str,
    json_file: str,
    weather_files: Union[str, List[str]],
    variables: Dict[str, Tuple[str, str]],
    meters: Dict[str, str],
    max_ep_store: int,
    building_config: Optional[Dict[str, Any]] = None,
    np_random: Optional[np.random.Generator] = None,
)
```

Bases: `object`

epJSON building model, weather data and output folders of an environment.

Adapts the model to the weather location, the configured variables and meters and
`building_config`, and writes the model and weather files of each episode in its own folder.

**Attributes**

| Name | Type | Description |
|---|---|---|
| `building` | `dict` | Building model loaded from the epJSON file, modified in place. |
| `building_config` | `Optional[Dict[str, Any]]` | Extra model configuration (see `__init__`). |
| `weather_files` | `List[str]` | Candidate weather files; one is drawn at random per episode. |
| `ddy_model` | `IDF` | eppy model of the DDY file of the current weather. |
| `weather_data` | `Weather` | EPW data of the current weather. |
| `weather_variability_config` | `Optional[dict]` | Noise parameters per EPW column, `(sigma, mu, tau[, var_range])`, of the last episode with noise, or None. |
| `workspace_path` | `str` | Output folder of the environment. |
| `episode_path` | `str` | Output folder of the current episode ('' before the first one). |
| `max_ep_store` | `int` | Number of episode folders kept in the workspace. |
| `zone_names` | `List[str]` | Names of the zones of the building. |
| `schedulers` | `dict` | Schedules of the model and the objects that use them. |
| `runperiod` | `Dict[str, int]` | Run period of an episode (see `get_eplus_runperiod`). |
| `episode_length` | `float` | Episode length in seconds. |
| `step_size` | `float` | Simulation time step in seconds. |
| `timestep_per_episode` | `int` | Number of time steps in an episode. |
| `np_random` | `np.random.Generator` | Random generator for weather selection and noise. |

Load the building and weather files, create the workspace folder and adapt the model.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env_name` | `str` | Environment name, used as prefix of the workspace folder. |
| `json_file` | `str` | Path of the epJSON file, or file name in the package `data/buildings` folder. |
| `weather_files` | `Union[str, List[str]]` | EPW file name(s) in the package `data/weather` folder, or absolute paths. One is drawn at random for each episode. A DDY file with the same base name must exist next to each EPW file. |
| `variables` | `Dict[str, Tuple[str, str]]` | Output:Variable objects to request, as `{custom name: (EnergyPlus variable name, key value)}`. |
| `meters` | `Dict[str, str]` | Output:Meter objects to request, as `{custom name: EnergyPlus meter name}`. |
| `max_ep_store` | `int` | Number of episode folders kept in the workspace. |
| `building_config` | `Optional[Dict[str, Any]]` | Extra model configuration. Accepted keys: `timesteps_per_hour` (int >= 1): simulation time steps per hour. `runperiod` (tuple or list of 6 ints): `(start_day, start_month, start_year, end_day, end_month, end_year)`; the start weekday follows from the start date. Other keys are logged and ignored. Defaults to None. |
| `np_random` | `Optional[np.random.Generator]` | Random generator for weather selection and noise. Defaults to None (a new default generator). |

**Raises**

| Exception | Condition |
|---|---|
| `KeyError` | If the `EPLUS_PATH` environment variable is not set. |
| `FileNotFoundError` | If a weather file does not exist. |
| `TypeError` | If `runperiod` is not a tuple or list. |
| `ValueError` | If `timesteps_per_hour` is lower than 1 or `runperiod` does not have 6 elements. |

#### `ModelJSON.adapt_building_to_epw`

```python
def adapt_building_to_epw(
    summerday: str = 'Ann Clg .4% Condns DB=>MWB',
    winterday: str = 'Ann Htg 99.6% Condns DB',
) -> None
```

Set the model location and design days from the DDY file of the current weather.

Replaces `Site:Location` and `SizingPeriod:DesignDay` with the DDY location and the
two selected design days.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `summerday` | `str` | Text contained in the name of the summer design day. Defaults to 'Ann Clg .4% Condns DB=>MWB'. |
| `winterday` | `str` | Text contained in the name of the winter design day. Defaults to 'Ann Htg 99.6% Condns DB'. |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If no DDY design day matches `summerday` or `winterday`. |

#### `ModelJSON.adapt_building_to_variables`

```python
def adapt_building_to_variables() -> None
```

Replace the model Output:Variable objects with the configured variables.

Every variable is reported at each simulation time step.

#### `ModelJSON.adapt_building_to_meters`

```python
def adapt_building_to_meters() -> None
```

Replace the model Output:Meter objects with the configured meters.

Every meter is reported at each simulation time step.

#### `ModelJSON.adapt_building_to_config`

```python
def adapt_building_to_config() -> None
```

Apply `building_config` (time steps per hour and run period) to the model.

When `runperiod` is set, the start weekday of the model is derived from the start
date and `runperiod`, `episode_length`, `step_size` and `timestep_per_episode`
are recomputed.

#### `ModelJSON.save_building_model`

```python
def save_building_model() -> str
```

Write the current building model as epJSON in the episode folder.

**Returns** `str`: Path of the written epJSON file.

**Raises**

| Exception | Condition |
|---|---|
| `RuntimeError` | If the episode folder has not been created. |
| `OSError` | If the file cannot be written. |

#### `ModelJSON.update_weather_path`

```python
def update_weather_path() -> None
```

Draw a weather file at random and load its EPW data and DDY model.

The building model is not modified; `adapt_building_to_epw` applies the new location
and design days.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If there are no weather files. |
| `FileNotFoundError` | If the selected weather file does not exist. |

#### `ModelJSON.apply_weather_variability`

```python
def apply_weather_variability(
    weather_variability: Optional[Dict[str, Tuple[Union[float, Tuple[float, float]], Union[float, Tuple[float, float]], Union[float, Tuple[float, float]], Optional[Tuple[float, float]]]]] = None,
) -> str
```

Write the episode EPW file, adding Ornstein-Uhlenbeck noise if configured.

`weather_variability` maps EPW columns (e.g. 'Dry Bulb Temperature') to
`(sigma, mu, tau[, var_range])` (tuples or lists). sigma, mu and tau are numbers or
`(low, high)` pairs from which a value is drawn uniformly for the episode; the
optional `var_range` is a `(min, max)` clipping range. The resulting parameters are
stored in `weather_variability_config`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `weather_variability` | `Optional[Dict[str, Tuple]]` | Noise parameters per EPW column. Defaults to None (the weather is written without noise). |

**Returns** `str`: Path of the EPW file written in the episode folder, with the suffix '_OU_Noise' when noise is applied.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If sigma, mu or tau is neither a number nor a (low, high) pair. |

#### `ModelJSON.get_schedulers`

```python
def get_schedulers() -> Dict[str, Dict[str, Union[str, Dict[str, str]]]]
```

Collect the Schedule:Compact and Schedule:Year objects and where they are used.

**Returns** `Dict[str, Dict[str, Union[str, Dict[str, str]]]]`: For each schedule name, its 'Type' (schedule type limits name, or None) and, for each object that references it, `{object name: {'field_name': ..., 'table_name': ...}}`.

#### `ModelJSON.get_eplus_runperiod`

```python
def get_eplus_runperiod() -> Dict[str, int]
```

Read the run period and the time steps per hour from the model.

**Returns** `Dict[str, int]`: Keys 'start_day', 'start_month', 'start_year', 'end_day', 'end_month', 'end_year', 'start_weekday' (encoded with `WEEKDAY_ENCODING`) and 'n_steps_per_hour'. Missing years default to `YEAR`.

#### `ModelJSON.get_runperiod_len`

```python
def get_runperiod_len() -> float
```

Return the length of `runperiod`, from 00:00 of the start day to 24:00 of the end day.

**Returns** `float`: Run period length in seconds.

#### `ModelJSON.set_episode_working_dir`

```python
def set_episode_working_dir() -> str
```

Create the next `episode-<N>` folder in the workspace and set it as `episode_path`.

Only the last `max_ep_store` episode folders are kept.

**Returns** `str`: Path of the created episode folder.

#### `ModelJSON.building_path`

```python
ModelJSON.building_path  # property -> str
```

Path of the source epJSON building file.

**Returns** `str`: Path of the epJSON file given to the constructor (or found in the package `data/buildings` folder).

#### `ModelJSON.weather_path`

```python
ModelJSON.weather_path  # property -> str
```

Path of the current EPW weather file.

**Returns** `str`: Path of the EPW file drawn for the current episode (without noise).

#### `ModelJSON.ddy_path`

```python
ModelJSON.ddy_path  # property -> Optional[str]
```

Path of the DDY file of the current weather.

**Returns** `Optional[str]`: Path of the DDY file next to the current EPW file.

#### `ModelJSON.idd_path`

```python
ModelJSON.idd_path  # property -> Optional[str]
```

Path of the EnergyPlus IDD file.

**Returns** `Optional[str]`: Path of `Energy+.idd` in the `EPLUS_PATH` folder.
