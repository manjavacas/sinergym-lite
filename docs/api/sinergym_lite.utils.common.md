# sinergym_lite.utils.common

Helper functions: dynamic imports, dates, weather noise and YAML configuration parsing.

Source: [sinergym_lite/utils/common.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/common.py)

**Contents**

- [`import_from_path`](#import_from_path)
- [`get_delta_seconds`](#get_delta_seconds)
- [`eppy_element_to_dict`](#eppy_element_to_dict)
- [`ornstein_uhlenbeck_process`](#ornstein_uhlenbeck_process)
- [`parse_variables_settings`](#parse_variables_settings)
- [`parse_meters_settings`](#parse_meters_settings)
- [`parse_actuators_settings`](#parse_actuators_settings)
- [`parse_space`](#parse_space)
- [`parse_action_spaces`](#parse_action_spaces)
- [`convert_conf_to_env_parameters`](#convert_conf_to_env_parameters)

## Functions

### `import_from_path`

```python
def import_from_path(dotted_or_file_path: str) -> Any
```

Import an attribute (class, function...) from a module or a Python file.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `dotted_or_file_path` | `str` | `'package.module:attribute'` or `'/path/to/file.py:attribute'`. |

**Returns** `Any`: The imported attribute.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the string has no `:`. |
| `ImportError` | If the module or the attribute cannot be loaded. |

### `get_delta_seconds`

```python
def get_delta_seconds(
    st_year: int,
    st_mon: int,
    st_day: int,
    end_year: int,
    end_mon: int,
    end_day: int,
) -> float
```

Seconds from the start of the first day to the end of the last day (both included).

**Arguments**

| Name | Type | Description |
|---|---|---|
| `st_year` | `int` | Start year. |
| `st_mon` | `int` | Start month. |
| `st_day` | `int` | Start day. |
| `end_year` | `int` | End year. |
| `end_mon` | `int` | End month. |
| `end_day` | `int` | End day. |

**Returns** `float`: Duration in seconds.

### `eppy_element_to_dict`

```python
def eppy_element_to_dict(element: IDF) -> Dict[str, Dict[str, str]]
```

Convert an eppy (IDF) object into an epJSON object.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `element` | `IDF` | eppy object, e.g. a `SizingPeriod:DesignDay` read from a DDY file. |

**Returns** `Dict[str, Dict[str, str]]`: `{object name: {field: value}}` with epJSON field names.

### `ornstein_uhlenbeck_process`

```python
def ornstein_uhlenbeck_process(
    data: pd.DataFrame,
    variability_config: Dict[str, Union[Tuple[float, float, float], Tuple[float, float, float, Tuple[float, float]]]],
    np_random: Optional[np.random.Generator] = None,
) -> pd.DataFrame
```

Add Ornstein-Uhlenbeck noise to columns of a weather data frame.

The noise follows `dx = -(x - mu) / tau dt + sigma sqrt(2 / tau) dW` with `dt` = 1
row (one hour in an EPW file).

**Arguments**

| Name | Type | Description |
|---|---|---|
| `data` | `pd.DataFrame` | Weather data (one row per time step). |
| `variability_config` | `Dict` | `{column: (sigma, mu, tau)}` or `{column: (sigma, mu, tau, (min, max))}`; the optional range clips the result. |
| `np_random` | `Optional[np.random.Generator]` | Random generator. Defaults to a new unseeded generator. |

**Returns** `pd.DataFrame`: Copy of `data` with the noise added.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the parameters of a column do not have 3 or 4 elements. |

### `parse_variables_settings`

```python
def parse_variables_settings(variables: Dict[str, Any]) -> Dict[str, Tuple[str, str]]
```

Convert the `variables` section of the YAML configuration.

Each entry is `{EnergyPlus variable: {variable_names: ..., keys: ...}}`, where
`variable_names` and `keys` can be: a name and a key; a name and a list of keys
(observation names are `<key>_<name>`, lower case); or two lists of the same length.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `variables` | `Dict[str, Any]` | `variables` section of the YAML file. |

**Returns** `Dict[str, Tuple[str, str]]`: `{observation name: (EnergyPlus variable, key)}`.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the lists of names and keys have different lengths. |
| `RuntimeError` | If the format is not one of the above. |

### `parse_meters_settings`

```python
def parse_meters_settings(meters: Dict[str, str]) -> Dict[str, str]
```

Convert the `meters` section of the YAML configuration.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `meters` | `Dict[str, str]` | `{EnergyPlus meter: observation name}`. |

**Returns** `Dict[str, str]`: `{observation name: EnergyPlus meter}`.

### `parse_actuators_settings`

```python
def parse_actuators_settings(
    actuators: Dict[str, Dict[str, str]],
) -> Dict[str, Tuple[str, str, str]]
```

Convert the `actuators` (or `context`) section of the YAML configuration.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `actuators` | `Dict[str, Dict[str, str]]` | `{actuated component: {variable_name, element_type, value_type}}`. |

**Returns** `Dict[str, Tuple[str, str, str]]`: `{action name: (element type, value type, actuated component)}`.

### `parse_space`

```python
def parse_space(expression: str) -> gym.Space
```

Build a Gymnasium space from its Python expression in the YAML configuration.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `expression` | `str` | e.g. `'gym.spaces.MultiDiscrete(nvec=np.array([2, 21]))'`. Only the names `gym` and `np` are available. |

**Returns** `gym.Space`: The space.

### `parse_action_spaces`

```python
def parse_action_spaces(
    conf: Dict[str, Any],
) -> Dict[str, Tuple[gym.Space, Callable[[Any], Any]]]
```

Read the `action_spaces` section of the YAML configuration.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `conf` | `Dict[str, Any]` | Content of the YAML configuration file. Each entry of `action_spaces` is `{name: {space: <expression>, mapping: <module:function>}}`. |

**Returns** `Dict[str, Tuple[gym.Space, Callable[[Any], Any]]]`: `{name: (space exposed to the agent, function that maps its actions to the actuator values)}`.

### `convert_conf_to_env_parameters`

```python
def convert_conf_to_env_parameters(conf: Dict[str, Any]) -> Dict[str, Dict[str, Any]]
```

Build the constructor arguments of the environments of a YAML configuration.

One set of arguments is created for each weather file, with the key
`Eplus-<id_base>-<weather key>`. The environment ids add the name of the action space
(see `sinergym_lite.register_envs_from_yaml`).

**Arguments**

| Name | Type | Description |
|---|---|---|
| `conf` | `Dict[str, Any]` | Content of the YAML configuration file. |

**Returns** `Dict[str, Dict[str, Any]]`: `{Eplus-<id_base>-<weather key>: EplusEnv keyword arguments}` (without `env_name`).

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the numbers of weather files and weather keys differ. |
