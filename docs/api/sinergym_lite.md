# sinergym_lite

sinergym-lite: EnergyPlus building simulations as Gymnasium environments.

Importing the package registers the environments defined in
`sinergym_lite/data/default_configuration` (see `ids`).

Source: [sinergym_lite/__init__.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/__init__.py)

**Contents**

- [`register_envs_from_yaml`](#register_envs_from_yaml)
- [`ids`](#ids)

## Functions

### `register_envs_from_yaml`

```python
def register_envs_from_yaml(yaml_path: str) -> None
```

Register the environments defined in a YAML configuration file.

One environment `Eplus-<id_base>-<weather key>-<action space>-v1` is registered for
each weather file and each entry of `action_spaces`, wrapped by the action wrapper of
the entry (e.g. `DiscreteHeatingActions`), which
sets the action space exposed to the agent. Weather noise
(`weather_variability`) is applied by default; ``gym.make(env_id,
weather_variability=None)`` disables it.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `yaml_path` | `str` | Path to the YAML configuration file. |

### `ids`

```python
def ids() -> List[str]
```

Ids of the registered sinergym-lite environments.

**Returns** `List[str]`: Ids of the environments of the Gymnasium registry that start with `Eplus`, in registration order.
