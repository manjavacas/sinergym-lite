# sinergym_lite.utils.controllers

Rule-based controllers for the hp_hf_heating_residential environments.

Source: [sinergym_lite/utils/controllers.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/controllers.py)

**Contents**

- [`RadiantRBC`](#radiantrbc)
  - [`reset`](#radiantrbcreset)
  - [`supply_temperature`](#radiantrbcsupply_temperature)
  - [`act`](#radiantrbcact)

## Classes

### `RadiantRBC`

```python
class RadiantRBC(
    env: gym.Env,
    zones: Sequence[str] = ('living', 'kitchen', 'bed1', 'bed2', 'bed3'),
    setpoint: float = 20.0,
    deadband: float = 0.5,
    heating_curve: Tuple[Tuple[float, float], Tuple[float, float]] = ((-18.0, 36.0), (15.0, 26.0)),
    supply_limits: Tuple[float, float] = (25.0, 45.0),
)
```

Rule-based controller for the hp_hf_heating_residential environments.

- Valves: one hysteresis thermostat per circuit on the zone air temperature. A valve
  opens below `setpoint - deadband / 2` and closes above `setpoint + deadband / 2`.
  The setpoint of a zone is the observation variable
  `<zone>_air_temperature_setpoint` when it exists (see
  `RandomSetpoints`) and `setpoint` otherwise.
- Supply water temperature: heating curve, linear in the outdoor temperature and
  clipped to `supply_limits`.

Works with the discrete (`MultiDiscrete`) and continuous (`Box`) action spaces. The
valve states are kept between calls; call `reset` at the start of each episode
(`run_episode` does it).

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment (it may be wrapped). |
| `zones` | `Sequence[str]` | Zone prefixes, in the same order as the valves of the action. |
| `setpoint` | `float` | Air temperature setpoint [C] of the zones without a setpoint variable. Defaults to 20. |
| `deadband` | `float` | Hysteresis band of the thermostats [C]. Defaults to 0.5. |
| `heating_curve` | `Tuple[Tuple[float, float], Tuple[float, float]]` | Two points (outdoor temperature [C], supply temperature [C]). Defaults to 36 C at -18 C and 26 C at 15 C. |
| `supply_limits` | `Tuple[float, float]` | Supply setpoint limits [C]. Defaults to (25, 45). |

#### `RadiantRBC.reset`

```python
def reset() -> None
```

Reset the internal state of the thermostats (all valves open).

#### `RadiantRBC.supply_temperature`

```python
def supply_temperature(outdoor_temperature: float) -> float
```

Supply water temperature of the heating curve.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `outdoor_temperature` | `float` | Outdoor air temperature [C]. |

**Returns** `float`: Supply water temperature [C].

#### `RadiantRBC.act`

```python
def act(observation: np.ndarray) -> Any
```

Select an action from an observation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `observation` | `np.ndarray` | Observation of the environment. |

**Returns** `Any`: Action of the environment's action space (discrete supply temperatures are rounded to the nearest index).
