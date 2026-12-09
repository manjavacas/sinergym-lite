# sinergym_lite.utils.actions

Action mappings of the hp_hf_heating_residential environments.

The building has 6 actuators, in this order: the valves of the 5 controlled floor heating
circuits (`living`, `kitchen`, `bed1`, `bed2`, `bed3`; 0 closed, 1 open) and the
supply water temperature setpoint of the heat pump [C]. Each function maps an action of the
space exposed to the agent to these actuator values. The functions are referenced by the
`action_spaces` section of the environment configuration and applied by
`ActionMapping`.

Source: [sinergym_lite/utils/actions.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/actions.py)

**Contents**

- [Constants](#constants)
- [`discrete_to_actuators`](#discrete_to_actuators)
- [`continuous_to_actuators`](#continuous_to_actuators)

## Constants

| Name | Value | Description |
|---|---|---|
| `N_VALVES` | `5` | Number of agent-controlled valves (first actuators) |
| `SUPPLY_TEMPERATURE_LIMITS` | `(25.0, 45.0)` | Limits of the supply water temperature setpoint [C] |
| `VALVE_THRESHOLD` | `0.5` | Valve values greater than or equal to this threshold open the valve |

## Functions

### `discrete_to_actuators`

```python
def discrete_to_actuators(action: Sequence[int]) -> np.ndarray
```

Map an action of `MultiDiscrete([2, 2, 2, 2, 2, 21])`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `Sequence[int]` | 5 valve states (0 or 1) and the supply temperature index `i` (0-20). |

**Returns** `np.ndarray`: `float32` actuator values; the supply temperature is `25 + i` [C].

### `continuous_to_actuators`

```python
def continuous_to_actuators(action: Sequence[float]) -> np.ndarray
```

Map an action of `Box(low=[0, 0, 0, 0, 0, 25], high=[1, 1, 1, 1, 1, 45])`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `Sequence[float]` | 5 valve values in [0, 1] and the supply temperature [C]. |

**Returns** `np.ndarray`: `float32` actuator values. The valve values are rounded: a valve opens (1) when its value is at least `VALVE_THRESHOLD` and closes (0) otherwise. The supply temperature is clipped to `SUPPLY_TEMPERATURE_LIMITS`.
