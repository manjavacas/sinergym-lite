# sinergym_lite.utils.wrappers

Gymnasium wrappers for the sinergym-lite environments.

- Environment: `RandomSetpoints` (random comfort setpoints per zone).
- Observations: `ObservationFilter` (selection of variables) and
  `DatetimeWrapper` (sine/cosine encoding of the date).
- Actions: `DiscreteHeatingActions` and `ContinuousHeatingActions` (action
  spaces of the registered environments) and `MultiDiscreteToDiscrete` and
  `MultiDiscreteToBox` (action spaces supported by an algorithm).

Source: [sinergym_lite/utils/wrappers.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/wrappers.py)

**Contents**

- [`RandomSetpoints`](#randomsetpoints)
  - [`reset`](#randomsetpointsreset)
  - [`step`](#randomsetpointsstep)
  - [`setpoint_dict`](#randomsetpointssetpoint_dict)
- [`ObservationFilter`](#observationfilter)
  - [`observation`](#observationfilterobservation)
- [`DatetimeWrapper`](#datetimewrapper)
  - [`observation`](#datetimewrapperobservation)
- [`DiscreteHeatingActions`](#discreteheatingactions)
  - [`action`](#discreteheatingactionsaction)
- [`ContinuousHeatingActions`](#continuousheatingactions)
  - [`action`](#continuousheatingactionsaction)
- [`MultiDiscreteToDiscrete`](#multidiscretetodiscrete)
  - [`action`](#multidiscretetodiscreteaction)
  - [`reverse_action`](#multidiscretetodiscretereverse_action)
- [`MultiDiscreteToBox`](#multidiscretetobox)
  - [`action`](#multidiscretetoboxaction)
  - [`reverse_action`](#multidiscretetoboxreverse_action)

## Classes

### `RandomSetpoints`

```python
class RandomSetpoints(
    env: gym.Env,
    temperature_variables: Optional[Sequence[str]] = None,
    setpoint_range: Tuple[float, float] = (19.0, 22.0),
    resolution: float = 0.5,
    comfort_band: float = 2.0,
    interval_hours: float = 24.0,
    random_interval: bool = True,
)
```

Bases: `gym.Wrapper`

Random comfort setpoint for each zone, changed at random times.

The setpoint of each temperature variable of the reward function is drawn from
`setpoint_range` (multiples of `resolution`) at every reset and changed during the
episode. Its comfort range is `setpoint ± comfort_band / 2`, which replaces the
seasonal comfort range of the reward function (see
`set_comfort_ranges`).

- `random_interval=True`: each setpoint changes independently, with exponentially
  distributed times between changes of mean `interval_hours`.
- `random_interval=False`: all setpoints change every `interval_hours`.

A new setpoint is always different from the previous one. Changes happen at the end of
a control step and apply to the next one. The setpoints are appended to the
observation as `<temperature variable>_setpoint`, and `info['setpoints']` holds the
setpoints used to compute the reward of the step. The random generator is the one of
the environment, so `reset(seed=...)` makes the setpoints reproducible.

Wrap an environment and extend its observation space with the setpoints.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment whose reward function has `set_comfort_ranges` (e.g. `LinearReward`). |
| `temperature_variables` | `Optional[Sequence[str]]` | Temperature variables with a random setpoint. Defaults to the temperature variables of the reward function. |
| `setpoint_range` | `Tuple[float, float]` | Lowest and highest setpoint [C]. Defaults to (19, 22). |
| `resolution` | `float` | Setpoint step [C]. Defaults to 0.5. |
| `comfort_band` | `float` | Width of the comfort range around the setpoint [C]. Defaults to 2. |
| `interval_hours` | `float` | Mean (`random_interval`) or fixed time between changes [h]. Defaults to 24. |
| `random_interval` | `bool` | Random (True) or fixed (False) times between changes. Defaults to True. |

**Raises**

| Exception | Condition |
|---|---|
| `TypeError` | If the reward function has no `set_comfort_ranges` method. |
| `ValueError` | If the arguments are not valid. |

#### `RandomSetpoints.reset`

```python
def reset(
    *,
    seed: Optional[int] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]
```

Reset the environment and draw the setpoints of the first control step.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `seed` | `Optional[int]` | Seed of the environment (and of the setpoint draws). Defaults to None. |
| `options` | `Optional[Dict[str, Any]]` | Reset options of the environment. Defaults to None. |

**Returns** `Tuple[np.ndarray, Dict[str, Any]]`: Observation with the setpoints appended and info with `setpoints`.

#### `RandomSetpoints.step`

```python
def step(action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]
```

Step the environment and change the setpoints for the next control step.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `Any` | Action of the wrapped environment. |

**Returns** `Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]`: Observation with the setpoints of the next control step appended, reward, terminated, truncated and info with `setpoints` (the setpoints used to compute the reward of the step).

#### `RandomSetpoints.setpoint_dict`

```python
def setpoint_dict() -> Dict[str, float]
```

Current setpoints.

**Returns** `Dict[str, float]`: `{temperature variable: setpoint [C]}`.

### `ObservationFilter`

```python
class ObservationFilter(env: gym.Env, variables: Sequence[str])
```

Bases: `gym.ObservationWrapper`

Keep only some observation variables, in a given order.

Wrap an environment and build the reduced observation space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment with `observation_variables` and a `Box` observation space. |
| `variables` | `Sequence[str]` | Variables to keep. |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If a variable is not an observation variable of `env`. |

#### `ObservationFilter.observation`

```python
def observation(observation: np.ndarray) -> np.ndarray
```

Select the variables of an observation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `observation` | `np.ndarray` | Observation of the wrapped environment. |

**Returns** `np.ndarray`: `float32` values of the kept variables, in the order of `observation_variables`.

### `DatetimeWrapper`

```python
class DatetimeWrapper(env: gym.Env)
```

Bases: `gym.ObservationWrapper`

Replace `month`, `day_of_month` and `hour` with their cosine and sine.

A variable `x` with period `T` becomes `cos(2 pi x / T)` and `sin(2 pi x / T)`
(month and day start at 0), so that the end and the start of a cycle are close. The
new observation variables are `month_cos`, `month_sin`, `day_cos`, `day_sin`,
`hour_cos` and `hour_sin`, in the position of the original ones. Variables absent
from the observation are not added.

Wrap an environment and build the encoded observation space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment whose observation variables include `month`, `day_of_month` and/or `hour`. |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If none of these variables is observed. |

#### `DatetimeWrapper.observation`

```python
def observation(observation: np.ndarray) -> np.ndarray
```

Encode the date variables of an observation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `observation` | `np.ndarray` | Observation of the wrapped environment. |

**Returns** `np.ndarray`: Observation ordered as `observation_variables`.

### `DiscreteHeatingActions`

```python
class DiscreteHeatingActions(env: gym.Env, supply_step: float = 1.0)
```

Bases: `gym.ActionWrapper`

Discrete valve states and supply water temperature.

For environments whose actuators are `n` valves (0 closed, 1 open) followed by the
supply water temperature setpoint, with a `Box` action space whose bounds give the
temperature limits. The exposed space is `MultiDiscrete([2] * n + [k])`: the valve
states and a temperature index `i` that sets the supply temperature to
`low + i * supply_step`, with `k` levels between the limits.

Wrap an environment with a `MultiDiscrete` action space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment with a `Box` action space: valves, then supply water temperature. |
| `supply_step` | `float` | Difference between consecutive supply temperatures [C]. Defaults to 1. |

**Raises**

| Exception | Condition |
|---|---|
| `TypeError` | If the action space of the environment is not a `Box`. |
| `ValueError` | If `supply_step` is not positive. |

#### `DiscreteHeatingActions.action`

```python
def action(action: Any) -> np.ndarray
```

Map a discrete action to the actuator values.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `Any` | Valve states (0 or 1) and the supply temperature index. |

**Returns** `np.ndarray`: `float32` valve states and supply temperature `low + i * supply_step` [C], clipped to the limits of the action space.

### `ContinuousHeatingActions`

```python
class ContinuousHeatingActions(env: gym.Env, valve_threshold: float = 0.5)
```

Bases: `gym.ActionWrapper`

Continuous valve values, rounded to open or closed, and supply water temperature.

For environments whose actuators are valves (0 closed, 1 open) followed by the supply
water temperature setpoint, with a `Box` action space. The exposed space is the same
`Box`; a valve opens when its value is at least `valve_threshold`.

Wrap an environment with a `Box` action space with continuous valve values.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment with a `Box` action space: valves, then supply water temperature. |
| `valve_threshold` | `float` | Valve values greater than or equal to this threshold open the valve. Defaults to 0.5. |

**Raises**

| Exception | Condition |
|---|---|
| `TypeError` | If the action space of the environment is not a `Box`. |

#### `ContinuousHeatingActions.action`

```python
def action(action: Any) -> np.ndarray
```

Map a continuous action to the actuator values.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `Any` | Valve values in [0, 1] and the supply temperature [C]. |

**Returns** `np.ndarray`: `float32` valve states (1 when the value is at least `valve_threshold`, 0 otherwise) and supply temperature, clipped to the limits of the action space.

### `MultiDiscreteToDiscrete`

```python
class MultiDiscreteToDiscrete(env: gym.Env)
```

Bases: `gym.ActionWrapper`

Expose a `MultiDiscrete` action space as a single `Discrete` space.

Action `k` is the `k`-th combination of sub-actions in row-major order, so the new
space has `prod(nvec)` actions. For algorithms that only support `Discrete` spaces.

Wrap an environment with a `Discrete(prod(nvec))` action space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment with a one-dimensional `MultiDiscrete` action space. |

**Raises**

| Exception | Condition |
|---|---|
| `TypeError` | If the action space is not `MultiDiscrete`. |

#### `MultiDiscreteToDiscrete.action`

```python
def action(action: Any) -> np.ndarray
```

Map a `Discrete` action to the `MultiDiscrete` space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `Any` | Index of a combination of sub-actions, in [0, `prod(nvec)`). |

**Returns** `np.ndarray`: `MultiDiscrete` action (sub-action of each dimension, plus `start`), with the dtype of the wrapped action space.

#### `MultiDiscreteToDiscrete.reverse_action`

```python
def reverse_action(action: np.ndarray) -> int
```

Map a `MultiDiscrete` action to the `Discrete` space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `np.ndarray` | `MultiDiscrete` action. |

**Returns** `int`: Index of the combination of sub-actions.

### `MultiDiscreteToBox`

```python
class MultiDiscreteToBox(env: gym.Env)
```

Bases: `gym.ActionWrapper`

Expose a `MultiDiscrete` action space as a `Box` in [-1, 1].

In each dimension with `n` sub-actions, [-1, 1] is split into `n` intervals of the
same width and each interval selects one sub-action. For algorithms that only
support `Box` spaces.

Wrap an environment with a `Box` action space in [-1, 1].

**Arguments**

| Name | Type | Description |
|---|---|---|
| `env` | `gym.Env` | Environment with a one-dimensional `MultiDiscrete` action space. |

**Raises**

| Exception | Condition |
|---|---|
| `TypeError` | If the action space is not `MultiDiscrete`. |

#### `MultiDiscreteToBox.action`

```python
def action(action: np.ndarray) -> np.ndarray
```

Map a `Box` action to the `MultiDiscrete` space.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `np.ndarray` | `Box` action; values outside [-1, 1] are clipped. |

**Returns** `np.ndarray`: `MultiDiscrete` action (interval index of each dimension, plus `start`), with the dtype of the wrapped action space.

#### `MultiDiscreteToBox.reverse_action`

```python
def reverse_action(action: np.ndarray) -> np.ndarray
```

Map a `MultiDiscrete` action to the centre of its `Box` interval.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `action` | `np.ndarray` | `MultiDiscrete` action. |

**Returns** `np.ndarray`: `float32` `Box` action in [-1, 1].
