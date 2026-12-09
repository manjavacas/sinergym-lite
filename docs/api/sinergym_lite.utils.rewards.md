# sinergym_lite.utils.rewards

Reward functions.

A reward function receives the observation as a dictionary (variable name -> value)
and returns the reward and a dictionary with its terms, which is added to `info`.

Source: [sinergym_lite/utils/rewards.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/rewards.py)

**Contents**

- [`BaseReward`](#basereward)
  - [`__call__`](#basereward__call__)
- [`LinearReward`](#linearreward)
  - [`set_comfort_ranges`](#linearrewardset_comfort_ranges)
  - [`comfort_ranges`](#linearrewardcomfort_ranges)
  - [`__call__`](#linearreward__call__)
- [`ComfortPriorityReward`](#comfortpriorityreward)

## Classes

### `BaseReward`

```python
class BaseReward
```

Base class of the reward functions.

#### `BaseReward.__call__`

```python
def __call__(obs_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]
```

Compute the reward of an observation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `obs_dict` | `Dict[str, Any]` | Observation (variable name -> value). |

**Returns** `Tuple[float, Dict[str, Any]]`: Reward and its terms.

**Raises**

| Exception | Condition |
|---|---|
| `NotImplementedError` | Always; subclasses implement the reward. |

### `LinearReward`

```python
class LinearReward(
    temperature_variables: List[str],
    energy_variables: List[str],
    range_comfort_winter: Tuple[float, float],
    range_comfort_summer: Tuple[float, float],
    summer_start: Tuple[int, int] = (5, 1),
    summer_final: Tuple[int, int] = (9, 30),
    energy_weight: float = 0.5,
    lambda_energy: float = 1.0,
    lambda_temperature: float = 1.0,
)
```

Bases: `BaseReward`

Weighted sum of an energy penalty and a comfort penalty.

```text
R = - W \lambda_E P - (1 - W) \lambda_T C
```

where `P` is the sum of the energy variables and
`C = \sum_z \max(T_{low,z} - T_z, 0, T_z - T_{up,z})` the sum of the distances
of the temperature variables to their comfort range.

The comfort range of a temperature variable is the seasonal one (winter or summer),
unless it is set with `set_comfort_ranges` (e.g. by
`RandomSetpoints`).

Create the reward function.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `temperature_variables` | `List[str]` | Observation variables with the zone temperatures to keep in the comfort range. |
| `energy_variables` | `List[str]` | Observation variables with the power or energy to penalise (summed). |
| `range_comfort_winter` | `Tuple[float, float]` | Comfort range (low, up) outside the summer period. |
| `range_comfort_summer` | `Tuple[float, float]` | Comfort range (low, up) in the summer period. |
| `summer_start` | `Tuple[int, int]` | First (month, day) of the summer period. Defaults to (5, 1), the day after the heating season of the building. |
| `summer_final` | `Tuple[int, int]` | Last (month, day) of the summer period. Defaults to (9, 30). |
| `energy_weight` | `float` | Weight W of the energy term, in [0, 1]. Defaults to 0.5. |
| `lambda_energy` | `float` | Scale factor of the energy term. Defaults to 1.0. |
| `lambda_temperature` | `float` | Scale factor of the comfort term. Defaults to 1.0. |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If `energy_weight` is not in [0, 1]. |
| `TypeError` | If a variable name is not a string. |

#### `LinearReward.set_comfort_ranges`

```python
def set_comfort_ranges(ranges: Optional[Dict[str, Tuple[float, float]]]) -> None
```

Set the comfort range of some temperature variables.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `ranges` | `Optional[Dict[str, Tuple[float, float]]]` | `{temperature variable: (low, up)}`. The other variables keep the seasonal range. None restores the seasonal range of all of them. |

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If a variable is not one of `temperature_variables`. |

#### `LinearReward.comfort_ranges`

```python
def comfort_ranges(obs_dict: Dict[str, Any]) -> Dict[str, Tuple[float, float]]
```

Comfort range of each temperature variable for an observation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `obs_dict` | `Dict[str, Any]` | Observation (variable name -> value). It must contain `month` and `day_of_month` to select the seasonal range. |

**Returns** `Dict[str, Tuple[float, float]]`: `{temperature variable: (low, up)}`.

#### `LinearReward.__call__`

```python
def __call__(obs_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]
```

Compute the reward of an observation.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `obs_dict` | `Dict[str, Any]` | Observation (variable name -> value). It must contain `month` and `day_of_month` to select the seasonal range. |

**Returns** `Tuple[float, Dict[str, Any]]`: Reward and its terms: `energy_term`, `comfort_term`, `energy_penalty`, `comfort_penalty`, `total_power_demand` (sum of the energy variables), `total_temperature_violation` (sum over zones, in degrees), `reward_weight` and `comfort_ranges` (`{temperature variable: (low, up)}`).

### `ComfortPriorityReward`

```python
class ComfortPriorityReward
```

Bases: `LinearReward`

Linear reward whose energy penalty decreases while comfort is violated.

```text
R = - W \lambda_E \frac{P}{\sqrt{1 + C}} - (1 - W) \lambda_T C
```

With large comfort violations the reward is dominated by the comfort term, so comfort is
recovered first; once the zones are in their comfort range (`C = 0`) the energy
term is the one of `LinearReward`. Arguments, terms and comfort ranges are the
same as in `LinearReward`.
