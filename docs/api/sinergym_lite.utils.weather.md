# sinergym_lite.utils.weather

Weather noise: Ornstein-Uhlenbeck perturbation of EPW weather data.

Noise is added to selected columns of the weather file at every episode. The columns that
depend on them (dew point, global horizontal radiation and horizontal infrared radiation)
are updated so that the weather file stays physically consistent, and every value stays
inside the valid range of the EPW format.

Source: [sinergym_lite/utils/weather.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/weather.py)

**Contents**

- [Constants](#constants)
- [`parse_weather_variability`](#parse_weather_variability)
- [`sample_weather_variability`](#sample_weather_variability)
- [`ornstein_uhlenbeck_process`](#ornstein_uhlenbeck_process)

## Constants

| Name | Value | Description |
|---|---|---|
| `NOISE_MODES`, `NOISE_KEYS` | `('additive', 'multiplicative')`, `('sigma', 'mu', 'tau', 'mode', 'range', 'group')` | Noise modes and keys of the dict form of the noise settings |
| `DRY_BULB`, `DEW_POINT`, `RELATIVE_HUMIDITY`, `PRESSURE`, `EXTRATERRESTRIAL_HORIZONTAL`, `EXTRATERRESTRIAL_NORMAL`, `INFRARED`, `GLOBAL`, `BEAM`, `DIFFUSE`, `WIND_DIRECTION`, `WIND_SPEED` | `'Dry Bulb Temperature'`, `'Dew Point Temperature'`, `'Relative Humidity'`, `'Atmospheric Station Pressure'`, `'Extraterrestrial Horizontal Radiation'`, `'Extraterrestrial Direct Normal Radiation'`, `'Horizontal Infrared Radiation Intensity'`, `'Global Horizontal Radiation'`, `'Direct Normal Radiation'`, `'Diffuse Horizontal Radiation'`, `'Wind Direction'`, `'Wind Speed'` | EPW column names |
| `NOISE_COLUMNS` |  | EPW columns that accept noise: valid range of the EPW format, missing-value code (rows at or above it hold no data and are never changed) and accepted noise modes |
| `DERIVED_COLUMNS` |  | Columns computed from the perturbed columns: they do not accept noise |

## Functions

### `parse_weather_variability`

```python
def parse_weather_variability(
    weather_variability: Optional[Mapping[str, NoiseSettings]],
) -> Dict[str, Dict[str, Any]]
```

Check weather noise settings and convert them to one dict per EPW column.

The settings of a column are `(sigma, mu, tau)` or `(sigma, mu, tau, (min, max))`
(additive noise), or a dict with the keys:

- `sigma`: stationary standard deviation of the noise (units of the column for
  additive noise, of the logarithm of the factor for multiplicative noise).
- `tau`: correlation time in hours (at least 1, the time step of the weather data).
- `mu` (optional, default 0): mean of the noise.
- `mode` (optional): `'additive'` (default) or `'multiplicative'`.
- `range` (optional): `(min, max)` clipping range, applied together with the valid
  range of the column. Not accepted for the wind direction, which is wrapped to
  [0, 360).
- `group` (optional): name shared by columns whose noise uses the same random
  sequence (perfectly correlated noise); they must have the same `tau`.

sigma, mu and tau are numbers or `(low, high)` ranges sampled at every episode.
The columns that accept noise and their modes are listed in `NOISE_COLUMNS`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `weather_variability` | `Optional[Mapping[str, NoiseSettings]]` | `{EPW column: settings}`, or None. |

**Returns** `Dict[str, Dict[str, Any]]`: `{EPW column: {'sigma', 'mu', 'tau', 'mode', 'range', 'group'}}` (sigma, mu and tau as floats or `(low, high)` tuples); empty when `weather_variability` is None or empty.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If a column does not accept noise or its settings are not valid. |

### `sample_weather_variability`

```python
def sample_weather_variability(
    variability: Mapping[str, Mapping[str, Any]],
    np_random: np.random.Generator,
) -> Dict[str, Dict[str, Any]]
```

Draw the episode values of the noise parameters given as `(low, high)` ranges.

Each range is sampled uniformly, in the order of the columns and of sigma, mu and tau.
The columns of a group share the value of tau.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `variability` | `Mapping[str, Mapping[str, Any]]` | Settings returned by `parse_weather_variability`. |
| `np_random` | `np.random.Generator` | Random generator. |

**Returns** `Dict[str, Dict[str, Any]]`: Copy of `variability` with numbers for sigma, mu and tau.

### `ornstein_uhlenbeck_process`

```python
def ornstein_uhlenbeck_process(
    data: pd.DataFrame,
    variability_config: Mapping[str, NoiseSettings],
    np_random: Optional[np.random.Generator] = None,
) -> pd.DataFrame
```

Add Ornstein-Uhlenbeck noise to columns of EPW weather data.

The noise of each column follows `dx = (mu - x) / tau dt + sigma sqrt(2 / tau) dW`
with `dt` = 1 row (one hour), starting at 0. It is applied according to the mode of
the column:

- `additive`: `value + x`. The wind direction is wrapped to [0, 360).
- `multiplicative`: `value * exp(x - sigma^2 / 2)`, with mean factor `exp(mu)`.
  Zero values (night, overcast sky, calm) stay zero.

The results are clipped to the valid range of the column and to its `range`;
missing values are kept. The dependent columns are then updated:

- Solar radiation: unchanged while the sun is below the horizon. Increases are limited
  so that the global and direct normal radiation of an hour do not exceed those of
  the clearest hour of the file with a similar solar height (clearness index envelope
  per bin of 0.05 in cos(zenith)), and the global horizontal radiation changes by
  `d_beam * cos(zenith) + d_diffuse`.
- Dew point: changes as the Magnus dew point of the perturbed dry bulb temperature
  and relative humidity (EnergyPlus derives the humidity ratio from both).
- Horizontal infrared radiation: scaled with the clear-sky emissivity of Clark and
  Allen (default sky model of EnergyPlus) and the fourth power of the air temperature,
  which keeps the cloud effect of the file. Noise set for this column is applied
  after this scaling.
- Wind direction: unchanged in calm hours (wind speed 0).

The illuminance columns are kept: EnergyPlus computes illuminance from irradiance.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `data` | `pd.DataFrame` | EPW data (one row per hour, column names of the `epw` package). |
| `variability_config` | `Mapping[str, NoiseSettings]` | `{EPW column: settings}` (see `parse_weather_variability`); `(low, high)` ranges are sampled with `np_random`. |
| `np_random` | `Optional[np.random.Generator]` | Random generator. Defaults to a new unseeded generator. |

**Returns** `pd.DataFrame`: Copy of `data` with the noise.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the settings are not valid (see `parse_weather_variability`). |
