"""Weather noise: Ornstein-Uhlenbeck perturbation of EPW weather data.

Noise is added to selected columns of the weather file at every episode. The columns that
depend on them (dew point, global horizontal radiation and horizontal infrared radiation)
are updated so that the weather file stays physically consistent, and every value stays
inside the valid range of the EPW format.
"""

import numbers
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

# Noise settings of an EPW column: (sigma, mu, tau), (sigma, mu, tau, (min, max)) or a
# dict with the keys of NOISE_KEYS
NoiseSettings = Union[Sequence[Any], Mapping[str, Any]]

# Noise modes and keys of the dict form of the noise settings
NOISE_MODES = ('additive', 'multiplicative')
NOISE_KEYS = ('sigma', 'mu', 'tau', 'mode', 'range', 'group')

# EPW column names
DRY_BULB = 'Dry Bulb Temperature'
DEW_POINT = 'Dew Point Temperature'
RELATIVE_HUMIDITY = 'Relative Humidity'
PRESSURE = 'Atmospheric Station Pressure'
EXTRATERRESTRIAL_HORIZONTAL = 'Extraterrestrial Horizontal Radiation'
EXTRATERRESTRIAL_NORMAL = 'Extraterrestrial Direct Normal Radiation'
INFRARED = 'Horizontal Infrared Radiation Intensity'
GLOBAL = 'Global Horizontal Radiation'
BEAM = 'Direct Normal Radiation'
DIFFUSE = 'Diffuse Horizontal Radiation'
WIND_DIRECTION = 'Wind Direction'
WIND_SPEED = 'Wind Speed'

# EPW columns that accept noise: valid range of the EPW format, missing-value code (rows
# at or above it hold no data and are never changed) and accepted noise modes
NOISE_COLUMNS: Dict[str, Dict[str, Any]] = {
    DRY_BULB: {'limits': (-70.0, 70.0), 'missing': 99.9, 'modes': ('additive',)},
    RELATIVE_HUMIDITY: {'limits': (0.0, 100.0), 'missing': 999.0, 'modes': NOISE_MODES},
    PRESSURE: {'limits': (31000.0, 120000.0), 'missing': 999999.0, 'modes': NOISE_MODES},
    INFRARED: {'limits': (0.0, None), 'missing': 9999.0, 'modes': NOISE_MODES},
    BEAM: {'limits': (0.0, None), 'missing': 9999.0, 'modes': NOISE_MODES},
    DIFFUSE: {'limits': (0.0, None), 'missing': 9999.0, 'modes': NOISE_MODES},
    WIND_SPEED: {'limits': (0.0, 40.0), 'missing': 999.0, 'modes': NOISE_MODES},
    WIND_DIRECTION: {'limits': (0.0, 360.0), 'missing': 999.0, 'modes': ('additive',)},
}

# Columns computed from the perturbed columns: they do not accept noise
DERIVED_COLUMNS = {
    DEW_POINT: f'{DRY_BULB} and {RELATIVE_HUMIDITY}',
    GLOBAL: f'{BEAM} and {DIFFUSE}',
}

# Missing-value codes of the columns read by the consistency rules
_MISSING = {DEW_POINT: 99.9, GLOBAL: 9999.0, EXTRATERRESTRIAL_HORIZONTAL: 9999.0,
            EXTRATERRESTRIAL_NORMAL: 9999.0}
# Magnus formula over water (Alduchov and Eskridge, 1996)
_MAGNUS_B = 17.625
_MAGNUS_C = 243.04
# Width of the cos(zenith) bins of the clear-sky envelope
_ENVELOPE_BIN = 0.05


# -------------------------------- Settings -------------------------------- #


def parse_weather_variability(
    weather_variability: Optional[Mapping[str, NoiseSettings]],
) -> Dict[str, Dict[str, Any]]:
    """Check weather noise settings and convert them to one dict per EPW column.

    The settings of a column are ``(sigma, mu, tau)`` or ``(sigma, mu, tau, (min, max))``
    (additive noise), or a dict with the keys:

    - ``sigma``: stationary standard deviation of the noise (units of the column for
      additive noise, of the logarithm of the factor for multiplicative noise).
    - ``tau``: correlation time in hours (at least 1, the time step of the weather data).
    - ``mu`` (optional, default 0): mean of the noise.
    - ``mode`` (optional): ``'additive'`` (default) or ``'multiplicative'``.
    - ``range`` (optional): ``(min, max)`` clipping range, applied together with the valid
      range of the column. Not accepted for the wind direction, which is wrapped to
      [0, 360).
    - ``group`` (optional): name shared by columns whose noise uses the same random
      sequence (perfectly correlated noise); they must have the same ``tau``.

    sigma, mu and tau are numbers or ``(low, high)`` ranges sampled at every episode.
    The columns that accept noise and their modes are listed in ``NOISE_COLUMNS``.

    Args:
        weather_variability (Optional[Mapping[str, NoiseSettings]]): ``{EPW column:
            settings}``, or None.

    Returns:
        Dict[str, Dict[str, Any]]: ``{EPW column: {'sigma', 'mu', 'tau', 'mode', 'range',
            'group'}}`` (sigma, mu and tau as floats or ``(low, high)`` tuples); empty when
            ``weather_variability`` is None or empty.

    Raises:
        ValueError: If a column does not accept noise or its settings are not valid.
    """
    parsed: Dict[str, Dict[str, Any]] = {}
    group_tau: Dict[str, Any] = {}

    for column, settings in (weather_variability or {}).items():
        if column in DERIVED_COLUMNS:
            raise ValueError(
                f'"{column}" is computed from {DERIVED_COLUMNS[column]}: add noise to those '
                'columns instead.'
            )
        if column not in NOISE_COLUMNS:
            raise ValueError(
                f'Weather noise is not supported for "{column}". Supported columns: '
                f'{", ".join(NOISE_COLUMNS)}.'
            )

        if isinstance(settings, Mapping):
            unknown = sorted(set(settings) - set(NOISE_KEYS))
            missing = sorted({'sigma', 'tau'} - set(settings))
            if unknown or missing:
                raise ValueError(
                    f'Weather noise of "{column}": unknown keys {unknown}, missing keys '
                    f'{missing}. Valid keys: {", ".join(NOISE_KEYS)}.'
                )
            params = {'mu': 0.0, 'mode': 'additive', 'range': None, 'group': None,
                      **settings}
        elif isinstance(settings, (list, tuple)) and len(settings) in (3, 4):
            params = {'sigma': settings[0], 'mu': settings[1], 'tau': settings[2],
                      'mode': 'additive', 'range': settings[3] if len(settings) == 4 else None,
                      'group': None}
        else:
            raise ValueError(
                f'Weather noise of "{column}" must be (sigma, mu, tau), '
                f'(sigma, mu, tau, (min, max)) or a dict; got {settings}.'
            )

        for key in ('sigma', 'mu', 'tau'):
            params[key] = _parse_value(column, key, params[key])
        if min(_bounds(params['sigma'])) < 0:
            raise ValueError(f'Weather noise of "{column}": sigma must be non-negative.')
        if min(_bounds(params['tau'])) < 1:
            raise ValueError(f'Weather noise of "{column}": tau must be at least 1 hour.')

        if params['mode'] not in NOISE_COLUMNS[column]['modes']:
            raise ValueError(
                f'Weather noise of "{column}": mode must be one of '
                f'{NOISE_COLUMNS[column]["modes"]}; got {params["mode"]!r}.'
            )

        if params['range'] is not None:
            if column == WIND_DIRECTION:
                raise ValueError(
                    f'Weather noise of "{column}": range is not accepted (the wind direction '
                    'is wrapped to [0, 360)).'
                )
            value_range = _parse_value(column, 'range', params['range'])
            if not isinstance(value_range, tuple) or value_range[0] == value_range[1]:
                raise ValueError(
                    f'Weather noise of "{column}": range must be (min, max) with min < max; '
                    f'got {params["range"]}.'
                )
            params['range'] = value_range

        group = params['group']
        if group is not None:
            if not isinstance(group, str):
                raise ValueError(f'Weather noise of "{column}": group must be a string.')
            if group_tau.setdefault(group, params['tau']) != params['tau']:
                raise ValueError(
                    f'Weather noise group "{group}": all its columns must have the same tau.'
                )

        parsed[column] = {key: params[key] for key in NOISE_KEYS}

    return parsed


def sample_weather_variability(
    variability: Mapping[str, Mapping[str, Any]], np_random: np.random.Generator
) -> Dict[str, Dict[str, Any]]:
    """Draw the episode values of the noise parameters given as ``(low, high)`` ranges.

    Each range is sampled uniformly, in the order of the columns and of sigma, mu and tau.
    The columns of a group share the value of tau.

    Args:
        variability (Mapping[str, Mapping[str, Any]]): Settings returned by
            :func:`parse_weather_variability`.
        np_random (np.random.Generator): Random generator.

    Returns:
        Dict[str, Dict[str, Any]]: Copy of ``variability`` with numbers for sigma, mu and
            tau.
    """
    sampled: Dict[str, Dict[str, Any]] = {}
    group_tau: Dict[str, float] = {}

    for column, params in variability.items():
        values = dict(params)
        group = params['group']
        for key in ('sigma', 'mu', 'tau'):
            if key == 'tau' and group in group_tau:
                values[key] = group_tau[group]
            elif isinstance(params[key], tuple):
                values[key] = float(np_random.uniform(params[key][0], params[key][1]))
            else:
                values[key] = float(params[key])
        if group is not None:
            group_tau.setdefault(group, values['tau'])
        sampled[column] = values

    return sampled


def _parse_value(column: str, key: str, value: Any) -> Union[float, Tuple[float, float]]:
    """Convert a noise setting that is a number or a ``(low, high)`` pair.

    Args:
        column (str): EPW column.
        key (str): Name of the setting.
        value (Any): Value of the setting.

    Returns:
        Union[float, Tuple[float, float]]: The number or the pair.

    Raises:
        ValueError: If ``value`` is neither a number nor a pair with low <= high.
    """
    if _is_number(value):
        return float(value)
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(_is_number(v) for v in value) and value[0] <= value[1]):
        return (float(value[0]), float(value[1]))
    raise ValueError(
        f'Weather noise of "{column}": {key} must be a number or a (low, high) pair with '
        f'low <= high; got {value}.'
    )


def _is_number(value: Any) -> bool:
    """Whether a value is a real number (booleans excluded).

    Args:
        value (Any): Value.

    Returns:
        bool: True for int and float values, including NumPy scalars.
    """
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _bounds(value: Union[float, Tuple[float, float]]) -> Tuple[float, float]:
    """Lowest and highest values of a number or a ``(low, high)`` pair.

    Args:
        value (Union[float, Tuple[float, float]]): Number or pair.

    Returns:
        Tuple[float, float]: ``(low, high)``.
    """
    return value if isinstance(value, tuple) else (value, value)


# ---------------------------------- Noise ---------------------------------- #


def ornstein_uhlenbeck_process(
    data: pd.DataFrame,
    variability_config: Mapping[str, NoiseSettings],
    np_random: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Add Ornstein-Uhlenbeck noise to columns of EPW weather data.

    The noise of each column follows ``dx = (mu - x) / tau dt + sigma sqrt(2 / tau) dW``
    with ``dt`` = 1 row (one hour), starting at 0. It is applied according to the mode of
    the column:

    - ``additive``: ``value + x``. The wind direction is wrapped to [0, 360).
    - ``multiplicative``: ``value * exp(x - sigma^2 / 2)``, with mean factor ``exp(mu)``.
      Zero values (night, overcast sky, calm) stay zero.

    The results are clipped to the valid range of the column and to its ``range``;
    missing values are kept. The dependent columns are then updated:

    - Solar radiation: unchanged while the sun is below the horizon. Increases are limited
      so that the global and direct normal radiation of an hour do not exceed those of
      the clearest hour of the file with a similar solar height (clearness index envelope
      per bin of 0.05 in cos(zenith)), and the global horizontal radiation changes by
      ``d_beam * cos(zenith) + d_diffuse``.
    - Dew point: changes as the Magnus dew point of the perturbed dry bulb temperature
      and relative humidity (EnergyPlus derives the humidity ratio from both).
    - Horizontal infrared radiation: scaled with the clear-sky emissivity of Clark and
      Allen (default sky model of EnergyPlus) and the fourth power of the air temperature,
      which keeps the cloud effect of the file. Noise set for this column is applied
      after this scaling.
    - Wind direction: unchanged in calm hours (wind speed 0).

    The illuminance columns are kept: EnergyPlus computes illuminance from irradiance.

    Args:
        data (pd.DataFrame): EPW data (one row per hour, column names of the ``epw``
            package).
        variability_config (Mapping[str, NoiseSettings]): ``{EPW column: settings}`` (see
            :func:`parse_weather_variability`); ``(low, high)`` ranges are sampled with
            ``np_random``.
        np_random (Optional[np.random.Generator]): Random generator. Defaults to a new
            unseeded generator.

    Returns:
        pd.DataFrame: Copy of ``data`` with the noise.

    Raises:
        ValueError: If the settings are not valid (see :func:`parse_weather_variability`).
    """
    rng = np_random if np_random is not None else np.random.default_rng()
    config = sample_weather_variability(parse_weather_variability(variability_config), rng)
    data_mod = data.copy(deep=True)
    n = data_mod.shape[0]

    # One random sequence per group (or per column without group), in configuration order
    shocks: Dict[Tuple[str, str], np.ndarray] = {}
    noise: Dict[str, np.ndarray] = {}
    for column, params in config.items():
        key = ('group', params['group']) if params['group'] else ('column', column)
        if key not in shocks:
            shocks[key] = rng.standard_normal(n - 1)
        noise[column] = _ou_noise(shocks[key], params['sigma'], params['mu'], params['tau'])

    for column, params in config.items():
        if column != INFRARED:
            data_mod[column] = _perturb(data[column], noise[column], column, params)

    if BEAM in config or DIFFUSE in config:
        _limit_solar_radiation(data, data_mod)
    if DRY_BULB in config or RELATIVE_HUMIDITY in config:
        _update_dew_point(data, data_mod)
        _update_infrared(data, data_mod)
    if INFRARED in config:
        data_mod[INFRARED] = _perturb(data_mod[INFRARED], noise[INFRARED], INFRARED,
                                      config[INFRARED])
    if WIND_DIRECTION in config:
        calm = data_mod[WIND_SPEED].to_numpy(dtype=float) == 0
        data_mod[WIND_DIRECTION] = np.where(
            calm, data[WIND_DIRECTION].to_numpy(dtype=float), data_mod[WIND_DIRECTION]
        )

    return data_mod


def _ou_noise(shocks: np.ndarray, sigma: float, mu: float, tau: float) -> np.ndarray:
    """Ornstein-Uhlenbeck path with a time step of 1, starting at 0.

    Args:
        shocks (np.ndarray): Standard normal draws, one per step.
        sigma (float): Stationary standard deviation.
        mu (float): Mean.
        tau (float): Correlation time (steps).

    Returns:
        np.ndarray: Path with ``len(shocks) + 1`` values.
    """
    steps = (sigma * np.sqrt(2.0 / tau) * shocks).tolist()
    path = [0.0]
    x = 0.0
    for step in steps:
        x = x + (-(x - mu) / tau) + step
        path.append(x)
    return np.array(path)


def _perturb(
    values: pd.Series, noise: np.ndarray, column: str, params: Mapping[str, Any]
) -> np.ndarray:
    """Apply the noise of a column according to its mode and limits.

    Args:
        values (pd.Series): Values of the column.
        noise (np.ndarray): Ornstein-Uhlenbeck path, one value per row.
        column (str): EPW column.
        params (Mapping[str, Any]): Sampled settings of the column.

    Returns:
        np.ndarray: Perturbed values; missing values are kept.
    """
    x = values.to_numpy(dtype=float)
    if params['mode'] == 'multiplicative':
        y = x * np.exp(noise - params['sigma'] ** 2 / 2)
    else:
        y = x + noise

    if column == WIND_DIRECTION:
        y = np.mod(y, 360.0)
    else:
        low, high = NOISE_COLUMNS[column]['limits']
        if params['range'] is not None:
            low = max(low, params['range'][0])
            high = params['range'][1] if high is None else min(high, params['range'][1])
        y = np.clip(y, low, high)

    return np.where(x < NOISE_COLUMNS[column]['missing'], y, x)


# ------------------------------ Consistency ------------------------------- #


def _valid(data: pd.DataFrame, column: str) -> np.ndarray:
    """Rows of a column that hold data (below its missing-value code).

    Args:
        data (pd.DataFrame): EPW data.
        column (str): EPW column.

    Returns:
        np.ndarray: Boolean mask.
    """
    missing = NOISE_COLUMNS[column]['missing'] if column in NOISE_COLUMNS else _MISSING[column]
    return data[column].to_numpy(dtype=float) < missing


def _limit_solar_radiation(original: pd.DataFrame, data: pd.DataFrame) -> None:
    """Keep the perturbed solar radiation within physical limits and update the global one.

    Args:
        original (pd.DataFrame): EPW data without noise.
        data (pd.DataFrame): EPW data with the noisy direct normal and diffuse horizontal
            radiation, updated in place.
    """
    ehr = original[EXTRATERRESTRIAL_HORIZONTAL].to_numpy(dtype=float)
    edni = original[EXTRATERRESTRIAL_NORMAL].to_numpy(dtype=float)
    beam0 = original[BEAM].to_numpy(dtype=float)
    diffuse0 = original[DIFFUSE].to_numpy(dtype=float)
    global0 = original[GLOBAL].to_numpy(dtype=float)

    # Sun above the horizon and radiation data available
    sun = (ehr > 0) & (edni > 0)
    for column in (EXTRATERRESTRIAL_HORIZONTAL, EXTRATERRESTRIAL_NORMAL, BEAM, DIFFUSE, GLOBAL):
        sun &= _valid(original, column)
    cos_zenith = np.divide(ehr, edni, out=np.zeros_like(ehr), where=sun)

    d_beam = np.where(sun, data[BEAM].to_numpy(dtype=float) - beam0, 0.0)
    d_diffuse = np.where(sun, data[DIFFUSE].to_numpy(dtype=float) - diffuse0, 0.0)
    d_global = d_beam * cos_zenith + d_diffuse

    # Clearness indices of the clearest hour of the file in each cos(zenith) bin
    bins = np.minimum(cos_zenith / _ENVELOPE_BIN, 1 / _ENVELOPE_BIN).astype(int)
    n_bins = int(round(1 / _ENVELOPE_BIN)) + 1
    kt = np.divide(global0, ehr, out=np.zeros_like(ehr), where=sun)
    kb = np.divide(beam0, edni, out=np.zeros_like(ehr), where=sun)
    kt_max = np.zeros(n_bins)
    kb_max = np.zeros(n_bins)
    np.maximum.at(kt_max, bins[sun], kt[sun])
    np.maximum.at(kb_max, bins[sun], kb[sun])
    max_beam = np.maximum(kb_max[bins] * edni, beam0)
    max_global = np.maximum(kt_max[bins] * ehr, global0)

    # Fraction of the change kept in each hour (the same for beam and diffuse radiation)
    scale = np.ones_like(ehr)
    for change, base, limit in ((d_beam, beam0, max_beam), (d_global, global0, max_global)):
        up = change > 0
        scale[up] = np.minimum(scale[up], (limit[up] - base[up]) / change[up])

    data[BEAM] = beam0 + scale * d_beam
    data[DIFFUSE] = diffuse0 + scale * d_diffuse
    data[GLOBAL] = np.where(sun, np.maximum(global0 + scale * d_global, 0.0), global0)


def _magnus_dew_point(temperature: np.ndarray, relative_humidity: np.ndarray) -> np.ndarray:
    """Dew point from the Magnus formula over water.

    Args:
        temperature (np.ndarray): Dry bulb temperature [C].
        relative_humidity (np.ndarray): Relative humidity [%].

    Returns:
        np.ndarray: Dew point temperature [C].
    """
    gamma = (np.log(np.clip(relative_humidity, 1.0, 100.0) / 100.0)
             + _MAGNUS_B * temperature / (_MAGNUS_C + temperature))
    return _MAGNUS_C * gamma / (_MAGNUS_B - gamma)


def _update_dew_point(original: pd.DataFrame, data: pd.DataFrame) -> None:
    """Change the dew point as the perturbed dry bulb temperature and relative humidity.

    Args:
        original (pd.DataFrame): EPW data without noise.
        data (pd.DataFrame): EPW data with noise, updated in place.
    """
    valid = (_valid(original, DRY_BULB) & _valid(original, RELATIVE_HUMIDITY)
             & _valid(original, DEW_POINT))
    db0 = original[DRY_BULB].to_numpy(dtype=float)
    rh0 = original[RELATIVE_HUMIDITY].to_numpy(dtype=float)
    dp0 = original[DEW_POINT].to_numpy(dtype=float)
    db = data[DRY_BULB].to_numpy(dtype=float)
    rh = data[RELATIVE_HUMIDITY].to_numpy(dtype=float)

    dew_point = dp0 + _magnus_dew_point(db, rh) - _magnus_dew_point(db0, rh0)
    dew_point = np.clip(np.minimum(dew_point, db), *NOISE_COLUMNS[DRY_BULB]['limits'])
    data[DEW_POINT] = np.where(valid, dew_point, dp0)


def _clear_sky_emissivity(dew_point: np.ndarray) -> np.ndarray:
    """Clear-sky emissivity of Clark and Allen (1978).

    Args:
        dew_point (np.ndarray): Dew point temperature [C].

    Returns:
        np.ndarray: Emissivity.
    """
    return 0.787 + 0.764 * np.log((dew_point + 273.15) / 273.0)


def _update_infrared(original: pd.DataFrame, data: pd.DataFrame) -> None:
    """Scale the horizontal infrared radiation with the perturbed temperature and dew point.

    Args:
        original (pd.DataFrame): EPW data without noise.
        data (pd.DataFrame): EPW data with noise and updated dew point, updated in place.
    """
    valid = _valid(original, INFRARED) & _valid(original, DRY_BULB) & _valid(original, DEW_POINT)
    ir0 = original[INFRARED].to_numpy(dtype=float)
    db0 = original[DRY_BULB].to_numpy(dtype=float)
    dp0 = original[DEW_POINT].to_numpy(dtype=float)
    db = data[DRY_BULB].to_numpy(dtype=float)
    dp = data[DEW_POINT].to_numpy(dtype=float)

    ratio = (_clear_sky_emissivity(dp) / _clear_sky_emissivity(dp0)
             * ((db + 273.15) / (db0 + 273.15)) ** 4)
    data[INFRARED] = np.where(valid, ir0 * ratio, ir0)
