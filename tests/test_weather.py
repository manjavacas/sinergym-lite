"""Tests of the weather noise (sinergym_lite.utils.weather) on the Stockholm weather file.

Run with: uv run pytest tests/test_weather.py
"""

import os

import numpy as np
import pytest
from epw.weather import Weather

from sinergym_lite.utils.constants import PKG_DATA_PATH
from sinergym_lite.utils.weather import (
    ornstein_uhlenbeck_process,
    parse_weather_variability,
    sample_weather_variability,
)

EPW = os.path.join(PKG_DATA_PATH, 'weather', 'SWE_Stockholm.Arlanda.024600_IWEC.epw')
SOLAR = {
    'Direct Normal Radiation': {'sigma': 0.3, 'tau': 6, 'mode': 'multiplicative',
                                'group': 'solar'},
    'Diffuse Horizontal Radiation': {'sigma': 0.3, 'tau': 6, 'mode': 'multiplicative',
                                     'group': 'solar'},
}


@pytest.fixture(scope='module')
def weather():
    """Data frame of the Stockholm weather file."""
    data = Weather()
    data.read(EPW)
    return data.dataframe


def noisy(weather, config, seed=0):
    """Weather data with noise."""
    return ornstein_uhlenbeck_process(weather, config, np.random.default_rng(seed))


def column(data, name):
    """Column of a data frame as a float array."""
    return data[name].to_numpy(dtype=float)


def magnus(temperature, humidity):
    """Magnus dew point over water."""
    gamma = np.log(np.clip(humidity, 1, 100) / 100) + 17.625 * temperature / (243.04 + temperature)
    return 243.04 * gamma / (17.625 - gamma)


# --------------------------------- Settings --------------------------------- #


def test_settings_forms():
    """The tuple form is additive noise; the dict form fills the optional keys."""
    parsed = parse_weather_variability({
        'Dry Bulb Temperature': [1, 0, 24],
        'Relative Humidity': ([2, 5], 0, 24, [0, 90]),
        'Wind Speed': {'sigma': 0.2, 'tau': 10, 'mode': 'multiplicative'},
    })
    assert parsed['Dry Bulb Temperature'] == {
        'sigma': 1.0, 'mu': 0.0, 'tau': 24.0, 'mode': 'additive', 'range': None, 'group': None}
    assert parsed['Relative Humidity']['sigma'] == (2.0, 5.0)
    assert parsed['Relative Humidity']['range'] == (0.0, 90.0)
    assert parsed['Wind Speed']['mode'] == 'multiplicative'
    assert parse_weather_variability(None) == {}


@pytest.mark.parametrize('config, message', [
    ({'Snow Depth': [1, 0, 24]}, 'not supported'),
    ({'Dew Point Temperature': [1, 0, 24]}, 'computed from'),
    ({'Global Horizontal Radiation': [1, 0, 24]}, 'computed from'),
    ({'Dry Bulb Temperature': {'sigma': 0.1, 'tau': 24, 'mode': 'multiplicative'}}, 'mode'),
    ({'Wind Direction': [10, 0, 6, [0, 180]]}, 'wrapped'),
    ({'Wind Speed': {'sigma': 0.2, 'tau': 0.5}}, 'tau'),
    ({'Wind Speed': {'sigma': -0.2, 'tau': 6}}, 'sigma'),
    ({'Wind Speed': {'sigma': [0.3, 0.2], 'tau': 6}}, 'low <= high'),
    ({'Wind Speed': {'sigma': 0.2}}, 'missing keys'),
    ({'Wind Speed': {'sigma': 0.2, 'tau': 6, 'scale': 2}}, 'unknown keys'),
    ({'Wind Speed': [0.2, 0, 6, [0, 40], 1]}, 'must be'),
    ({'Wind Speed': [0.2, 0, 6, [5, 5]]}, 'min < max'),
    ({'Direct Normal Radiation': {'sigma': 0.1, 'tau': 6, 'group': 'sky'},
      'Diffuse Horizontal Radiation': {'sigma': 0.1, 'tau': 3, 'group': 'sky'}}, 'same tau'),
])
def test_invalid_settings(config, message):
    """Columns that do not accept noise and invalid settings raise ValueError."""
    with pytest.raises(ValueError, match=message):
        parse_weather_variability(config)


def test_sampling():
    """Ranges are drawn inside their bounds, and the columns of a group share tau."""
    parsed = parse_weather_variability({
        'Direct Normal Radiation': {'sigma': [0.1, 0.2], 'tau': [2, 8], 'group': 'sky',
                                    'mode': 'multiplicative'},
        'Diffuse Horizontal Radiation': {'sigma': 0.1, 'tau': [2, 8], 'group': 'sky',
                                         'mode': 'multiplicative'},
    })
    sampled = sample_weather_variability(parsed, np.random.default_rng(0))
    beam, diffuse = sampled['Direct Normal Radiation'], sampled['Diffuse Horizontal Radiation']
    assert 0.1 <= beam['sigma'] <= 0.2 and 2 <= beam['tau'] <= 8
    assert beam['tau'] == diffuse['tau']


# ----------------------------------- Noise ----------------------------------- #


def test_reproducibility(weather):
    """The same seed gives the same weather; another seed a different one."""
    config = {'Dry Bulb Temperature': [1, 0, 24], **SOLAR}
    first, again, other = noisy(weather, config), noisy(weather, config), noisy(weather, config, 1)
    assert first.equals(again)
    assert not first.equals(other)


def test_additive_noise(weather):
    """The additive noise has the configured standard deviation."""
    data = noisy(weather, {'Dry Bulb Temperature': [1.0, 0, 24]})
    noise = column(data, 'Dry Bulb Temperature') - column(weather, 'Dry Bulb Temperature')
    assert 0.8 < noise.std() < 1.2


def test_multiplicative_noise(weather):
    """Multiplicative noise keeps calm hours calm and the mean wind speed."""
    data = noisy(weather, {'Wind Speed': {'sigma': 0.2, 'tau': 10, 'mode': 'multiplicative'}})
    original, perturbed = column(weather, 'Wind Speed'), column(data, 'Wind Speed')
    assert np.all(perturbed[original == 0] == 0)
    assert abs(perturbed.mean() / original.mean() - 1) < 0.05
    assert perturbed.max() <= 40


def test_solar_radiation(weather):
    """Solar radiation: no change at night, same factor for beam and diffuse radiation,
    global radiation updated and no hour clearer than the clearest hour of the file at
    the same solar height."""
    data = noisy(weather, SOLAR)
    ehr = column(weather, 'Extraterrestrial Horizontal Radiation')
    edni = column(weather, 'Extraterrestrial Direct Normal Radiation')
    sun = ehr > 0
    cos_zenith = np.divide(ehr, edni, out=np.zeros_like(ehr), where=sun)
    beam0, diffuse0, global0 = (column(weather, c) for c in (
        'Direct Normal Radiation', 'Diffuse Horizontal Radiation', 'Global Horizontal Radiation'))
    beam, diffuse, global_ = (column(data, c) for c in (
        'Direct Normal Radiation', 'Diffuse Horizontal Radiation', 'Global Horizontal Radiation'))

    for before, after in ((beam0, beam), (diffuse0, diffuse), (global0, global_)):
        np.testing.assert_array_equal(after[~sun], before[~sun])
        assert after.min() >= 0
    assert not np.allclose(beam, beam0)

    # Global = beam * cos(zenith) + diffuse, with the deviation of the file
    np.testing.assert_allclose(global_ - beam * cos_zenith - diffuse,
                               global0 - beam0 * cos_zenith - diffuse0, atol=1e-9)

    # Same factor for beam and diffuse radiation: the diffuse fraction is kept
    both = (beam0 > 0) & (diffuse0 > 0)
    np.testing.assert_allclose(beam[both] / beam0[both], diffuse[both] / diffuse0[both])

    # Clearness indices inside the envelope of the file
    bins = np.minimum(cos_zenith / 0.05, 20).astype(int)
    for value0, value, reference in ((global0, global_, ehr), (beam0, beam, edni)):
        index0 = np.divide(value0, reference, out=np.zeros_like(ehr), where=sun)
        index = np.divide(value, reference, out=np.zeros_like(ehr), where=sun)
        envelope = np.zeros(21)
        np.maximum.at(envelope, bins[sun], index0[sun])
        assert np.all(index[sun] <= envelope[bins[sun]] + 1e-9)


def test_wind_direction(weather):
    """The wind direction is wrapped to [0, 360) and kept in calm hours."""
    data = noisy(weather, {'Wind Direction': [90, 0, 12]})
    direction0, direction = column(weather, 'Wind Direction'), column(data, 'Wind Direction')
    assert direction.min() >= 0 and direction.max() < 360
    calm = column(weather, 'Wind Speed') == 0
    np.testing.assert_array_equal(direction[calm], direction0[calm])
    assert np.mean(direction[~calm] != direction0[~calm]) > 0.99


def test_humidity_and_sky_radiation(weather):
    """Dew point and sky infrared radiation follow the dry bulb temperature and the
    relative humidity."""
    data = noisy(weather, {'Dry Bulb Temperature': [2, 0, 24],
                           'Relative Humidity': [5, 0, 24]})
    db0, rh0, dp0, ir0 = (column(weather, c) for c in (
        'Dry Bulb Temperature', 'Relative Humidity', 'Dew Point Temperature',
        'Horizontal Infrared Radiation Intensity'))
    db, rh, dp, ir = (column(data, c) for c in (
        'Dry Bulb Temperature', 'Relative Humidity', 'Dew Point Temperature',
        'Horizontal Infrared Radiation Intensity'))

    assert rh.min() >= 0 and rh.max() <= 100
    assert np.all(dp <= db)
    below = dp < db
    np.testing.assert_allclose(dp[below] - magnus(db, rh)[below],
                               (dp0 - magnus(db0, rh0))[below], atol=1e-9)

    def emissivity(dew_point):
        """Clear-sky emissivity of Clark and Allen."""
        return 0.787 + 0.764 * np.log((dew_point + 273.15) / 273)

    expected = ir0 * emissivity(dp) / emissivity(dp0) * ((db + 273.15) / (db0 + 273.15)) ** 4
    np.testing.assert_allclose(ir, expected)
    # Warmer air, warmer sky
    assert np.corrcoef(db - db0, ir - ir0)[0, 1] > 0.9


def test_missing_values(weather):
    """Missing values of the weather file are never changed."""
    data = weather.copy()
    missing = {'Dry Bulb Temperature': 99.9, 'Relative Humidity': 999,
               'Direct Normal Radiation': 9999, 'Wind Speed': 999,
               'Horizontal Infrared Radiation Intensity': 9999}
    rows = [4000, 4001, 4002]
    for name, code in missing.items():
        data[name] = data[name].astype(float)
        data.loc[rows, name] = code
    config = {'Dry Bulb Temperature': [2, 0, 24], 'Relative Humidity': [5, 0, 24],
              'Wind Speed': {'sigma': 0.3, 'tau': 10, 'mode': 'multiplicative'},
              'Horizontal Infrared Radiation Intensity': [5, 0, 24], **SOLAR}
    result = noisy(data, config)
    for name, code in missing.items():
        assert np.all(result.loc[rows, name] == code), name
