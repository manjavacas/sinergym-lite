"""Weather variability: default noise, custom settings, settings of one episode and noise
applied to a weather file without an environment.

One week of January with a fixed action. The script prints how much each outdoor variable
observed by the agent changes with the registered noise, with the settings of one episode
and with custom settings, and writes a noisy copy of the weather file.

    uv run python docs/examples/weather_variability.py
"""

import math
import os

import gymnasium as gym
import numpy as np
from epw.weather import Weather

import sinergym_lite  # noqa: F401  (registers the environments)
from sinergym_lite.utils.constants import OUTPUT_DIR, PKG_DATA_PATH
from sinergym_lite.utils.weather import ornstein_uhlenbeck_process

ENV_ID = 'Eplus-hp_hf_heating_residential-stockholm-continuous-v1'
WEEK = {'runperiod': [10, 1, 2023, 16, 1, 2023]}
OUTDOOR = ['outdoor_temperature', 'outdoor_humidity', 'direct_solar_radiation',
           'diffuse_solar_radiation', 'wind_speed', 'wind_direction']
LABELS = ['T [C]', 'RH [%]', 'Beam', 'Diffuse', 'Wind', 'Dir [deg]']
ACTION = np.array([1, 1, 1, 1, 1, 30], dtype=np.float32)  # all valves open, supply 30 C

# Custom settings: {EPW column: settings}
CUSTOM = {
    # sigma drawn in [1, 3] C at every episode, correlation time of two days
    'Dry Bulb Temperature': {'sigma': [1.0, 3.0], 'tau': 48.0},
    # Cloudier weather: one factor for beam and diffuse radiation, with mean 0.8
    'Direct Normal Radiation': {'sigma': 0.3, 'mu': math.log(0.8), 'tau': 6.0,
                                'mode': 'multiplicative', 'group': 'solar'},
    'Diffuse Horizontal Radiation': {'sigma': 0.3, 'mu': math.log(0.8), 'tau': 6.0,
                                     'mode': 'multiplicative', 'group': 'solar'},
    # Short form [sigma, mu, tau, [min, max]]: additive noise clipped to [0, 15] m/s
    'Wind Speed': [1.0, 0.0, 10.0, [0.0, 15.0]],
}


def outdoor_conditions(env, seed=None, options=None):
    """Run one episode with a fixed action; return the outdoor conditions, one row per step."""
    names = env.get_wrapper_attr('observation_variables')
    index = [names.index(name) for name in OUTDOOR]
    obs, _ = env.reset(seed=seed, options=options)
    rows = []
    while True:
        obs, _, terminated, truncated, _ = env.step(ACTION)
        if terminated or truncated:
            break
        rows.append(obs[index])
    return np.array(rows)


def show(title, values):
    """Print one value per outdoor variable."""
    print(f'{title:36s}' + ''.join(f'{value:10.1f}' for value in values))


def show_change(title, rows, reference):
    """Print the mean absolute change of each outdoor variable from the episode without
    noise (wind direction: smallest angle)."""
    change = rows - reference
    change[:, -1] = (change[:, -1] + 180) % 360 - 180
    show(title, np.abs(change).mean(axis=0))


print(f'{"":36s}' + ''.join(f'{label:>10s}' for label in LABELS))

# 1. Registered environment. An episode without noise (option of this reset only)
env = gym.make(ENV_ID, env_name='weather-variability', building_config=WEEK)
reference = outdoor_conditions(env, options={'weather_variability': None})
show('Without noise: mean', reference.mean(axis=0))
print('Mean |change| from the weather file:')

# 2. Default noise, applied at every reset without options
show_change('  Default noise, seed 0', outdoor_conditions(env, seed=0), reference)
settings = env.unwrapped.model.weather_variability_config  # values drawn for the episode
print(f'{"":36s}(relative humidity sigma: {settings["Relative Humidity"]["sigma"]:.2f} %)')
show_change('  Default noise, seed 1', outdoor_conditions(env, seed=1), reference)

# 3. Other settings for one episode: they replace the default ones as a whole
wind_only = {'weather_variability': {'Wind Speed': [1.0, 0.0, 10.0]}}
show_change('  Wind noise only, seed 0', outdoor_conditions(env, seed=0, options=wind_only),
            reference)
env.close()

# 4. Custom settings for every episode
env = gym.make(ENV_ID, env_name='weather-variability', building_config=WEEK,
               weather_variability=CUSTOM)
show_change('  Custom settings, seed 0', outdoor_conditions(env, seed=0), reference)
env.close()

# 5. Noise on a weather file without an environment (one year, same rules)
weather = Weather()
weather.read(os.path.join(PKG_DATA_PATH, 'weather', 'SWE_Stockholm.Arlanda.024600_IWEC.epw'))
default_settings = gym.spec(ENV_ID).kwargs['weather_variability']
original = weather.dataframe
weather.dataframe = ornstein_uhlenbeck_process(original, default_settings,
                                               np.random.default_rng(0))
os.makedirs(OUTPUT_DIR, exist_ok=True)
path = os.path.join(OUTPUT_DIR, 'stockholm_noisy.epw')
weather.write(path)
print(f'\nNoisy weather file: {path}')
for column in ('Dry Bulb Temperature', 'Dew Point Temperature', 'Global Horizontal Radiation',
               'Horizontal Infrared Radiation Intensity', 'Wind Speed'):
    before, after = original[column].mean(), weather.dataframe[column].mean()
    print(f'  {column:42s} mean {before:7.2f} -> {after:7.2f}')
