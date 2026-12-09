"""Create an environment with other settings and run it with a fixed action.

One week of January, 15-minute simulation step, one action per hour (held for 4 simulation
steps) and stronger noise on the outdoor temperature.

    uv run python docs/examples/environment.py
"""

import gymnasium as gym
import numpy as np

import sinergym_lite  # noqa: F401  (registers the environments)

env = gym.make(
    'Eplus-hp_hf_heating_residential-stockholm-continuous-v1',
    env_name='example-environment',  # name of the output folder
    building_config={
        'runperiod': [10, 1, 2023, 16, 1, 2023],  # start day, month, year, end day, month, year
        'timesteps_per_hour': 4,  # simulation step: 15 minutes
    },
    actions_per_hour=1,
    # EPW column: [sigma, mu, tau (hours)]
    weather_variability={'Dry Bulb Temperature': [2.0, 0.0, 24.0]},
)
variables = env.get_wrapper_attr('observation_variables')
living = variables.index('living_air_temperature')

# All valves open, supply water at 30 C
action = np.array([1, 1, 1, 1, 1, 30], dtype=np.float32)

obs, info = env.reset(seed=0)
rewards, energy_terms, comfort_terms, temperatures = [], [], [], []
truncated = False
while not truncated:
    obs, reward, terminated, truncated, info = env.step(action)
    if truncated:  # end of the run period: no simulation in this step
        break
    rewards.append(reward)
    energy_terms.append(info['energy_term'])
    comfort_terms.append(info['comfort_term'])
    temperatures.append(obs[living])
    assert len(info['substeps']) == 4  # one entry per simulation step
env.close()

print(f'Control steps: {len(rewards)}')
print(f'Mean reward: {np.mean(rewards):.3f} (energy {np.mean(energy_terms):.3f}, '
      f'comfort {np.mean(comfort_terms):.3f})')
print(f'Living room: {np.mean(temperatures):.1f} C on average')
