"""Stack wrappers: random setpoints, a reduced observation, date encoding and a single
Discrete action space, then run random actions.

    uv run python docs/examples/stacked_wrappers.py
"""

import gymnasium as gym

import sinergym_lite  # noqa: F401  (registers the environments)
from sinergym_lite.utils.wrappers import (
    DatetimeWrapper,
    MultiDiscreteToDiscrete,
    ObservationFilter,
    RandomSetpoints,
)

env = gym.make(
    'Eplus-hp_hf_heating_residential-stockholm-discrete-v1',
    building_config={'runperiod': [10, 1, 2023, 12, 1, 2023], 'timesteps_per_hour': 2},
)
# A new setpoint in every zone every 6 hours on average
env = RandomSetpoints(env, setpoint_range=(19, 22), interval_hours=6)
env = ObservationFilter(env, [
    'month', 'day_of_month', 'hour', 'outdoor_temperature',
    'living_air_temperature', 'living_air_temperature_setpoint',
    'kitchen_air_temperature', 'kitchen_air_temperature_setpoint',
])
env = DatetimeWrapper(env)  # month, day_of_month, hour -> cosine and sine
env = MultiDiscreteToDiscrete(env)  # Discrete(672)

print('Observation:', env.get_wrapper_attr('observation_variables'))
print('Action space:', env.action_space)

obs, info = env.reset(seed=1)
for _ in range(6):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f'action {action:3d} -> actuators {info["action"]}, '
          f'setpoints {info["setpoints"]}, reward {reward:.3f}')
env.close()
