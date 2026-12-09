"""Train a stable-baselines3 agent without scripts/rl.py: PPO on one-week episodes with a
reduced observation and normalised observations and rewards, then one deterministic episode.

    uv run python docs/examples/train_sb3.py
"""

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sinergym_lite.utils.evaluation import make_env
from sinergym_lite.utils.wrappers import DatetimeWrapper, ObservationFilter

ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
WEEK = [10, 1, 2023, 16, 1, 2023]  # 336 control steps of 30 minutes


def make():
    """Create the training environment with the observation of the agent.

    Returns:
        gym.Env: Discrete environment on one week, with a reduced observation and the date
        encoded with sine and cosine.
    """
    env = make_env('Eplus-hp_hf_heating_residential-stockholm-discrete-v1', runperiod=WEEK)
    env = ObservationFilter(env, [
        'month', 'hour', 'outdoor_temperature', *[f'{z}_air_temperature' for z in ZONES],
        *[f'{z}_slab_temperature' for z in ZONES], 'hvac_electricity_demand_rate',
    ])
    return DatetimeWrapper(env)


venv = VecNormalize(DummyVecEnv([make]), norm_obs=True, norm_reward=True)
model = PPO('MlpPolicy', venv, n_steps=336, batch_size=56, n_epochs=5, seed=0, device='cpu')
model.learn(total_timesteps=3 * 336)

# Deterministic episode, with the normalisation statistics frozen
venv.training = False
venv.norm_reward = False
venv.seed(1000)
obs = venv.reset()
total, steps, done = 0.0, 0, False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, rewards, dones, infos = venv.step(action)
    total += float(rewards[0])
    steps += 1
    done = bool(dones[0])
venv.close()
print(f'Evaluation: {steps} steps, cumulative reward {total:.1f}')
