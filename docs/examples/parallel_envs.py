"""Simulate several environments in parallel with SubprocVecEnv and train PPO on them.

Each environment runs its own EnergyPlus simulation in a separate process, so the episodes
are simulated on several CPU cores. The main module must be guarded with
``if __name__ == '__main__'``, because the subprocesses import it.

    uv run python docs/examples/parallel_envs.py
"""

import time
from typing import Callable

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from sinergym_lite.utils.evaluation import make_env

N_ENVS = 4
WEEK = [10, 1, 2023, 16, 1, 2023]  # 336 control steps of 30 minutes


def make(index: int) -> Callable[[], gym.Env]:
    """Function that creates the environment ``index`` in its subprocess.

    Args:
        index (int): Index of the environment, used in its output folder.

    Returns:
        Callable[[], gym.Env]: Function without arguments that creates the environment.
    """

    def init() -> gym.Env:
        """Create the environment, without progress bar (several processes share the
        terminal).

        Returns:
            gym.Env: Discrete environment on one week.
        """
        return make_env('Eplus-hp_hf_heating_residential-stockholm-discrete-v1',
                        env_name=f'parallel-{index}', runperiod=WEEK, show_progress=False)

    return init


if __name__ == '__main__':
    venv = VecNormalize(VecMonitor(SubprocVecEnv([make(i) for i in range(N_ENVS)])))
    # seed=0: environment i is reset with seed i, so each one has its own weather noise
    model = PPO('MlpPolicy', venv, n_steps=336, batch_size=112, n_epochs=5, seed=0,
                device='cpu')
    start = time.time()
    model.learn(total_timesteps=2 * N_ENVS * 336)  # 2 episodes per environment
    print(f'{2 * N_ENVS} episodes in {time.time() - start:.0f} s '
          f'({N_ENVS} environments in parallel)')
    venv.close()
