"""Smoke test: run one episode of the radiant residential building with random actions."""

import logging

import gymnasium as gym

import sinergym
from sinergym.utils.logger import TerminalLogger
from sinergym.utils.wrappers import CSVLogger, LoggerWrapper

logger = TerminalLogger().getLogger(name='MAIN', level=logging.INFO)

# Available ids: Eplus-radiant-{hot,mixed,cool,stockholm}-discrete[-stochastic]-v1
logger.info(f'Registered environments: {sinergym.ids()}')

env = gym.make('Eplus-radiant-hot-discrete-v1')
env = LoggerWrapper(env)
env = CSVLogger(env)

obs, info = env.reset()
terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

logger.info(f'Episode {env.get_wrapper_attr("episode")} finished.')
env.close()
