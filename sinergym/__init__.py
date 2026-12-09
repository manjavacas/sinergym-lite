"""Sinergym lite: EnergyPlus building simulations as Gymnasium environments.

Importing the package registers the environments defined in
``sinergym/data/default_configuration`` (see :func:`ids`).
"""

import warnings

# Known warnings of third-party dependencies
warnings.filterwarnings('ignore', message='.*epw.data submodule is not installed.*')
warnings.filterwarnings(
    'ignore',
    message=r"The '(repr|frozen)' attribute with value .* was provided to the `Field\(\)` function",
)

import os  # noqa: E402
from typing import List  # noqa: E402

import gymnasium as gym  # noqa: E402
import yaml  # noqa: E402
from gymnasium.envs.registration import WrapperSpec, register  # noqa: E402

from sinergym.utils.common import (  # noqa: E402
    convert_conf_to_env_parameters,
    import_from_path,
    parse_space,
)

try:
    from importlib.metadata import version as _get_version

    __version__ = _get_version('sinergym')
except Exception:
    import tomllib

    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'pyproject.toml'), 'rb') as f:
        __version__ = tomllib.load(f)['project']['version']


def register_envs_from_yaml(yaml_path: str) -> None:
    """Register the environments defined in a YAML configuration file.

    For each weather file, ``Eplus-<id_base>-<weather>-continuous-v1`` is registered
    (unless ``only_discrete`` is true) and, when ``action_space_discrete`` is set, a
    ``-discrete-v1`` version wrapped with :class:`~sinergym.utils.wrappers.DiscretizeEnv`
    and the mapping ``DEFAULT_<ID_BASE>_DISCRETE_FUNCTION`` of
    :mod:`sinergym.utils.constants`. Stochastic (``-stochastic-v1``) versions are
    registered when ``weather_variability`` is set.

    Args:
        yaml_path (str): Path to the YAML configuration file.
    """
    with open(yaml_path, 'r') as yaml_conf:
        conf = yaml.safe_load(yaml_conf)

    for env_id, env_kwargs in convert_conf_to_env_parameters(conf).items():
        if not conf.get('only_discrete', False):
            register(id=env_id, entry_point='sinergym.envs:EplusEnv', kwargs=env_kwargs)

        if conf.get('action_space_discrete'):
            action_mapping = import_from_path(
                f'sinergym.utils.constants:DEFAULT_{conf["id_base"].upper()}_DISCRETE_FUNCTION'
            )
            discrete_wrapper = WrapperSpec(
                name='DiscretizeEnv',
                entry_point='sinergym.utils.wrappers:DiscretizeEnv',
                kwargs={
                    'discrete_space': parse_space(conf['action_space_discrete']),
                    'action_mapping': action_mapping,
                },
            )
            register(
                id=env_id.replace('continuous', 'discrete'),
                entry_point='sinergym.envs:EplusEnv',
                additional_wrappers=(discrete_wrapper,),
                kwargs={
                    **env_kwargs,
                    'env_name': env_kwargs['env_name'].replace('continuous', 'discrete'),
                },
            )


def ids() -> List[str]:
    """Return the ids of the registered Sinergym environments."""
    return [env_id for env_id in gym.envs.registration.registry if env_id.startswith('Eplus')]


_configuration_path = os.path.join(os.path.dirname(__file__), 'data', 'default_configuration')
for _file in sorted(os.listdir(_configuration_path)):
    if _file.endswith(('.yaml', '.yml')):
        register_envs_from_yaml(os.path.join(_configuration_path, _file))
