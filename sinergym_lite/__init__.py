"""sinergym-lite: EnergyPlus building simulations as Gymnasium environments.

Importing the package registers the environments defined in
``sinergym_lite/data/default_configuration`` (see :func:`ids`).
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

from sinergym_lite.utils.common import (  # noqa: E402
    convert_conf_to_env_parameters,
    parse_action_spaces,
)

try:
    from importlib.metadata import version as _get_version

    __version__ = _get_version('sinergym-lite')
except Exception:
    import tomllib

    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'pyproject.toml'), 'rb') as f:
        __version__ = tomllib.load(f)['project']['version']


def register_envs_from_yaml(yaml_path: str) -> None:
    """Register the environments defined in a YAML configuration file.

    One environment ``Eplus-<id_base>-<weather key>-<action space>-v1`` is registered for
    each weather file and each entry of ``action_spaces``. Its action space is the one of
    the entry, mapped to the actuator values by
    :class:`~sinergym_lite.utils.wrappers.ActionMapping`. Weather noise
    (``weather_variability``) is applied by default; ``gym.make(env_id,
    weather_variability=None)`` disables it.

    Args:
        yaml_path (str): Path to the YAML configuration file.
    """
    with open(yaml_path, 'r') as yaml_conf:
        conf = yaml.safe_load(yaml_conf)

    action_spaces = parse_action_spaces(conf)
    for base_id, env_kwargs in convert_conf_to_env_parameters(conf).items():
        for name, (space, mapping) in action_spaces.items():
            env_id = f'{base_id}-{name}-v1'
            action_mapping = WrapperSpec(
                name='ActionMapping',
                entry_point='sinergym_lite.utils.wrappers:ActionMapping',
                kwargs={'action_space': space, 'mapping': mapping},
            )
            register(
                id=env_id,
                entry_point='sinergym_lite.envs:EplusEnv',
                additional_wrappers=(action_mapping,),
                kwargs={**env_kwargs, 'env_name': env_id},
            )


def ids() -> List[str]:
    """Ids of the registered sinergym-lite environments.

    Returns:
        List[str]: Ids of the environments of the Gymnasium registry that start with
        ``Eplus``, in registration order.
    """
    return [env_id for env_id in gym.envs.registration.registry if env_id.startswith('Eplus')]


_configuration_path = os.path.join(os.path.dirname(__file__), 'data', 'default_configuration')
for _file in sorted(os.listdir(_configuration_path)):
    if _file.endswith(('.yaml', '.yml')):
        register_envs_from_yaml(os.path.join(_configuration_path, _file))
