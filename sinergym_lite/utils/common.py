"""Helper functions: dynamic imports, dates, weather noise and parsing of the YAML
environment configuration."""

import importlib
import importlib.util
import os
from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import pandas as pd
from eppy.modeleditor import IDF

from sinergym_lite.utils.constants import LOG_COMMON_LEVEL
from sinergym_lite.utils.logger import TerminalLogger

logger = TerminalLogger().getLogger(name='COMMON', level=LOG_COMMON_LEVEL)


# ------------------------------------ Imports ------------------------------------ #


def import_from_path(dotted_or_file_path: str) -> Any:
    """Import an attribute (class, function...) from a module or a Python file.

    Args:
        dotted_or_file_path (str): ``'package.module:attribute'`` or
            ``'/path/to/file.py:attribute'``.

    Returns:
        Any: The imported attribute.

    Raises:
        ValueError: If the string has no ``:``.
        ImportError: If the module or the attribute cannot be loaded.
    """
    if ':' not in dotted_or_file_path:
        raise ValueError(
            f"Invalid format: '{dotted_or_file_path}'. Expected 'module:attr' or 'file.py:attr'."
        )
    path_part, attr_name = dotted_or_file_path.split(':', 1)

    if os.path.isfile(path_part):
        module_name = os.path.splitext(os.path.basename(path_part))[0]
        spec = importlib.util.spec_from_file_location(module_name, path_part)
        if spec is None or spec.loader is None:
            raise ImportError(f'Cannot load module from file: {path_part}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(path_part)

    try:
        return getattr(module, attr_name)
    except AttributeError:
        raise ImportError(f"Module '{path_part}' does not have attribute '{attr_name}'")


# ------------------------------------ Dates ------------------------------------ #


def get_delta_seconds(
    st_year: int, st_mon: int, st_day: int, end_year: int, end_mon: int, end_day: int
) -> float:
    """Seconds from the start of the first day to the end of the last day (both included).

    Args:
        st_year (int): Start year.
        st_mon (int): Start month.
        st_day (int): Start day.
        end_year (int): End year.
        end_mon (int): End month.
        end_day (int): End day.

    Returns:
        float: Duration in seconds.
    """
    start_time = datetime(st_year, st_mon, st_day)
    end_time = datetime(end_year, end_mon, end_day) + timedelta(days=1)
    return (end_time - start_time).total_seconds()


# ------------------------------- Building model ------------------------------- #


def eppy_element_to_dict(element: IDF) -> Dict[str, Dict[str, str]]:
    """Convert an eppy (IDF) object into an epJSON object.

    Args:
        element (IDF): eppy object, e.g. a ``SizingPeriod:DesignDay`` read from a DDY file.

    Returns:
        Dict[str, Dict[str, str]]: ``{object name: {field: value}}`` with epJSON field names.
    """
    fields = {
        fieldname.lower().replace('drybulb', 'dry_bulb'): (
            'WetBulb' if (value := element[fieldname]) == 'Wetbulb' else value  # type: ignore
        )
        for fieldname in element.fieldnames  # type: ignore
        if fieldname not in {'Name', 'key'} and element[fieldname] != ''  # type: ignore
    }
    return {getattr(element, 'Name', '').lower(): fields}


# ------------------------------- Weather noise ------------------------------- #


def ornstein_uhlenbeck_process(
    data: pd.DataFrame,
    variability_config: Dict[
        str,
        Union[Tuple[float, float, float], Tuple[float, float, float, Tuple[float, float]]],
    ],
    np_random: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Add Ornstein-Uhlenbeck noise to columns of a weather data frame.

    The noise follows ``dx = -(x - mu) / tau dt + sigma sqrt(2 / tau) dW`` with ``dt`` = 1
    row (one hour in an EPW file).

    Args:
        data (pd.DataFrame): Weather data (one row per time step).
        variability_config (Dict): ``{column: (sigma, mu, tau)}`` or
            ``{column: (sigma, mu, tau, (min, max))}``; the optional range clips the result.
        np_random (Optional[np.random.Generator]): Random generator. Defaults to a new
            unseeded generator.

    Returns:
        pd.DataFrame: Copy of ``data`` with the noise added.

    Raises:
        ValueError: If the parameters of a column do not have 3 or 4 elements.
    """
    data_mod = deepcopy(data)
    rng = np_random if np_random is not None else np.random.default_rng()
    n = data_mod.shape[0]
    dt = 1.0

    for variable, params in variability_config.items():
        if len(params) == 3:
            sigma, mu, tau = params
            var_range = None
        elif len(params) == 4:
            sigma, mu, tau, var_range = params
        else:
            raise ValueError(
                f"Invalid parameters for variable '{variable}': {params}. "
                'Expected (sigma, mu, tau) or (sigma, mu, tau, var_range).'
            )

        sigma_bis = sigma * np.sqrt(2.0 / tau)
        noise = np.zeros(n)
        for i in range(n - 1):
            noise[i + 1] = (
                noise[i]
                + dt * (-(noise[i] - mu) / tau)
                + sigma_bis * np.sqrt(dt) * rng.standard_normal()
            )
        data_mod[variable] += noise

        if var_range is not None:
            data_mod[variable] = data_mod[variable].clip(lower=var_range[0], upper=var_range[1])

    return data_mod


# ---------------------------- YAML configuration ---------------------------- #


def parse_variables_settings(variables: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """Convert the ``variables`` section of the YAML configuration.

    Each entry is ``{EnergyPlus variable: {variable_names: ..., keys: ...}}``, where
    ``variable_names`` and ``keys`` can be: a name and a key; a name and a list of keys
    (observation names are ``<key>_<name>``, lower case); or two lists of the same length.

    Args:
        variables (Dict[str, Any]): ``variables`` section of the YAML file.

    Returns:
        Dict[str, Tuple[str, str]]: ``{observation name: (EnergyPlus variable, key)}``.

    Raises:
        ValueError: If the lists of names and keys have different lengths.
        RuntimeError: If the format is not one of the above.
    """
    output = {}
    for variable, specification in variables.items():
        var_names = specification['variable_names']
        keys = specification['keys']

        if isinstance(var_names, str) and isinstance(keys, str):
            output[var_names] = (variable, keys)
        elif isinstance(var_names, str) and isinstance(keys, list):
            for key in keys:
                output[key.lower().replace(' ', '_') + '_' + var_names] = (variable, key)
        elif isinstance(var_names, list) and isinstance(keys, list):
            if len(var_names) != len(keys):
                raise ValueError(
                    f"'variable_names' and 'keys' must have the same length in {variable}"
                )
            for var_name, key in zip(var_names, keys):
                output[var_name] = (variable, key)
        else:
            logger.error(f'Invalid variable_names or keys format in {variable}')
            raise RuntimeError(f'Invalid variable_names or keys format in {variable}')

    return output


def parse_meters_settings(meters: Dict[str, str]) -> Dict[str, str]:
    """Convert the ``meters`` section of the YAML configuration.

    Args:
        meters (Dict[str, str]): ``{EnergyPlus meter: observation name}``.

    Returns:
        Dict[str, str]: ``{observation name: EnergyPlus meter}``.
    """
    return {v: k for k, v in meters.items()}


def parse_actuators_settings(
    actuators: Dict[str, Dict[str, str]],
) -> Dict[str, Tuple[str, str, str]]:
    """Convert the ``actuators`` (or ``context``) section of the YAML configuration.

    Args:
        actuators (Dict[str, Dict[str, str]]): ``{actuated component: {variable_name,
            element_type, value_type}}``.

    Returns:
        Dict[str, Tuple[str, str, str]]: ``{action name: (element type, value type,
        actuated component)}``.
    """
    return {
        spec['variable_name']: (spec['element_type'], spec['value_type'], name)
        for name, spec in actuators.items()
    }


def parse_space(expression: str) -> gym.Space:
    """Build a Gymnasium space from its Python expression in the YAML configuration.

    Args:
        expression (str): e.g. ``'gym.spaces.MultiDiscrete(nvec=np.array([2, 21]))'``.
            Only the names ``gym`` and ``np`` are available.

    Returns:
        gym.Space: The space.
    """
    return eval(expression, {'__builtins__': {}, 'gym': gym, 'np': np})


def parse_action_spaces(conf: Dict[str, Any]) -> Dict[str, Tuple[gym.Space, Callable[[Any], Any]]]:
    """Read the ``action_spaces`` section of the YAML configuration.

    Args:
        conf (Dict[str, Any]): Content of the YAML configuration file. Each entry of
            ``action_spaces`` is ``{name: {space: <expression>, mapping: <module:function>}}``.

    Returns:
        Dict[str, Tuple[gym.Space, Callable[[Any], Any]]]: ``{name: (space exposed to the
        agent, function that maps its actions to the actuator values)}``.
    """
    return {
        name: (parse_space(spec['space']), import_from_path(spec['mapping']))
        for name, spec in conf['action_spaces'].items()
    }


def convert_conf_to_env_parameters(conf: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Build the constructor arguments of the environments of a YAML configuration.

    One set of arguments is created for each weather file, with the key
    ``Eplus-<id_base>-<weather key>``. The environment ids add the name of the action space
    (see :func:`sinergym_lite.register_envs_from_yaml`).

    Args:
        conf (Dict[str, Any]): Content of the YAML configuration file.

    Returns:
        Dict[str, Dict[str, Any]]: ``{Eplus-<id_base>-<weather key>: EplusEnv keyword
        arguments}`` (without ``env_name``).

    Raises:
        ValueError: If the numbers of weather files and weather keys differ.
    """
    variables = parse_variables_settings(conf['variables'])
    meters = parse_meters_settings(conf['meters'])
    actuators = parse_actuators_settings(conf['actuators'])
    context = parse_actuators_settings(conf['context'])

    weather_keys = conf['weather_specification']['keys']
    weather_files = conf['weather_specification']['weather_files']
    if len(weather_keys) != len(weather_files):
        msg = (
            f'Weather files and keys must have the same length: '
            f'{len(weather_files)} files != {len(weather_keys)} keys'
        )
        logger.error(msg)
        raise ValueError(msg)

    # YAML lists -> tuples, the format expected by the noise parameters
    weather_variability = conf.get('weather_variability')
    if weather_variability:
        weather_variability = {
            var: tuple(tuple(p) if isinstance(p, list) else p for p in params)
            for var, params in weather_variability.items()
        }

    base_kwargs = {
        'building_file': conf['building_file'],
        'action_space': parse_space(conf['action_space']),
        'time_variables': conf['time_variables'],
        'variables': variables,
        'meters': meters,
        'actuators': actuators,
        'context': context,
        'initial_context': conf.get('initial_context'),
        'weather_variability': weather_variability or None,
        'actions_per_hour': conf.get('actions_per_hour'),
        'reward': import_from_path(conf['reward']),
        'reward_kwargs': conf['reward_kwargs'],
        'max_ep_store': conf['max_ep_store'],
        'building_config': conf.get('building_config'),
    }
    return {
        f'Eplus-{conf["id_base"]}-{weather_id}': {**base_kwargs, 'weather_files': weather_file}
        for weather_id, weather_file in zip(weather_keys, weather_files)
    }
