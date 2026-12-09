"""Package constants: paths, dates, logging and action mappings."""

import os
from importlib import resources
from pathlib import Path

import numpy as np

# ----------------------------------- Paths ----------------------------------- #

# Building models (buildings/), weather files (weather/) and environment
# configurations (default_configuration/)
PKG_DATA_PATH = str(resources.files('sinergym') / 'data')

# Root folder of the simulation outputs: one sub-folder per environment, with one
# sub-folder per episode. Defaults to ``out/`` in the project root when the package is
# used from its source tree, otherwise ``out/`` in the working directory. Overridden by
# the SINERGYM_OUTPUT_DIR environment variable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = os.environ.get('SINERGYM_OUTPUT_DIR') or str(
    (_PROJECT_ROOT if (_PROJECT_ROOT / 'pyproject.toml').is_file() else Path.cwd()) / 'out'
)

# ----------------------------------- Dates ----------------------------------- #

WEEKDAY_ENCODING = {
    'monday': 0,
    'tuesday': 1,
    'wednesday': 2,
    'thursday': 3,
    'friday': 4,
    'saturday': 5,
    'sunday': 6,
}

# Year used when a date has no year (non-leap)
YEAR = 1991

# ---------------------------------- Logging ---------------------------------- #

LOG_ENV_LEVEL = 'INFO'
LOG_SIM_LEVEL = 'INFO'
LOG_MODEL_LEVEL = 'INFO'
LOG_REWARD_LEVEL = 'INFO'
LOG_COMMON_LEVEL = 'INFO'
LOG_FORMAT = '[%(name)s] (%(levelname)s) : %(message)s'

# -------------------------- Discrete action mappings -------------------------- #
# DEFAULT_<ID_BASE>_DISCRETE_FUNCTION maps the discrete action space of an environment
# configuration (``action_space_discrete``) to its continuous action space.

MIN_SUPPLY_TEMPERATURE = 25.0


def DEFAULT_HP_HF_HEATING_RESIDENTIAL_DISCRETE_FUNCTION(action: np.ndarray) -> np.ndarray:
    """Map a ``MultiDiscrete([2, 2, 2, 2, 2, 21])`` action to the continuous action space.

    Args:
        action (np.ndarray): 5 valve states (0 closed, 1 open) and the supply water
            temperature index ``i`` (0-20).

    Returns:
        np.ndarray: ``float32`` copy of the action with the index replaced by the supply
        water temperature setpoint ``25 + i`` [C].
    """
    mapped = np.array(action, dtype=np.float32)
    mapped[5] += MIN_SUPPLY_TEMPERATURE
    return mapped
