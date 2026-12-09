"""Package constants: paths, dates and logging."""

import os
from importlib import resources
from pathlib import Path

# ----------------------------------- Paths ----------------------------------- #

# Building models (buildings/), weather files (weather/) and environment
# configurations (default_configuration/)
PKG_DATA_PATH = str(resources.files('sinergym_lite') / 'data')

# Root folder of the simulation outputs: one sub-folder per environment, with one
# sub-folder per episode. Defaults to ``out/`` in the project root when the package is
# used from its source tree, otherwise ``out/`` in the working directory. Overridden by
# the SINERGYM_OUTPUT_DIR environment variable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = os.environ.get('SINERGYM_OUTPUT_DIR') or str(
    (_PROJECT_ROOT if (_PROJECT_ROOT / 'pyproject.toml').is_file() else Path.cwd()) / 'out'
)

# ----------------------------------- Dates ----------------------------------- #

# Day of the week (lower case) -> number, Monday 0; used for the start day of run periods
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

# Levels of the terminal loggers of the environment, simulator, model, reward, common
# functions and evaluation helpers (DEBUG, INFO, WARNING, ERROR or CRITICAL)
LOG_ENV_LEVEL = 'INFO'
LOG_SIM_LEVEL = 'INFO'
LOG_MODEL_LEVEL = 'INFO'
LOG_REWARD_LEVEL = 'INFO'
LOG_COMMON_LEVEL = 'INFO'
LOG_EVAL_LEVEL = 'INFO'
