# sinergym_lite.utils.constants

Package constants: paths, dates and logging.

Source: [sinergym_lite/utils/constants.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/constants.py)

**Contents**

- [Constants](#constants)

## Constants

| Name | Value | Description |
|---|---|---|
| `PKG_DATA_PATH` | `str(resources.files('sinergym_lite') / 'data')` | Building models (buildings/), weather files (weather/) and environment configurations (default_configuration/) |
| `OUTPUT_DIR` |  | Root folder of the simulation outputs: one sub-folder per environment, with one sub-folder per episode. Defaults to `out/` in the project root when the package is used from its source tree, otherwise `out/` in the working directory. Overridden by the SINERGYM_OUTPUT_DIR environment variable. |
| `WEEKDAY_ENCODING` |  | Day of the week (lower case) -> number, Monday 0; used for the start day of run periods |
| `YEAR` | `1991` | Year used when a date has no year (non-leap) |
| `LOG_ENV_LEVEL`, `LOG_SIM_LEVEL`, `LOG_MODEL_LEVEL`, `LOG_REWARD_LEVEL`, `LOG_COMMON_LEVEL`, `LOG_EVAL_LEVEL` | `'INFO'` | Levels of the terminal loggers of the environment, simulator, model, reward, common functions and evaluation helpers (DEBUG, INFO, WARNING, ERROR or CRITICAL) |
