# sinergym-lite

Minimal Sinergym trimmed down to simulate the radiant residential building
(`radiant_residential_building.epJSON`) with EnergyPlus through a Gymnasium interface.

## Setup

Requirements: Linux x86_64, [uv](https://docs.astral.sh/uv/) and `curl`.

```bash
./setup_env.sh
```

This script, which can be safely re-run:

- Downloads **EnergyPlus 26.1.0** (the version required by the epJSON) into `.energyplus/`.
- Creates the virtual environment `.venv` with **Python 3.12** (the same version as the
  `libpython` bundled with EnergyPlus) and installs `sinergym` in editable mode.
- Writes `.venv/lib/python3.12/site-packages/energyplus.pth`, which makes `pyenergyplus`
  importable and sets `EPLUS_PATH`, so no manual environment variables are needed.

Nothing is installed outside the project directory (apart from uv's cache and Python).

## Usage

```bash
uv run python try_env.py      # smoke test: one random episode
```

Or activate the environment with `source .venv/bin/activate`.

If you delete `.venv` or run `uv sync --reinstall`, run `./setup_env.sh` again to recreate
the link to EnergyPlus.

## License

[MIT](LICENSE). Derived from [Sinergym](https://github.com/ugr-sail/sinergym).
