#!/usr/bin/env bash
# Set up an isolated environment for sinergym-lite:
#   1. Download EnergyPlus (local to the project, in .energyplus/) if missing.
#   2. Create/sync the uv virtual environment (.venv, Python 3.12).
#   3. Link EnergyPlus into the venv through a .pth file, which adds
#      `pyenergyplus` to sys.path and sets EPLUS_PATH at interpreter startup.
# Safe to run again at any time (e.g. after deleting .venv).
set -euo pipefail

EPLUS_VERSION="26.1.0"
EPLUS_SHA="6f2e40d102"
EPLUS_TAG="v${EPLUS_VERSION}"
EPLUS_ASSET="EnergyPlus-${EPLUS_VERSION}-${EPLUS_SHA}-Linux-Ubuntu24.04-x86_64"
EPLUS_URL="https://github.com/NatLabRockies/EnergyPlus/releases/download/${EPLUS_TAG}/${EPLUS_ASSET}.tar.gz"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EPLUS_DIR="${ROOT}/.energyplus/EnergyPlus-${EPLUS_VERSION}"

# 1. EnergyPlus
if [[ ! -x "${EPLUS_DIR}/energyplus" ]]; then
    echo ">> Downloading EnergyPlus ${EPLUS_VERSION}..."
    tmp="$(mktemp -d)"
    trap 'rm -rf "${tmp}"' EXIT
    curl -fSL -o "${tmp}/eplus.tar.gz" "${EPLUS_URL}"
    tar -xzf "${tmp}/eplus.tar.gz" -C "${tmp}"
    mkdir -p "${ROOT}/.energyplus"
    mv "${tmp}/${EPLUS_ASSET}" "${EPLUS_DIR}"
fi
"${EPLUS_DIR}/energyplus" --version

# 2. uv environment
cd "${ROOT}"
uv sync

# 3. Link EnergyPlus into the venv
site_packages="$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
cat > "${site_packages}/energyplus.pth" <<EOF
${EPLUS_DIR}
import os; os.environ.setdefault('EPLUS_PATH', '${EPLUS_DIR}')
EOF

uv run --no-sync python -c 'import os, pyenergyplus, sinergym; print(">> OK:", os.environ["EPLUS_PATH"], "| sinergym", sinergym.__version__)'
