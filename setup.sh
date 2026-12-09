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

# Coloured messages on terminals (NO_COLOR disables them, FORCE_COLOR enables them)
if [[ -n "${FORCE_COLOR:-}" || ( -t 1 && -z "${NO_COLOR:-}" ) ]]; then
    BOLD=$'\e[1m' DIM=$'\e[2m' CYAN=$'\e[36m' GREEN=$'\e[32m' RED=$'\e[31m' RESET=$'\e[0m'
else
    BOLD='' DIM='' CYAN='' GREEN='' RED='' RESET=''
fi
step() { echo "${CYAN}${BOLD}━━${RESET} ${BOLD}$*${RESET}"; }
ok() { echo "${GREEN}${BOLD}✔${RESET} $*"; }
trap 'echo "${RED}${BOLD}✘ Setup failed (line ${LINENO}).${RESET}" >&2' ERR

# 1. EnergyPlus
step "EnergyPlus ${EPLUS_VERSION}"
if [[ ! -x "${EPLUS_DIR}/energyplus" ]]; then
    echo "${DIM}Downloading ${EPLUS_URL}${RESET}"
    tmp="$(mktemp -d)"
    trap 'rm -rf "${tmp}"' EXIT
    curl -fSL -o "${tmp}/eplus.tar.gz" "${EPLUS_URL}"
    tar -xzf "${tmp}/eplus.tar.gz" -C "${tmp}"
    mkdir -p "${ROOT}/.energyplus"
    mv "${tmp}/${EPLUS_ASSET}" "${EPLUS_DIR}"
fi
ok "$("${EPLUS_DIR}/energyplus" --version) ${DIM}(${EPLUS_DIR})${RESET}"

# 2. uv environment
step "Python environment (.venv)"
cd "${ROOT}"
uv sync

# 3. Link EnergyPlus into the venv
step "Link EnergyPlus into the environment"
site_packages="$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
cat > "${site_packages}/energyplus.pth" <<EOF
${EPLUS_DIR}
import os; os.environ.setdefault('EPLUS_PATH', '${EPLUS_DIR}')
EOF

version="$(uv run --no-sync python -c 'import pyenergyplus, sinergym_lite; print(sinergym_lite.__version__)')"
ok "sinergym-lite ${version} ready ${DIM}(EPLUS_PATH=${EPLUS_DIR})${RESET}"
