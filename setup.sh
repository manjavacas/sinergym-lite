#!/usr/bin/env bash
# Set up an isolated environment for sinergym-lite:
#   1. Download EnergyPlus (local to the project, in .energyplus/).
#   2. Create the uv virtual environment (.venv, Python 3.12) with all the dependency groups.
#   3. Link EnergyPlus into the venv through a .pth file, which adds
#      `pyenergyplus` to sys.path and sets EPLUS_PATH at interpreter startup.
#
# Run again on a project that is already set up, it restores the project to a fresh state:
# it deletes the virtual environment, EnergyPlus, the simulation outputs and results (out/)
# and the caches, and installs everything again. Source files are not modified.
#
# Usage: ./setup.sh [-y] [--keep-energyplus]
#   -y, --yes            restore without asking for confirmation
#   --keep-energyplus    keep the downloaded EnergyPlus when restoring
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
    BOLD=$'\e[1m' DIM=$'\e[2m' CYAN=$'\e[36m' GREEN=$'\e[32m' YELLOW=$'\e[33m' RED=$'\e[31m'
    RESET=$'\e[0m'
else
    BOLD='' DIM='' CYAN='' GREEN='' YELLOW='' RED='' RESET=''
fi
step() { echo "${CYAN}${BOLD}━━${RESET} ${BOLD}$*${RESET}"; }
ok() { echo "${GREEN}${BOLD}✔${RESET} $*"; }
warn() { echo "${YELLOW}${BOLD}!${RESET} $*"; }
fail() { echo "${RED}${BOLD}✘ $*${RESET}" >&2; exit 1; }
usage() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; }

# Options
assume_yes=false
keep_energyplus=false
for arg in "$@"; do
    case "${arg}" in
        -y | --yes) assume_yes=true ;;
        --keep-energyplus) keep_energyplus=true ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; fail "Unknown option: ${arg}" ;;
    esac
done

trap 'echo "${RED}${BOLD}✘ Setup failed (line ${LINENO}).${RESET}" >&2' ERR
cd "${ROOT}"

# 0. Restore: files created by the setup, the scripts and the tools (all ignored by git)
generated=(.venv out .pytest_cache .ruff_cache build dist docs/_site docs/.jekyll-cache)
[[ "${keep_energyplus}" == true ]] || generated+=(.energyplus)
found=()
for path in "${generated[@]}"; do
    [[ -e "${path}" ]] && found+=("${path}")
done
mapfile -t caches < <(find . \( -path ./.venv -o -path ./.git -o -path ./.energyplus \) -prune \
    -o \( -name __pycache__ -o -name '*.egg-info' \) -type d -print)

if [[ ${#found[@]} -gt 0 ]]; then
    step "Restore the project"
    echo "The project is already set up. It will be restored to a fresh state: these"
    echo "folders are deleted and everything is installed again (source files are kept):"
    for path in "${found[@]}"; do
        echo "  ${path}/ ${DIM}($(du -sh "${path}" 2>/dev/null | cut -f1))${RESET}"
    done
    [[ ${#caches[@]} -eq 0 ]] || echo "  __pycache__/ and *.egg-info/ ${DIM}(${#caches[@]} folders)${RESET}"
    if [[ -n "${SINERGYM_OUTPUT_DIR:-}" ]]; then
        warn "SINERGYM_OUTPUT_DIR (${SINERGYM_OUTPUT_DIR}) is not deleted."
    fi
    if [[ "${assume_yes}" != true ]]; then
        [[ -t 0 ]] || fail "Confirmation needed: run ./setup.sh -y to restore the project."
        read -r -p "Restore the project? [y/N] " answer
        [[ "${answer}" =~ ^[Yy]([Ee][Ss])?$ ]] || { echo "Nothing was changed."; exit 0; }
    fi
    rm -rf "${found[@]/#/${ROOT}/}"
    [[ ${#caches[@]} -eq 0 ]] || rm -rf "${caches[@]}"
    ok "Project restored"
fi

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
