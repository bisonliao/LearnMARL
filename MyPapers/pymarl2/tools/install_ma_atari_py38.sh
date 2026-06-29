#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON:-python}"
APPLY="${APPLY:-0}"
INSTALL_BACKEND="${INSTALL_BACKEND:-1}"
INSTALL_ROMS="${INSTALL_ROMS:-1}"
VERIFY="${VERIFY:-1}"
VERIFY_ENV="${VERIFY_ENV:-${INSTALL_ROMS}}"
ACCEPT_ATARI_ROM_LICENSE="${ACCEPT_ATARI_ROM_LICENSE:-0}"
ROM_DIR="${ROM_DIR:-${REPO_ROOT}/.roms/atari}"
PETTINGZOO_SPEC="${PETTINGZOO_SPEC:-pettingzoo[atari]==1.24.3}"
AUTOROM_SPEC="${AUTOROM_SPEC:-AutoROM[accept-rom-license]}"
SNAPSHOT_ROOT="${SNAPSHOT_ROOT:-${REPO_ROOT}/results/env_snapshots}"
SNAPSHOT_DIR="${SNAPSHOT_ROOT}/ma_atari_$(date +%Y%m%d_%H%M%S)"

usage() {
    cat <<EOF
Install/verify the Multi-Agent Atari backend for this PyMARL2 checkout.

Default mode is a dry run. To install backend dependencies and ROMs:

  APPLY=1 ACCEPT_ATARI_ROM_LICENSE=1 bash tools/install_ma_atari_py38.sh

Useful environment variables:
  PYTHON=<python>                      Python executable. Default: python
  ROM_DIR=<path>                       Atari ROM directory. Default: ${REPO_ROOT}/.roms/atari
  APPLY=1                             Actually install. Default: 0
  INSTALL_BACKEND=0                   Skip pip install. Default: 1
  INSTALL_ROMS=0                      Skip AutoROM ROM install. Default: 1
  ACCEPT_ATARI_ROM_LICENSE=1          Required when INSTALL_ROMS=1 and APPLY=1
  VERIFY=0                            Skip import/env verification. Default: 1
  VERIFY_ENV=0                        Skip creating ma_atari env during verify.
  PETTINGZOO_SPEC=<spec>              Default: ${PETTINGZOO_SPEC}
  AUTOROM_SPEC=<spec>                 Default: ${AUTOROM_SPEC}
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

run() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

record_snapshot() {
    local phase="$1"
    local out_dir="${SNAPSHOT_DIR}/${phase}"
    mkdir -p "${out_dir}"

    {
        date
        "${PYTHON_BIN}" -V
        "${PYTHON_BIN}" -m pip --version
    } > "${out_dir}/python.txt" 2>&1 || true

    "${PYTHON_BIN}" -m pip show \
        pettingzoo gymnasium multi-agent-ale-py pygame AutoROM autorom \
        > "${out_dir}/pip-show-targets.txt" 2>&1 || true
    "${PYTHON_BIN}" -m pip freeze > "${out_dir}/pip-freeze-all.txt" 2>&1 || true

    if command -v conda >/dev/null 2>&1; then
        conda list --explicit > "${out_dir}/conda-explicit.txt" 2>&1 || true
    fi
}

find_autorom_cmd() {
    AUTOROM_CMD=()

    if [[ -n "${AUTOROM_BIN:-}" ]]; then
        AUTOROM_CMD=("${AUTOROM_BIN}")
        return 0
    fi

    if command -v AutoROM >/dev/null 2>&1; then
        AUTOROM_CMD=("AutoROM")
        return 0
    fi

    if command -v autorom >/dev/null 2>&1; then
        AUTOROM_CMD=("autorom")
        return 0
    fi

    local scripts_dir
    scripts_dir="$("${PYTHON_BIN}" - <<'PY'
import sysconfig
print(sysconfig.get_path("scripts") or "")
PY
)"
    for candidate in "${scripts_dir}/AutoROM" "${scripts_dir}/autorom"; do
        if [[ -x "${candidate}" ]]; then
            AUTOROM_CMD=("${candidate}")
            return 0
        fi
    done

    return 1
}

write_rollback_notes() {
    mkdir -p "${SNAPSHOT_DIR}"
    cat > "${SNAPSHOT_DIR}/ROLLBACK_NOTES.txt" <<EOF
Snapshot directory:
  ${SNAPSHOT_DIR}

Best-effort rollback:
  ${PYTHON_BIN} -m pip install -r ${SNAPSHOT_DIR}/initial/pip-freeze-all.txt
  ${PYTHON_BIN} -m pip uninstall -y AutoROM AutoROM.accept-rom-license multi-agent-ale-py pettingzoo gymnasium farama-notifications
  ${PYTHON_BIN} -m pip check

If conda-explicit.txt exists, a cleaner restore is:
  conda create -n pymarl2_restore --file ${SNAPSHOT_DIR}/initial/conda-explicit.txt
EOF
}

cat <<EOF
Multi-Agent Atari install plan
  repo: ${REPO_ROOT}
  python: ${PYTHON_BIN}
  apply: ${APPLY}
  install backend: ${INSTALL_BACKEND}
  install roms: ${INSTALL_ROMS}
  rom dir: ${ROM_DIR}
  pettingzoo spec: ${PETTINGZOO_SPEC}
  autorom spec: ${AUTOROM_SPEC}
  snapshot dir: ${SNAPSHOT_DIR}
EOF

record_snapshot "initial"
write_rollback_notes

if [[ "${APPLY}" != "1" ]]; then
    cat <<EOF

Dry run only. No packages or ROMs were installed.

To install on this machine:
  APPLY=1 ACCEPT_ATARI_ROM_LICENSE=1 bash tools/install_ma_atari_py38.sh

To use an existing ROM directory:
  APPLY=1 INSTALL_ROMS=0 ROM_DIR=/path/to/roms bash tools/install_ma_atari_py38.sh
EOF
    exit 0
fi

if [[ "${INSTALL_BACKEND}" == "1" ]]; then
    run "${PYTHON_BIN}" -m pip install "${PETTINGZOO_SPEC}" "${AUTOROM_SPEC}"
fi

record_snapshot "after_backend_install"

if [[ "${INSTALL_ROMS}" == "1" ]]; then
    if [[ "${ACCEPT_ATARI_ROM_LICENSE}" != "1" ]]; then
        cat >&2 <<EOF
Refusing to install ROMs without explicit license acceptance.

Re-run with:
  APPLY=1 ACCEPT_ATARI_ROM_LICENSE=1 bash tools/install_ma_atari_py38.sh
EOF
        exit 2
    fi

    if ! find_autorom_cmd; then
        cat >&2 <<EOF
AutoROM was not found after installation.

Try:
  ${PYTHON_BIN} -m pip install "${AUTOROM_SPEC}"
  ${PYTHON_BIN} -m pip show AutoROM
EOF
        exit 3
    fi

    mkdir -p "${ROM_DIR}"
    run "${AUTOROM_CMD[@]}" --accept-license --install-dir "${ROM_DIR}"
fi

record_snapshot "final"

if [[ "${VERIFY}" == "1" ]]; then
    PYTHONPATH="${REPO_ROOT}/src" ROM_DIR="${ROM_DIR}" VERIFY_ENV="${VERIFY_ENV}" "${PYTHON_BIN}" - <<'PY'
import os

import pettingzoo
import multi_agent_ale_py

print("pettingzoo", getattr(pettingzoo, "__version__", "unknown"))
print("multi_agent_ale_py", getattr(multi_agent_ale_py, "__version__", "unknown"))

from pettingzoo.atari import space_invaders_v2

print("space_invaders_v2 parallel_env:", hasattr(space_invaders_v2, "parallel_env"))

if os.environ.get("VERIFY_ENV") == "1":
    from envs import REGISTRY

    env = REGISTRY["ma_atari"](
        map_name="space_invaders_v2",
        obs_type="ram",
        max_cycles=10,
        auto_rom_install_path=os.environ["ROM_DIR"],
    )
    print("ma_atari env info:", env.get_env_info())
    env.close()
PY
fi

cat <<EOF

Done.

Use this ROM path in training:
  env_args.auto_rom_install_path=${ROM_DIR}

Example smoke run:
  PYTHONPATH=src ${PYTHON_BIN} src/main.py --config=qmix --env-config=ma_atari with \\
    env_args.auto_rom_install_path=${ROM_DIR} \\
    use_cuda=False use_tensorboard=False t_max=1000 batch_size_run=2 buffer_size=4 batch_size=2
EOF
