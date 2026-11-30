#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
code="$root/molecular_md_pipeline"
if [[ -z "${MD_ENV_PREFIX:-}" ]]; then
    if [[ "${CONDA_DEFAULT_ENV:-}" == mdprep && -n "${CONDA_PREFIX:-}" ]]; then
        export MD_ENV_PREFIX="$CONDA_PREFIX"
    else
        export MD_ENV_PREFIX="$HOME/miniforge3/envs/mdprep"
    fi
fi
export CONDA_EXE="${CONDA_EXE:-$HOME/miniforge3/bin/conda}"
command -v python3 >/dev/null
exec python3 "$code/workflow.py" launch --root "$root" "$@"
