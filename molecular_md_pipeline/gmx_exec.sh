#!/usr/bin/env bash
set -euo pipefail

# Apply compiler and CUDA library paths only to the GROMACS process.
add_library_path() {
    if [[ -n "$1" ]]; then
        export LD_LIBRARY_PATH="$1${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}

add_library_path "${MD_GMX_MODULE_LIBRARY_PATH:-}"
add_library_path "${MD_GMX_GCC_LIB_DIR:-}"
exec "${MD_GMX_REAL_BIN:?GROMACS executable not set by the Slurm worker}" "$@"
