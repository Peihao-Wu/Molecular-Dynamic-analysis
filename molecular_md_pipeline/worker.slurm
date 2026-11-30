#!/usr/bin/env bash
set -eo pipefail
code=$1
run=$2
phase=$3
conda=$4
prefix=$5
gmxrc=$6
module_names=${7:-}
unset MD_GMX_BIN MD_GMX_REAL_BIN MD_GMX_MODULE_LIBRARY_PATH MD_GMX_GCC_LIB_DIR MD_GMX_INIT_ERROR
if [[ -n "$gmxrc" && -n "$module_names" ]]; then
  if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
      if [[ -r "$init" ]]; then
        source "$init"
        if type module >/dev/null 2>&1; then break; fi
      fi
    done
  fi
  read -r -a modules <<< "$module_names"
  if ! module load "${modules[@]}"; then
    export MD_GMX_INIT_ERROR="module load failed: $module_names. See Slurm stderr."
  fi
fi
if [[ -n "$gmxrc" && -z "${MD_GMX_INIT_ERROR:-}" ]]; then
  if source "$gmxrc" && gmx_bin="$(command -v gmx)" && [[ -x "$gmx_bin" ]]; then
    export MD_GMX_REAL_BIN="$gmx_bin"
    export MD_GMX_MODULE_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    if [[ -n "$module_names" ]] && gcc_lib="$(g++ -print-file-name=libstdc++.so.6 2>/dev/null)" \
         && [[ "$gcc_lib" == /* && -f "$gcc_lib" ]]; then
      export MD_GMX_GCC_LIB_DIR="$(cd -- "$(dirname -- "$gcc_lib")" && pwd -P)"
    fi
    export MD_GMX_BIN="$code/gmx_exec.sh"
  else
    export MD_GMX_INIT_ERROR="gmx unavailable after loading $gmxrc. See Slurm stderr."
  fi
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
exec "$conda" run --no-capture-output -p "$prefix" python "$code/workflow.py" "$phase" --run "$run"
