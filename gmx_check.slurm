#!/usr/bin/env bash
#SBATCH --job-name=gmx-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=gmx-check-%j.log
set -eo pipefail

conda_bin="${CONDA_EXE:-$HOME/miniforge3/bin/conda}"
prefix="${MD_ENV_PREFIX:-$HOME/miniforge3/envs/mdprep}"
gmxrc="${1:-${MD_GMXRC:-$HOME/apps/gromacs-2026.4-cuda/bin/GMXRC}}"
printf 'Node: %s\nPartition: %s\nGMXRC: %s\nmdprep: %s\n' \
    "$(hostname)" "${SLURM_JOB_PARTITION:-unknown}" "$gmxrc" "$prefix"
awk -F: '/^model name/{print "CPU:" $2; exit}' /proc/cpuinfo
awk '/^(flags|Features)/ {for(i=1;i<=NF;i++) if($i ~ /^avx/) printf "%s ",$i; printf "\n"; exit}' /proc/cpuinfo

# Only this diagnostic job exits the inherited Conda activation.
conda_profile="$(dirname -- "$conda_bin")/../etc/profile.d/conda.sh"
if [[ ${CONDA_SHLVL:-0} -gt 0 && -r "$conda_profile" ]]; then
    source "$conda_profile"
    while [[ ${CONDA_SHLVL:-0} -gt 0 ]]; do
        conda deactivate
    done
fi
if [[ -n "${MD_GMX_MODULES:-}" ]]; then
    read -r -a modules <<< "$MD_GMX_MODULES"
    module load "${modules[@]}"
fi
source "$gmxrc"
gmx_bin="$(command -v gmx)"
printf '\nExecutable: %s\nActivation before the first probe: %s\n' "$gmx_bin" "${CONDA_DEFAULT_ENV:-none}"
ldd "$gmx_bin" || true
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi >/dev/null; then
    nvidia-smi -L || true
fi

printf '\n[Before mdprep] gmx --version\n'
outer=0
"$gmx_bin" --version 2>&1 || outer=$?
printf '\n[Before mdprep] exit=%s\n' "$outer"
printf '\n[Inside mdprep] gmx --version\n'
inner=0
"$conda_bin" run --no-capture-output -p "$prefix" "$gmx_bin" --version 2>&1 || inner=$?
printf '\n[Inside mdprep] exit=%s\n' "$inner"
exit "$inner"
