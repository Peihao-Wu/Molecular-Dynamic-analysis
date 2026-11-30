#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '用法：bash %s [生产模拟时长_ns]\n默认提交完整流程，每组生产模拟 100 ns。\n' "${0##*/}"
    exit 0
fi
if (( $# > 1 )); then
    printf '用法：bash %s [生产模拟时长_ns]\n' "${0##*/}" >&2
    exit 2
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
if [[ ! -f ./run_md_workflow.sh || ! -d ./molecular_md_pipeline || ! -d ./data ]]; then
    printf '请把脚本放到 data、molecular_md_pipeline 和 run_md_workflow.sh 的同级目录。\n' >&2
    exit 2
fi

# 可直接改下面的默认值，也可在启动命令前临时设置同名环境变量。
export MD_GMX_MODULES="${MD_GMX_MODULES-gcc/12.4.0 cuda/12.4.1}"
md_ns="${1:-${MD_NS:-100}}"
vina_args=(
    --vina-exhaustiveness "${VINA_EXHAUSTIVENESS:-1024}"
    --vina-num-modes "${VINA_NUM_MODES:-40}"
    --vina-energy-range "${VINA_ENERGY_RANGE:-8}"
    --vina-padding-a "${VINA_BOX_PADDING_A:-12}"
    --vina-cpus "${VINA_CPUS:-16}"
    --vina-seed "${VINA_SEED:-${MD_SEED:-42}}"
)
gmx_args=(
    --ns "$md_ns"
    --em-steps "${MD_EM_STEPS:-100000}"
    --em-tolerance "${MD_EM_TOLERANCE:-1000}"
    --nvt-ps "${MD_NVT_PS:-500}"
    --npt-ps "${MD_NPT_PS:-1000}"
    --nvt-dt-ps "${MD_NVT_DT_PS:-0.001}"
    --npt-dt-ps "${MD_NPT_DT_PS:-0.002}"
    --md-dt-ps "${MD_DT_PS:-0.002}"
    --trajectory-ps "${MD_TRAJECTORY_PS:-10}"
    --temperature-k "${MD_TEMPERATURE_K:-300}"
    --pressure-bar "${MD_PRESSURE_BAR:-1}"
    --md-padding-a "${MD_BOX_PADDING_A:-12}"
    --md-salt-m "${MD_SALT_M:-0.15}"
)
slurm_args=(
    --gpu
    --partition "${MD_PREP_PARTITION:-batch}"
    --md-partition "${MD_GPU_PARTITION:-NV4090}"
    --gres "${MD_GPU_GRES:-gpu:1}"
    --prep-threads "${MD_PREP_THREADS:-64}"
    --em-threads "${MD_EM_THREADS:-4}"
    --md-threads "${MD_THREADS:-8}"
    --md-parallel "${MD_PARALLEL:-8}"
    --report-workers "${MD_REPORT_WORKERS:-8}"
    --memory "${MD_MEMORY:-32G}"
    --prep-time "${MD_PREP_TIME:-2-00:00:00}"
    --md-time "${MD_WALLTIME:-2-00:00:00}"
    --report-time "${MD_REPORT_TIME:-08:00:00}"
)
args=("${vina_args[@]}" "${gmx_args[@]}" "${slurm_args[@]}")
if [[ -n "${MD_REUSE_DOCKING_FROM:-}" ]]; then
    args+=(--reuse-docking-from "$MD_REUSE_DOCKING_FROM")
fi
if [[ -n "${MD_TARGET:-}" ]]; then
    args+=(--target "$MD_TARGET")
fi
args+=(--stage "${MD_STAGE:-full}")

printf '检查项目输入和运行环境。生产模拟时长为 %s ns。\n' "$md_ns"
bash ./run_md_workflow.sh --check "${args[@]}"
printf '提交 Slurm 作业。运行目录和作业编号将在下面打印。\n'
exec bash ./run_md_workflow.sh "${args[@]}"
