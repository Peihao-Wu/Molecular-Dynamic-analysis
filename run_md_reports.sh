#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '用法：bash %s <已完成的 data4md/md-run-... 目录> [额外的报告参数]\n' "${0##*/}"
    exit 0
fi
if (( $# < 1 )); then
    printf '请指定已完成的运行目录。使用 --help 查看用法。\n' >&2
    exit 2
fi

run_dir=$1
shift
if [[ ! -s "$run_dir/config.json" ]]; then
    printf '找不到运行配置：%s/config.json\n' "$run_dir" >&2
    exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MD_GMX_MODULES="${MD_GMX_MODULES-gcc/12.4.0 cuda/12.4.1}"
exec bash "$project_dir/run_md_workflow.sh" --stage report --report-require-complete \
    --partition "${MD_PREP_PARTITION:-batch}" --report-time "${MD_REPORT_TIME:-08:00:00}" \
    --reuse-docking-from "$run_dir" "$@"
