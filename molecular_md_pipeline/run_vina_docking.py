#!/usr/bin/env python3
"""Run every generated AutoDock Vina config concurrently inside a Slurm job."""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def read_config(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip().lower()] = value.strip().strip('"').strip("'")
    return values


def extract_best_score(log_text: str) -> str:
    # Vina's result table starts with integer mode number followed by affinity.
    scores = re.findall(r"^\s*1\s+(-?\d+(?:\.\d+)?)\b", log_text, flags=re.MULTILINE)
    return scores[-1] if scores else ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", required=True, type=Path)
    parser.add_argument("--logs-dir", required=True, type=Path)
    parser.add_argument("--parallel-jobs", type=int, default=4)
    parser.add_argument("--cpu-per-dock", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.parallel_jobs < 1 or args.cpu_per_dock < 1:
        parser.error("--parallel-jobs and --cpu-per-dock must be positive")
    if not 1 <= args.seed <= 2147483647:
        parser.error("--seed must be a positive signed 32-bit integer")
    vina = shutil.which("vina")
    if not vina:
        raise SystemExit("ERROR: `vina` executable is not on PATH inside the selected conda environment")
    configs = sorted(args.config_dir.glob("*.conf"))
    if not configs:
        raise SystemExit(f"ERROR: no Vina configuration files found in {args.config_dir}")
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []

    def run_one(config: Path) -> dict[str, str]:
        settings = read_config(config)
        output = Path(settings.get("out", ""))
        if not output.is_absolute():
            output = (config.parent / output).resolve()
        if not settings.get("out"):
            raise RuntimeError(f"Config has no `out` value: {config}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.unlink(missing_ok=True)
        log_path = args.logs_dir / f"{config.stem}.log"
        cmd = [
            vina, "--config", str(config),
            "--cpu", str(args.cpu_per_dock),
            "--seed", str(args.seed),
        ]
        with log_path.open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
        log_text = log_path.read_text(errors="replace")
        score = extract_best_score(log_text)
        status = "ok" if result.returncode == 0 and output.is_file() and output.stat().st_size else "failed"
        detail = ""
        if status != "ok":
            detail = f"exit={result.returncode}; output_exists={output.is_file()}"
        return {
            "pair": config.stem,
            "config": str(config.resolve()),
            "output_pdbqt": str(output),
            "log": str(log_path.resolve()),
            "seed": args.seed,
            "best_affinity_kcal_mol": score,
            "status": status,
            "detail": detail,
        }

    print(
        f"[vina] {len(configs)} config(s); parallel jobs={args.parallel_jobs}; "
        f"CPU per docking={args.cpu_per_dock}; total allocated CPU={args.parallel_jobs * args.cpu_per_dock}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.parallel_jobs) as pool:
        futures = {pool.submit(run_one, conf): conf for conf in configs}
        for future in as_completed(futures):
            conf = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "pair": conf.stem,
                    "config": str(conf.resolve()),
                    "output_pdbqt": "",
                    "log": "",
                    "seed": args.seed,
                    "best_affinity_kcal_mol": "",
                    "status": "failed",
                    "detail": repr(exc),
                }
            rows.append(row)
            print(f"[vina:{row['status']}] {row['pair']} affinity={row['best_affinity_kcal_mol']} {row['detail']}", flush=True)

    rows.sort(key=lambda row: row["pair"])
    summary = args.logs_dir.parent / "vina_docking_summary.csv"
    fields = ["pair", "config", "output_pdbqt", "log", "seed", "best_affinity_kcal_mol", "status", "detail"]
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    failures = [row for row in rows if row["status"] != "ok"]
    print(f"[vina] summary: {summary}", flush=True)
    if failures:
        print(f"ERROR: {len(failures)} of {len(rows)} docking tasks failed; see summary and individual logs.", flush=True)
        return 1
    print(f"Completed {len(rows)} blind-docking task(s).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
