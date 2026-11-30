#!/usr/bin/env python3
"""Render exported docking data without starting an MD simulation."""
import csv
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from structure_figures import docking_figure


def main():
    pose_dir, output = map(Path, sys.argv[1:3])
    allowed = None
    if len(sys.argv) > 3:
        with Path(sys.argv[3]).open(newline="", encoding="utf-8-sig") as handle:
            allowed = {row["pair"] for row in csv.DictReader(handle)}
    output.mkdir(parents=True, exist_ok=True)
    with (pose_dir / "selected_poses.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    failures = 0
    for row in rows:
        pair = row["pair"]
        if allowed is not None and pair not in allowed:
            continue
        try:
            if not pair or Path(pair).name != pair or pair in {".", ".."}:
                raise ValueError("Invalid pair name")
            with tempfile.TemporaryDirectory(dir=output) as stage:
                folder = Path(stage)
                figure = docking_figure(folder, pose_dir / pair, row)
                figure.replace(output / f"{pair}.png")
                (folder / "docking_contacts.csv").replace(output / f"{pair}_contacts.csv")
            print(f"[rendered] {pair}", flush=True)
        except Exception as exc:
            failures += 1
            print(f"[render_failed] {pair}: {exc}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
