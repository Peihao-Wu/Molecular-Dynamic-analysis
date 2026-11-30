"""Combine figure manifests from independent Slurm report runs."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dirs", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    fields = None
    collection = {}
    for folder in args.report_dirs:
        folder = folder.resolve()
        manifest = folder / "figure_manifest.csv"
        with manifest.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "pair" not in reader.fieldnames:
                parser.error(f"Invalid figure manifest: {manifest}")
            if fields is None:
                fields = reader.fieldnames
            elif fields != reader.fieldnames:
                parser.error(f"Manifest format differs: {manifest}")
            for row in reader:
                previous = collection.get(row["pair"])
                # A completed trajectory takes precedence over an earlier blocked or docking-only row.
                if previous and previous["trajectory_frames"] and not row["trajectory_frames"]:
                    continue
                for key, value in row.items():
                    if value and key in {"pdf", "overview", "free_energy_3d", "conformations", "pocket",
                                          "interaction_2d", "hbond_timeline", "binding_energy"}:
                        row[key] = str(folder / value)
                collection[row["pair"]] = row | {"report_directory": str(folder)}
    if not collection:
        parser.error("No pairs in the supplied manifests")
    with args.out.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["report_directory", *fields])
        writer.writeheader()
        writer.writerows(collection[pair] for pair in sorted(collection))
    print(f"{len(collection)} pairs: {args.out}")


if __name__ == "__main__":
    main()
