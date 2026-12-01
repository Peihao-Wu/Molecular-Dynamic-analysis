#!/usr/bin/env python3
"""Create six ordered MD figures and a six-page PDF for each receptor–ligand pair."""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import numpy as np
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from advanced_trajectory import collect_extended, csv_table
from advanced_figures import PANELS, conformation_figure, hydrogen_timeline, overview, placeholder
from binding_energy import binary_path, plot_energy, run_energy
from structure_figures import contact_diagram, docking_figure
from trajectory_details import pocket_contacts, record_series, representative_poses, rmsf, thermodynamics

PAIR = re.compile(r"[A-Za-z0-9_.-]+")
SCORE = re.compile(r"^REMARK VINA RESULT:\s+(-?\d+(?:\.\d+)?)", re.M)
AMINO = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL HID HIE HIP HSD HSE HSP CYM CYX CYP CSO ASH GLH LYN".split()


def csv_rows(path: Path, required=False):
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "pair" not in reader.fieldnames:
            raise ValueError(f"Missing pair column in {path}")
        return list(reader)


def keyed(path: Path):
    rows = csv_rows(path)
    result = {row["pair"]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate pair names in {path}")
    return result


def stage_dir(value: str, root: Path, prefix: str, marker: str):
    if value:
        path = Path(value).resolve()
        if not (path / marker).is_file():
            raise FileNotFoundError(path / marker)
        return path
    choices = [p for p in root.glob(f"{prefix}-*") if (p / marker).is_file()]
    return max(choices, key=lambda p: (p / marker).stat().st_mtime_ns, default=None)


def gmx_run(cmd, work, log, selection=""):
    with (work / log).open("w") as fh:
        result = subprocess.run(cmd, cwd=work, input=selection, stdout=fh,
                                stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"{cmd[1]} failed. See {log}.")


def index_groups(path):
    data = []
    for line in path.read_text().splitlines():
        if line.lstrip().startswith("["):
            data.append([])
        elif data and line.strip():
            data[-1].extend(int(atom) for atom in line.split())
    return data


def read_xvg(path, strict_time=True):
    lines = [line for line in path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith(("#", "@"))]
    data = np.loadtxt(lines, ndmin=2)
    if data.shape[0] < 2 or data.shape[1] < 2 or not np.isfinite(data[:, :2]).all():
        raise ValueError(f"Need at least two finite frames in {path.name}")
    if strict_time and np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"Frame times are not strictly increasing in {path.name}")
    return data[:, :2]


def trajectories(pair, args, out, pose_dir=None, systems_dir=None, *, target=""):
    if not args.prod_dir:
        return None, "Production trajectory directory not specified."
    prod = Path(args.prod_dir).resolve() / pair
    if args.require_complete_md and not (prod / "md_complete.json").is_file():
        return None, "Production did not reach its requested endpoint. See workflow_audit.csv."
    tpr = prod / f"{args.md_prefix}.tpr"
    trajectory = next((prod / f"{args.md_prefix}.{ext}" for ext in ("xtc", "trr")
                       if (prod / f"{args.md_prefix}.{ext}").is_file()), None)
    if not tpr.is_file() or trajectory is None:
        return None, f"Missing matching production TPR and XTC/TRR under {prod}."
    work = out / "trajectory_data" / pair
    work.mkdir(parents=True)
    data = {}
    errors = []

    def collect(label, fn, *values):
        try:
            data[label] = fn(*values)
        except (OSError, ValueError, RuntimeError, KeyError, ImportError, np.linalg.LinAlgError) as exc:
            errors.append(f"{label}: {exc}")
    try:
        if error := os.getenv("MD_GMX_INIT_ERROR"):
            raise RuntimeError(error)
        if not (gmx := os.environ.get("MD_GMX_BIN") or shutil.which("gmx")):
            raise RuntimeError("gmx is missing from PATH")
        sel = f'resname {" ".join(AMINO)}'
        gmx_run([gmx, "select", "-s", str(tpr), "-on", "groups.ndx", "-select",
                 f'"System" all; "Backbone" ({sel}) and name N CA C; '
                 f'"ProteinHeavy" ({sel}) and mass > 2.5; "LigandHeavy" resname LIG and mass > 2.5'],
                work, "select.log")
        groups = index_groups(work / "groups.ndx")
        if len(groups) != 4 or any(not group for group in groups):
            raise ValueError("Expected nonempty System, Backbone, ProteinHeavy and LIG groups")
        base = ["-s", str(tpr), "-n", "groups.ndx"]
        # Whole molecules, then a continuous image with the first trajectory frame
        # as the PBC reference. Save the first corrected frame for RMSD.
        tmp_base = os.environ.get("SLURM_TMPDIR") or str(work)
        with tempfile.TemporaryDirectory(prefix="vis-traj-", dir=tmp_base) as tmp:
            whole = str(Path(tmp) / "whole.xtc")
            continuous = str(Path(tmp) / "continuous.xtc")
            gmx_run([gmx, "trjconv", *base, "-f", str(trajectory), "-pbc", "mol", "-center",
                     "-o", whole], work, "whole.log", "1\n0\n")
            gmx_run([gmx, "trjconv", "-n", "groups.ndx", "-f", whole, "-pbc", "nojump",
                     "-o", continuous, "-skip", str(args.stride)], work, "nojump.log", "0\n")
            Path(whole).unlink()
            gmx_run([gmx, "trjconv", *base, "-f", continuous, "-dump", "0",
                     "-o", "rms_reference.gro"], work, "reference.log", "0\n")
            for name, calculation_group in [("protein_rmsd", 1), ("ligand_rmsd", 3)]:
                try:
                    gmx_run([gmx, "rms", "-s", "rms_reference.gro", "-n", "groups.ndx",
                             "-f", continuous, "-fit", "rot+trans", "-nomw", "-nopbc",
                             "-o", f"{name}.xvg", "-xvg", "none", "-tu", "ps"],
                            work, f"{name}.log", f"1\n{calculation_group}\n")
                    data[name] = read_xvg(work / f"{name}.xvg")
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append(f"{name}: {exc}")
            collect("rmsf", rmsf, gmx, work, continuous, gmx_run, read_xvg)
            if "protein_rmsd" in data:
                collect("clusters", representative_poses, gmx, work, continuous,
                        len(data["protein_rmsd"]), gmx_run)
                collect("extended_measurements", collect_extended, gmx, work, tpr, continuous, sel,
                        groups, data, args.analysis_max_frames, gmx_run, collect)
                if args.mmpbsa_bin or args.mmpbsa_results_dir:
                    binary = binary_path(args.mmpbsa_bin)
                    supplied = Path(args.mmpbsa_results_dir) / pair if args.mmpbsa_results_dir else None
                    try:
                        if supplied is not None and supplied.is_dir():
                            data["binding_energy"] = plot_energy(supplied, work)
                        elif binary and systems_dir:
                            data["binding_energy"] = run_energy(
                                binary, work, systems_dir / pair / "topol.top", tpr, continuous,
                                data["protein_rmsd"], gmx, gmx_run, args.mmpbsa_frames,
                                args.mmpbsa_start_fraction, args.salt_m,
                                target=target, component_params_dir=args.component_params_dir,
                            )
                        elif args.mmpbsa_bin and not binary:
                            raise ValueError(f"MM/PBSA executable is not available on the report node: {args.mmpbsa_bin}")
                        else:
                            raise ValueError("Matching topology or imported MM/PBSA result missing")
                    except (OSError, ValueError, RuntimeError) as exc:
                        data["binding_energy_detail"] = str(exc)
        try:
            gmx_run([gmx, "mindist", *base, "-f", str(trajectory), "-pbc", "-ng", "1",
                     "-od", "minimum_distance.xvg", "-on", "contacts.xvg",
                     "-d", "0.4", "-xvg", "none", "-tu", "ns"], work, "mindist.log", "2\n3\n")
            for name in ("minimum_distance", "contacts"):
                data[name] = read_xvg(work / f"{name}.xvg")
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f"mindist: {exc}")
        collect("pocket", pocket_contacts, gmx, work, base, trajectory, gmx_run, sel)
        if "hbonds_extended" in data:
            times, counts, *_ = data["hbonds_extended"]
            data["hbond"] = np.column_stack((times / 1000, counts))
        energy = prod / f"{args.md_prefix}.edr"
        if energy.is_file():
            collect("thermo", thermodynamics, gmx, work, energy, gmx_run, read_xvg)
        if "protein_rmsd" in data:
            collect("overview", overview, work, data, args.temperature, errors.append)
            time = data["protein_rmsd"][0, 0]
            for name in ("protein_rmsd", "ligand_rmsd"):
                if name in data:
                    csv_table(work / f"{name}.csv", ("time_ps", "RMSD_nm"), data[name])
            if {"conformation", "dssp"} & data.keys():
                try:
                    data["conformation_figure"] = conformation_figure(work, data, time)
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append(f"conformations: {exc}")
            if "hbonds_extended" in data:
                collect("hbond_timeline", hydrogen_timeline, work, data["hbonds_extended"], time)
            if "representative" in data:
                rep_time, solute = data["representative"]
                if pose_dir is not None and systems_dir is not None:
                    collect("interaction_2d", contact_diagram, work, systems_dir / pair,
                            pose_dir / pair / "ligand_selected.sdf", solute, data, rep_time)
                else:
                    errors.append("2D contact diagram needs the selected ligand SDF and dry topology")
        return data or None, " | ".join(errors)
    except (OSError, ValueError, RuntimeError) as exc:
        return data or None, " | ".join([*errors, str(exc)])


def rmsd_issue(system, data, md_error):
    if {"protein_rmsd", "ligand_rmsd"} <= data.keys():
        return ""
    state = system.get("status", "")
    if "protein_rmsd" not in data and state and state != "em_converged":
        return f"System preparation status: {state}. {system.get('message') or state}"
    return md_error or "A matching production TPR and trajectory are needed for RMSD."


def write_pdf(path, pair, figures):
    pdf = Canvas(str(path), pagesize=A4, pageCompression=1)
    pdf.setTitle(f"{pair} – Six ordered figures")
    for index, ((_, title, horizontal), figure) in enumerate(zip(PANELS, figures, strict=True), 1):
        width, height = landscape(A4) if horizontal else A4
        pdf.setPageSize((width, height))
        bookmark = f"figure-{index}"
        pdf.bookmarkPage(bookmark)
        pdf.addOutlineEntry(f"Figure {index}. {title}", bookmark)
        image = ImageReader(str(figure))
        iw, ih = image.getSize()
        scale = min((width - 36) / iw, (height - 36) / ih)
        pdf.drawImage(image, (width - iw * scale) / 2, (height - ih * scale) / 2,
                      iw * scale, ih * scale)
        pdf.showPage()
    pdf.save()


def report_pair(task):
    pair, item, pose, selected, system, system_info, args = task
    file = args.out / "pdf" / f"{pair}.pdf"
    data, message = trajectories(pair, args, args.out, pose, system, target=item.get("target", ""))
    plotted = data or {}
    energy_requested = bool(args.mmpbsa_bin or args.mmpbsa_results_dir)
    energy_status = "complete"
    energy_detail = ""
    if "binding_energy" not in plotted:
        energy_status = "requested_unavailable" if energy_requested else getattr(args, "mmpbsa_status", "not_requested")
        energy_detail = plotted.get("binding_energy_detail") or getattr(args, "mmpbsa_detail", "")
        if energy_requested and not energy_detail:
            energy_detail = message or "MM/PBSA requires a usable production trajectory and matching topology."
    keys = {"pocket": "pocket_figure", "conformations": "conformation_figure"}
    work = args.out / "trajectory_data" / pair
    work.mkdir(parents=True, exist_ok=True)
    details = {"target": item.get("target", ""), "ligand": item.get("ligand", ""), "pdf": ""}
    pocket_issue = ""
    if pose is not None:
        try:
            plotted["pocket_figure"] = docking_figure(work, pose / pair, item | (selected or {}))
        except Exception as exc:
            pocket_issue = f"Docked pose could not be rendered: {exc}"
    else:
        pocket_issue = "The selected Vina pose is unavailable for this pair."
    if pocket_issue:
        message = " | ".join(filter(None, (message, pocket_issue)))
    missing = []
    try:
        figures = []
        for key, title, horizontal in PANELS:
            image = plotted.get(keys.get(key, key))
            if image is None:
                missing.append(key)
                if key == "binding_energy":
                    reason = energy_detail or "MM/PBSA results are unavailable for this pair."
                elif key == "pocket":
                    reason = pocket_issue
                else:
                    reason = message or "Required analysis data are unavailable for this pair."
                image = placeholder(work, key, title, reason, horizontal)
            figures.append(image)
            details[key] = str(image.relative_to(args.out))
        write_pdf(file, pair, figures)
        details["pdf"] = str(file.relative_to(args.out))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        file.unlink(missing_ok=True)
        message = f"PDF generation failed: {exc}"
        for key, _, _ in PANELS:
            details.setdefault(key, "")
    details["figures_unavailable"] = ";".join(missing)
    times = plotted.get("protein_rmsd")
    details["trajectory_duration_ns"] = (times[-1, 0] - times[0, 0]) / 1000 if times is not None else ""
    details["trajectory_frames"] = len(times) if times is not None else ""
    for name, data_key, column in (
        ("mean_backbone_rmsd_nm", "protein_rmsd", 1), ("mean_ligand_rmsd_nm", "ligand_rmsd", 1),
        ("mean_rg_nm", "rg_sampled", 1), ("mean_protein_sasa_nm2", "sasa", 2), ("mean_hbond_count", "hbond", 1),
    ):
        values = plotted.get(data_key)
        details[name] = f"{values[:, column].mean():.6g}" if values is not None and values.shape[1] > column else ""
    details["analysis_notes"] = message
    details["binding_energy_status"] = energy_status
    details["binding_energy_detail"] = energy_detail
    return [pair, details["pdf"], "pocket_figure" in plotted, "overview" in plotted, message,
            "overview" in plotted, False, rmsd_issue(system_info, plotted, message),
            "ligand_rmsd" in plotted], details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("stage-root", "vina-dir", "out"):
        parser.add_argument(f"--{opt}", type=Path, required=True)
    for opt in ("pose-dir", "system-dir", "prod-dir"):
        parser.add_argument(f"--{opt}", default="")
    parser.add_argument("--no-system-results", action="store_true")
    parser.add_argument("--require-complete-md", action="store_true")
    parser.add_argument("--pair-manifest", type=Path)
    parser.add_argument("--md-prefix", default="md")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--analysis-max-frames", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=300)
    parser.add_argument("--mmpbsa-bin", default="")
    parser.add_argument("--mmpbsa-results-dir", default="")
    parser.add_argument("--mmpbsa-status", default="not_requested")
    parser.add_argument("--mmpbsa-detail", default="")
    parser.add_argument("--component-params-dir", type=Path)
    parser.add_argument("--mmpbsa-frames", type=int, default=50)
    parser.add_argument("--mmpbsa-start-fraction", type=float, default=.5)
    parser.add_argument("--salt-m", type=float, default=.15)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.workers < 1 or args.analysis_max_frames < 12 or args.mmpbsa_frames < 3:
        parser.error("Need at least one worker, 12 analysis frames and 3 endpoint frames")
    if not (0 <= args.mmpbsa_start_fraction < 1 and math.isfinite(args.temperature) and args.temperature > 0
            and math.isfinite(args.salt_m) and args.salt_m >= 0):
        parser.error("Invalid analysis temperature, ionic strength or MM/PBSA start fraction")
    if args.stride < 1 or not PAIR.fullmatch(args.md_prefix) or args.md_prefix in {".", ".."}:
        parser.error("Invalid trajectory prefix or stride")
    pose = stage_dir(args.pose_dir, args.stage_root, "poses", "selected_poses.csv")
    system = None if args.no_system_results else stage_dir(
        args.system_dir, args.stage_root, "systems", "system_summary.csv"
    )
    if args.prod_dir and not args.require_complete_md and not Path(args.prod_dir).is_dir():
        parser.error(f"Missing production directory {args.prod_dir}")
    manifest = keyed(args.vina_dir / "vina_manifest.csv")
    selected = keyed(pose / "selected_poses.csv") if pose else {}
    systems = keyed(system / "system_summary.csv") if system else {}
    pairs = keyed(args.pair_manifest) if args.pair_manifest else (manifest or selected or systems)
    if not pairs:
        parser.error("No pairs found in Vina manifest, selected pose table or system summary")
    if any(not PAIR.fullmatch(pair) or pair in {".", ".."} for pair in pairs):
        parser.error("Invalid pair name in input")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "pdf").mkdir()
    print(f"Vina: {args.vina_dir}\nPoses: {pose}\nSystems: {system}\nProduction: {args.prod_dir or '—'}", flush=True)
    tasks = [(pair, item, pose, selected.get(pair), system, systems.get(pair, {}), args)
             for pair, item in sorted(pairs.items())]
    failures = 0
    with (args.out / "reports.csv").open("w", newline="", encoding="utf-8") as handle, \
         (args.out / "figure_manifest.csv").open("w", newline="", encoding="utf-8") as panel_handle, \
         ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as executor:
        writer = csv.writer(handle)
        writer.writerow(["pair", "pdf", "structure_rendered", "trajectory_plotted", "detail",
                         "protein_rmsd_plotted", "ligand_rmsd_plotted", "rmsd_detail", "ligand_rmsd_available"])
        panels = None
        for row, details in executor.map(report_pair, tasks):
            if panels is None:
                panels = csv.DictWriter(panel_handle, ("pair", *details))
                panels.writeheader()
            panels.writerow({"pair": row[0], **details})
            writer.writerow(row)
            failures += not bool(row[1])
            handle.flush()
            panel_handle.flush()
            print(f"[{row[0]}] {row[1] or row[4]}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
