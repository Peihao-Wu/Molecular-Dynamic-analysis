"""Optional single-trajectory MM/PBSA with GROMACS/AMBER-compatible inputs."""
from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from advanced_figures import save_figure
from advanced_trajectory import csv_table, gro_atoms, write_ndx

KCAL_TO_KJ = 4.184
COMPONENTS = ("VDWAALS", "EEL", "EPB", "ENPOLAR", "EDISPER", "GGAS", "GSOLV", "TOTAL")
IC6_TARGETS = {"CYP2E1", "CYP2E1_3LC4"}


def energy_summary(path):
    in_delta = False
    values = {}
    sd_column = 1
    contents = path.read_text()
    if "INCONSISTENCIES EXIST WITHIN INTERNAL POTENTIAL TERMS" in contents:
        raise ValueError("MM/PBSA reported inconsistent single-trajectory internal energy terms")
    for line in contents.splitlines():
        if re.search(r"(Delta|Differences).*Complex.*Receptor.*Ligand", line, re.I):
            in_delta = True
            values = {}
            continue
        if not in_delta:
            continue
        if "Energy Component" in line and "SD(Prop.)" in line:
            sd_column = 2
        match = re.match(r"\s*(?:Δ|DELTA\s+)?\s*([A-Z0-9-]+)\s+(.+)", line)
        if match and match[1] in COMPONENTS:
            numbers = match[2].split("|", 1)[0].strip().rstrip("+").split()
            values[match[1]] = tuple(float(numbers[i]) * KCAL_TO_KJ for i in (0, sd_column))
    if not {"TOTAL", "EPB"} <= values.keys() or not all(np.isfinite(row).all() for row in values.values()):
        raise ValueError("Could not recognize MM/PBSA delta energy terms (TOTAL and EPB required)")
    return [(key, *values[key]) for key in COMPONENTS if key in values]


def decomposition(path):
    delta = total = False
    has_total_header = False
    mean_index = sd_index = None
    result = []
    with path.open(newline="") as handle:
        lines = list(csv.reader(handle))
    for fields in lines:
        if not fields:
            continue
        clean = fields[0].strip()
        if re.match(r"^(DELTAS|Delta Energies|Delta \(Complex)", clean, re.I):
            delta, total = True, False
            continue
        if delta and "Energy Decomposition:" in clean:
            if total:
                break
            total = clean.startswith("Total")
            continue
        if not total:
            continue
        if len(fields) > 1:
            # gmx_MMPBSA 1.6/1.7 can write CSV to a .dat-named decomposition file.
            if clean == "Residue" and "TOTAL" in fields:
                has_total_header = True
                continue
            if has_total_header and not clean:
                # The heading has compact placeholders in some 1.7 releases. The
                # last repeated statistics block always belongs to TOTAL.
                names = [name.strip().upper() for name in fields]
                averages = [i for i, name in enumerate(names) if name in {"AVG.", "AVG", "AVERAGE"}]
                if averages:
                    mean_index = averages[-1]
                    sd_index = next((i for i in range(mean_index + 1, len(names))
                                     if names[i] in {"SD", "STD. DEV.", "STD DEV"}), None)
                continue
            if not clean.startswith("R:") or mean_index is None or sd_index is None:
                continue
            mean, sd = float(fields[mean_index]), float(fields[sd_index])
            label = clean
        elif clean.startswith("R:") and clean.count("|") >= 6:
            # In 1.7 ASCII the total column has 'mean +/- block SEM [SD(Prop.)/SD/SEM] / block SD'.
            term = clean.split("|")[-1]
            match = re.search(r"^\s*([-+0-9.eE]+).*\[\s*[-+0-9.eE]+/\s*([-+0-9.eE]+)/", term)
            if not match:
                continue
            mean, sd = map(float, match.groups())
            label = clean.split()[0]
        else:
            parts = clean.split()
            if len(parts) < 19 or not (clean.startswith("R:") or "R" in parts[:6]):
                continue
            try:
                mean, sd, _ = map(float, parts[-3:])
            except ValueError:
                continue
            label = parts[0] if ":" in parts[0] else f"{parts[0]}{parts[1]}"
        if np.isfinite((mean, sd)).all() and sd >= 0:
            result.append((label, mean * KCAL_TO_KJ, sd * KCAL_TO_KJ))
    if not result:
        raise ValueError("Could not recognize receptor residues in the DELTA total decomposition table")
    return result


def plot_energy(directory, out, model_note=""):
    components = energy_summary(directory / "FINAL_RESULTS_MMPBSA.dat")
    residues = decomposition(directory / "FINAL_DECOMP_MMPBSA.dat")
    csv_table(out / "binding_energy_components.csv", ("component", "average_kJ_mol", "SD_kJ_mol"), components)
    csv_table(out / "binding_energy_residues.csv", ("residue", "average_kJ_mol", "SD_kJ_mol"), residues)
    visible = sorted(sorted(residues, key=lambda row: -abs(row[1]))[:15], key=lambda row: row[1])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.95), layout="constrained",
                             gridspec_kw={"width_ratios": (1.8, 1)})
    if model_note:
        fig.suptitle(model_note, fontsize=9, color="#405666")
    colors = ("#c386df", "#df9ac1", "#ecc1aa", "#f3e995", "#dbed9d", "#b2dcd9", "#7abfe7")
    from matplotlib.colors import LinearSegmentedColormap
    palette = LinearSegmentedColormap.from_list("residue_energy", colors)
    for ax, series, letter in zip(axes, (visible, components), "ab"):
        names, mean, sd = zip(*series)
        x = np.arange(len(series))
        ax.bar(x, mean, yerr=sd, capsize=2, color=palette(np.linspace(0, 1, len(series))),
               edgecolor="#74747b", linewidth=.45, error_kw={"elinewidth": .75, "capthick": .7})
        ax.set_xticks(x, names, rotation=55, ha="right", fontsize=7.5)
        ax.axhline(0, color="#51606D", lw=.7)
        ax.set_ylabel(("Residue contribution" if letter == "a" else "Energy contribution") + " (kJ mol⁻¹)")
        if letter == "a":
            ax.set_xlabel("Residues")
        ax.text(-.085, 1.04, letter, transform=ax.transAxes, fontsize=13)
        ax.tick_params(direction="in", top=True, right=True)
    return save_figure(fig, out, "binding_energy")


def ic6_input(top, atoms, indices, target, component_params_dir):
    from parmed.gromacs import GromacsTopologyFile

    from build_gromacs_systems import check_ic6_coordination
    from install_cyp2e1_ic6 import MARKER, verify_install

    if target not in IC6_TARGETS:
        raise ValueError("Automatic HEM MM/PBSA requires the CYP2E1 3LC4 IC6 model")
    params = top.parent / "component_params"
    if not (params / MARKER).is_file() and component_params_dir:
        params = Path(component_params_dir) / target
    verify_install(params)

    system = GromacsTopologyFile(str(top), parametrize=False)
    if len(system.atoms) != len(atoms) or any(
        (system.atoms[i - 1].residue.name, system.atoms[i - 1].name) != atoms[i - 1][1:]
        for i in indices
    ):
        raise ValueError("IC6 MM/PBSA topology and trajectory solute atom order do not match")
    check_ic6_coordination(system)
    return params


def audit_ic6_pb(folder, params, source_top):
    from parmed import load_file

    from build_gromacs_systems import check_ic6_coordination

    radii = {}
    for label, name in (("complex", "COM.prmtop"), ("receptor", "REC.prmtop"), ("ligand", "LIG.prmtop")):
        path = folder / name
        if not path.is_file():
            path = folder / f"_GMXMMPBSA_{name}"
        if not path.is_file():
            raise FileNotFoundError(f"Cannot audit IC6 PB radii: missing converted {name} in {folder}")
        system = load_file(str(path))
        if label == "ligand":
            if any(r.name in {"HEM", "CYP"} for r in system.residues):
                raise ValueError("HEM or its axial cysteine is present in the MM/PBSA ligand topology")
            continue
        check_ic6_coordination(system)
        iron = next(a for a in system.atoms if a.name == "FE" and a.residue.name == "HEM")
        radius = float(iron.solvent_radius)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError(f"Invalid HEM Fe PB radius in {name}")
        radii[label] = radius
    if not math.isclose(radii["complex"], radii["receptor"], rel_tol=0, abs_tol=1e-6):
        raise ValueError("The converted complex and receptor use different HEM Fe PB radii")
    record = {
        "model": "3LC4-IC6",
        "component_params": str(params),
        "source_topology": str(source_top),
        "pb_radius_set": "mbondi3",
        "radiopt": 0,
        "heme_fe_radius_angstrom": radii,
        "interpretation": "Standard mbondi3 assignment; no IC6-specific Fe PB radius calibration.",
    }
    (folder / "ic6_pb_model.json").write_text(json.dumps(record, indent=2) + "\n")
    return f"IC6 HEM · mbondi3 Fe radius {radii['complex']:.3g} Å · exploratory MM/PBSA"


def run_energy(binary, work, top, tpr, continuous, rmsd, gmx, run, max_frames, start_fraction, salt_m,
               *, target="", component_params_dir=None):
    atoms = gro_atoms(work / "rms_reference.gro")
    if not top.is_file():
        raise ValueError("MM/PBSA requires the matching system topol.top")
    apo, lig = [], []
    for i, (_, residue, _) in enumerate(atoms, 1):
        if residue == "LIG":
            lig.append(i)
        elif residue.upper() not in {"WAT", "HOH", "SOL", "TIP3", "TIP3P", "NA", "CL", "NA+", "CL-", "SOD", "CLA", "K", "K+"}:
            apo.append(i)
    if not apo or not lig:
        raise ValueError("Empty MM/PBSA receptor or LIG group")
    params = None
    if any(residue == "HEM" for _, residue, _ in atoms):
        params = ic6_input(top, atoms, (*apo, *lig), target, component_params_dir)
    folder = work / "mmpbsa"
    folder.mkdir()
    write_ndx(folder / "binding.ndx", {"Receptor": apo, "Ligand": lig})
    t = rmsd[:, 0]
    begin = t[0] + start_fraction * (t[-1] - t[0])
    count = int(np.count_nonzero(t >= begin))
    if count < 3:
        raise ValueError("MM/PBSA needs at least three frames in the chosen production window")
    skip = max(1, math.ceil(count / max_frames))
    run([gmx, "trjconv", "-s", str(tpr), "-f", continuous, "-n", str(work / "groups.ndx"),
         "-b", f"{begin:.10g}", "-skip", str(skip), "-o", "binding_frames.xtc"],
        folder, "binding_extract.log", "0\n")
    control = folder / "mmpbsa.in"
    general = "keep_files=1, PBRadii=4, radii_audit=1," if params else "keep_files=0,"
    pb = "radiopt=0, " if params else ""
    control.write_text(
        "Single-trajectory PB with per-residue decomposition\n"
        f"&general\n  startframe=1, interval=1, {general}\n/\n"
        f"&pb\n  {pb}istrng={salt_m:g},\n/\n"
        '&decomp\n  idecomp=2, dec_verbose=0, csv_format=1, print_res="within 6",\n/\n'
    )
    (folder / "sampling.txt").write_text(f"Production start threshold (ps): {begin:.8g}\nFrame skip: {skip}\n"
                                          f"PB ionic strength (mol/L): {salt_m:g}\n")
    executables = folder / "bin"
    executables.mkdir()
    (executables / "gmx").symlink_to(Path(gmx).absolute())
    command = [binary, "-O", "-nogui", "-i", "mmpbsa.in", "-cs", str(tpr), "-cp", str(top),
               "-ci", "binding.ndx", "-cg", "0", "1", "-ct", "binding_frames.xtc",
               "-o", "FINAL_RESULTS_MMPBSA.dat", "-do", "FINAL_DECOMP_MMPBSA.dat",
               "-eo", "energy_frames.csv", "-deo", "decomposition_frames.csv"]
    with (folder / "mmpbsa.log").open("w") as handle:
        proc = subprocess.run(command, cwd=folder, stdout=handle, stderr=subprocess.STDOUT,
                              env=os.environ | {"PATH": str(executables) + os.pathsep + os.environ["PATH"]})
    if proc.returncode:
        raise RuntimeError(f"gmx_MMPBSA exited {proc.returncode}. See {folder / 'mmpbsa.log'}")
    model_note = audit_ic6_pb(folder, params, top) if params else ""
    return plot_energy(folder, work, model_note)


def binary_path(setting):
    return shutil.which(setting) if setting else None
