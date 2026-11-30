"""Additional per-pair trajectory observables used in the PDF."""
from __future__ import annotations

import csv
import math
from collections import Counter

import numpy as np


def record_series(work, name, gmx, args, run, read, selection=""):
    run([gmx, *args], work, f"{name}.log", selection)
    return read(work / f"{name}.xvg", strict_time=name != "rmsf")


def rmsf(gmx, work, trajectory, run, read):
    return record_series(
        work, "rmsf", gmx, ["rmsf", "-s", "rms_reference.gro", "-n", "groups.ndx",
                            "-f", trajectory, "-res", "-o", "rmsf.xvg", "-xvg", "none"],
        run, read, "1\n",
    )


def pocket_contacts(gmx, work, base, raw, run, protein_selection):
    expression = f'({protein_selection}) and mass > 2.5 and within 0.4 of (resname LIG and mass > 2.5)'
    run([gmx, "select", *base, "-f", str(raw), "-select", expression,
         "-oi", "contact_atoms.dat", "-pbc"], work, "pocket_contacts.log")
    reference = (work / "rms_reference.gro").read_text().splitlines()
    natoms = int(reference[1])
    atom_to_residue = {}
    ordinal, previous = 0, None
    for i, line in enumerate(reference[2:2 + natoms], start=1):
        tag = line[:10]
        if tag != previous:
            ordinal += 1
            previous = tag
        atom_to_residue[i] = f"{ordinal}:{tag[5:10].strip()}{tag[:5].strip()}"
    counts = Counter()
    initial = None
    series = []
    with (work / "contact_atoms.dat").open() as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith(("#", "@")):
                continue
            time, count, *indices = line.split()
            if int(count) != len(indices):
                raise ValueError("Contact selection count does not match the atom IDs")
            residues = {atom_to_residue[int(i)] for i in indices}
            if initial is None:
                initial = residues
            counts.update(residues)
            series.append((float(time), len(residues & initial), len(residues)))
    if not series:
        raise ValueError("No contact selection frames were written")
    with (work / "pocket_contact_occupancy.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["residue_model_index_and_label", "initial_pocket", "fraction_of_frames", "n_frames"])
        for label in sorted(counts, key=lambda r: int(r.split(":")[0])):
            out.writerow([label, int(label in initial), counts[label] / len(series), len(series)])
    with (work / "pocket_contacts_over_time.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["time_ps", "initial_pocket_residues_contacting", "all_residues_contacting"])
        out.writerows(series)
    ranked = sorted(((label, counts[label] / len(series)) for label in initial),
                    key=lambda x: (-x[1], int(x[0].split(":")[0])))
    return ranked, np.asarray(series)


def representative_poses(gmx, work, trajectory, frames, run):
    stride = max(1, math.ceil(frames / 200))
    run([gmx, "trjconv", "-s", "rms_reference.gro", "-n", "groups.ndx", "-f", trajectory,
         "-fit", "rot+trans", "-skip", str(stride), "-o", "aligned_ligand_samples.pdb"],
        work, "representative_poses.log", "1\n3\n")
    data, current = [], []
    for line in (work / "aligned_ligand_samples.pdb").read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            current.append([float(line[i:i+8]) for i in (30, 38, 46)])
        elif line.startswith(("ENDMDL", "END")) and current:
            data.append(current)
            current = []
    if current:
        data.append(current)
    samples = np.asarray(data)
    if not len(samples):
        raise ValueError("No aligned ligand coordinates")
    # Greedy GROMOS-style clustering of sampled poses in the protein-aligned frame.
    delta = np.linalg.norm((samples[:, None] - samples[None, :]).reshape(len(samples), len(samples), -1),
                           axis=2) / math.sqrt(samples.shape[1])
    neighbors = delta <= 2.0
    remaining = np.ones(len(samples), dtype=bool)
    clusters = []
    while remaining.any():
        candidates = np.flatnonzero(remaining)
        center = int(candidates[np.argmax(neighbors[np.ix_(candidates, candidates)].sum(axis=1))])
        members = np.flatnonzero(neighbors[center] & remaining)
        remaining[members] = False
        clusters.append((center, len(members)))
    with (work / "ligand_pose_clusters.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["cluster", "sample_model_1based", "frames_in_cluster", "fraction_sampled", "cutoff_A"])
        for index, (center, size) in enumerate(clusters, start=1):
            out.writerow([index, center + 1, size, size / len(samples), 2.0])
    pml = work / "view_pose_clusters.pml"
    cmds = ["load rms_reference.gro, first_frame", "hide everything, all",
            "show cartoon, first_frame and polymer.protein", "color gray70, first_frame",
            "load aligned_ligand_samples.pdb, samples", "disable samples",
            "create initial_ligand, samples, 1, 1", "color marine, initial_ligand"]
    for i, (center, _) in enumerate(clusters[:2], start=1):
        cmds += [f"create cluster_{i}, samples, {center + 1}, 1",
                 f"color {['orange', 'teal'][i - 1]}, cluster_{i}"]
    cmds += ["show sticks, enabled and resn LIG", "zoom enabled and resn LIG, 6", "bg_color white"]
    pml.write_text("\n".join(cmds) + "\n")
    return [(samples[0], "First frame")] + [
        (samples[c], f"Cluster {i} ({n / len(samples):.0%})")
        for i, (c, n) in enumerate(clusters[:2], start=1)
    ]


def thermodynamics(gmx, work, energy, run, read):
    data = {}
    for key in ("Temperature", "Density", "Pressure", "Potential"):
        name = key.lower()
        data[key] = record_series(work, name, gmx,
                                  ["energy", "-f", str(energy), "-o", f"{name}.xvg", "-xvg", "none"],
                                  run, read, f"{key}\n0\n")
    return data
