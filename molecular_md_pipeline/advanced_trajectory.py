"""Trajectory measurements used in the extended per-pair figures."""
from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

DSSP_CLASS = dict.fromkeys("~P", 0) | dict.fromkeys("HGI", 1) | dict.fromkeys("EB", 2) | dict.fromkeys("ST", 3)
HBOND_GROUP = re.compile(r"^\[\s*hbonds_.*_frame_(\d+)\s*\]$")


def csv_table(path, columns, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def write_ndx(path, groups):
    with path.open("w") as handle:
        for name, indices in groups.items():
            handle.write(f"[ {name} ]\n")
            for start in range(0, len(indices), 15):
                handle.write(" ".join(map(str, indices[start:start + 15])) + "\n")


def numeric_xvg(path):
    with path.open() as handle:
        table = np.loadtxt(
            (line for line in handle if line.strip() and not line.lstrip().startswith(("@", "#"))),
            ndmin=2,
        )
    if not len(table) or table.shape[1] < 2 or not np.isfinite(table).all():
        raise ValueError(f"Missing or invalid numerical data in {path.name}")
    if np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError(f"Non-increasing times in {path.name}")
    return table


def gro_atoms(path):
    with path.open() as handle:
        handle.readline()
        count = int(handle.readline())
        names = []
        for _ in range(count):
            line = handle.readline()
            if len(line) < 44:
                raise ValueError(f"Incomplete atom record in {path.name}")
            names.append((line[:5].strip(), line[5:10].strip(), line[10:15].strip()))
    return names


def align(frames, anchor_indices):
    """Fit every frame to the first with a proper (nonreflecting) Kabsch rotation."""
    anchor = frames[:, anchor_indices, :]
    centers = anchor.mean(axis=1)
    centered = anchor - centers[:, None, :]
    left, _, right = np.linalg.svd(centered.transpose(0, 2, 1) @ centered[0])
    left[:, :, -1] *= np.linalg.det(left @ right)[:, None]
    return (frames - centers[:, None, :]) @ (left @ right)


def dihedral(a, b, c, d):
    u = b - a
    v = c - b
    w = d - c
    n1, n2 = np.cross(u, v), np.cross(v, w)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    v = v / np.where(norm > 0, norm, np.nan)
    return np.degrees(np.arctan2(np.sum(np.cross(n1, n2) * v, axis=-1), np.sum(n1 * n2, axis=-1)))


def conformations(gmx, work, tpr, sampled, groups, atoms, run):
    backbone = groups[1]
    write_ndx(work / "advanced_backbone.ndx", {"Backbone": backbone})
    run([gmx, "traj", "-s", str(tpr), "-n", "advanced_backbone.ndx", "-f", sampled, "-ox",
         "backbone_coordinates.xvg", "-xvg", "none", "-tu", "ps", "-fp", "-nopbc"],
        work, "advanced_backbone.log", "0\n")
    source = numeric_xvg(work / "backbone_coordinates.xvg")
    if source.shape[1] != 1 + 3 * len(backbone) or len(source) < 3:
        raise ValueError("Expected at least three backbone frames with one XYZ triplet per atom")
    residues = {}
    for i, ndx in enumerate(backbone):
        number, name, atom = atoms[ndx - 1]
        residues.setdefault((number, name), {})[atom] = i
    labels = [f"{name}{number}" for number, name in residues]
    rows = list(residues.values())
    if not all({"N", "CA", "C"} <= row.keys() for row in rows):
        raise ValueError("Some protein residues lack N, CA or C")
    ca_ids = [row["CA"] for row in rows]
    xyz = align(source[:, 1:].reshape(len(source), -1, 3), ca_ids)
    ca = xyz[:, ca_ids]
    centered = ca - ca.mean(axis=0)
    dot = np.einsum("fij,fkj->ik", centered, centered, optimize=True)
    norms = np.sqrt(np.maximum(0, np.diag(dot)))
    denom = np.outer(norms, norms)
    dccm = np.full(dot.shape, np.nan)
    np.divide(dot, denom, out=dccm, where=denom > 0)
    dccm = np.clip(dccm, -1, 1)
    vector = centered.reshape(len(ca), -1)
    values, vectors = np.linalg.eigh(vector.T @ vector)
    values = np.maximum(values, 0)
    if values[-2] <= 0:
        raise ValueError("C-alpha trajectory has fewer than two nonconstant principal components")
    basis = vectors[:, -2:][:, ::-1]
    basis *= np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(2)])
    pc = vector @ basis
    variance = 100 * values[-2:][::-1] / values.sum()
    time = source[:, 0]
    csv_table(work / "pca.csv", ("time_ps", "PC1_nm", "PC2_nm"), zip(time, *pc.T))
    csv_table(work / "dccm.csv", ("residue", *labels), zip(labels, *dccm.T))
    csv_table(work / "residue_map.csv", ("order", "simulation_residue"), enumerate(labels, 1))
    np.savez_compressed(work / "pca_basis.npz", basis=basis, mean_ca_nm=ca.mean(axis=0),
                        variance_percent=variance, residue_labels=labels)
    (work / "backbone_coordinates.xvg").unlink()
    rama = []
    with (work / "ramachandran.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("time_ps", "residue", "class", "phi_deg", "psi_deg"))
        for i in range(1, len(rows) - 1):
            previous, current, following = rows[i - 1:i + 2]
            # Skip chain breaks instead of connecting residues across missing loops.
            if max(np.linalg.norm(xyz[0, previous["C"]] - xyz[0, current["N"]]),
                   np.linalg.norm(xyz[0, current["C"]] - xyz[0, following["N"]])) > 0.19:
                continue
            p, n, a, c, q = xyz[:, [previous["C"], current["N"], current["CA"], current["C"],
                                     following["N"]]].transpose(1, 0, 2)
            phi, psi = dihedral(p, n, a, c), dihedral(n, a, c, q)
            name, next_name = labels[i][:3], labels[i+1][:3]
            cls = name if name in {"GLY", "PRO"} else "Pre-Pro" if next_name == "PRO" else "General"
            writer.writerows(zip(time, [labels[i]] * len(time), [cls] * len(time), phi, psi))
            rama.append((cls, phi, psi))
    return time, labels, pc, variance, dccm, rama


def dssp(gmx, work, tpr, sampled, selection, run):
    run([gmx, "dssp", "-s", str(tpr), "-f", sampled, "-sel", selection, "-o", "dssp.dat",
         "-num", "dssp_counts.xvg", "-tu", "ps", "-xvg", "none"],
        work, "dssp.log")
    rows = ["".join(line.split()).replace("=", "") for line in (work / "dssp.dat").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "@"))]
    time = numeric_xvg(work / "dssp_counts.xvg")[:, 0]
    if len(time) != len(rows) or len({len(line) for line in rows}) != 1:
        raise ValueError("DSSP residue/frame count differs between output files")
    matrix = np.asarray([[DSSP_CLASS.get(letter, -1) for letter in row] for row in rows])
    if (matrix < 0).any():
        raise ValueError("Unrecognized DSSP state in dssp.dat")
    return time, matrix


def hbond_frames(path, count):
    frames = {}
    index = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("["):
            match = HBOND_GROUP.fullmatch(line)
            index = int(match[1]) if match else None
            if index is not None:
                if index in frames:
                    raise ValueError("Duplicate frame-specific hydrogen bond groups")
                frames[index] = set()
        elif index is not None and line:
            donor, _, acceptor = map(int, line.split())
            frames[index].add((donor, acceptor))
    keys = sorted(frames)
    if len(keys) != count or keys != list(range(keys[0], keys[0] + count)):
        raise ValueError("Hydrogen bond frame groups do not match the count time series")
    return [frames[key] for key in keys]


def hydrogen_bonds(gmx, work, tpr, trajectory, selection, times, atoms, run):
    try:
        run([gmx, "hbond", "-s", str(tpr), "-f", trajectory, "-r", selection, "-t", "resname LIG",
             "-hbr", "0.35", "-hba", "30", "-o", "hbond_frames.ndx", "-pf", "-num", "hbond_counts.xvg",
             "-tu", "ps", "-xvg", "none"], work, "hbond_extended.log")
    except RuntimeError:
        log = (work / "hbond_extended.log").read_text(errors="replace")
        if "has no donors AND has no acceptors" not in log:
            raise
        frames = [set() for _ in times]
    else:
        times = numeric_xvg(work / "hbond_counts.xvg")[:, 0]
        frames = hbond_frames(work / "hbond_frames.ndx", len(times))
    appearances = defaultdict(list)
    for frame, pairs in enumerate(frames):
        for key in sorted(pairs):
            appearances[key].append(frame)
    records = []
    gaps = np.diff(times)
    nominal = float(np.median(gaps)) if len(gaps) else 0.0
    for (donor, acceptor), ids in appearances.items():
        indices = np.asarray(ids)
        cuts = np.flatnonzero((np.diff(indices) != 1) |
                              (np.diff(times[indices]) > 1.51 * nominal)) + 1
        segments = [(times[block[0]], times[block[-1]]) for block in np.split(indices, cuts)]
        first, second = (atoms[index - 1] for index in (donor, acceptor))
        label = f"{first[1]}{first[0]}:{first[2]} → {second[1]}{second[0]}:{second[2]}"
        records.append((label, donor, acceptor, len(indices) / len(times),
                        max(end - start for start, end in segments), segments))
    records.sort(key=lambda row: (-row[3], row[0], row[1], row[2]))
    csv_table(work / "hbond_occupancy.csv", ("bond", "donor_atom", "acceptor_atom", "fraction",
              "longest_observed_span_ps"), (row[:5] for row in records))
    csv_table(work / "hbond_intervals.csv", ("donor_atom", "acceptor_atom", "start_ps", "end_ps"),
              ((row[1], row[2], start, end) for row in records for start, end in row[5]))
    counts = np.asarray([len(frame) for frame in frames])
    csv_table(work / "hbond_pair_counts.csv", ("time_ps", "unique_donor_acceptor_pairs"), zip(times, counts))
    return times, counts, records, frames


def collect_extended(gmx, work, tpr, continuous, selection, groups, data, max_frames, run, collect):
    atoms = gro_atoms(work / "rms_reference.gro")
    time = data["protein_rmsd"][:, 0]
    stride = max(1, math.ceil(len(time) / max_frames))
    sampled = str(Path(continuous).with_name("advanced_samples.xtc"))
    run([gmx, "trjconv", "-s", str(tpr), "-f", continuous, "-n", "groups.ndx", "-skip",
         str(stride), "-o", sampled], work, "advanced_sampling.log", "0\n")
    sampled_times = time[::stride]
    for name, args in (
        ("rg_sampled", ["gyrate", "-sel", selection, "-o", "rg_sampled.xvg"]),
        ("sasa", ["sasa", "-surface", f"({selection}) or resname LIG HEM",
                  "-output", selection, "-o", "sasa.xvg"]),
    ):
        def measure():
            run([gmx, args[0], "-s", str(tpr), "-f", sampled, *args[1:], "-xvg", "none", "-tu", "ps"],
                work, f"{name}.log")
            return numeric_xvg(work / f"{name}.xvg")
        collect(name, measure)
    collect("conformation", conformations, gmx, work, tpr, sampled, groups, atoms, run)
    collect("dssp", dssp, gmx, work, tpr, sampled, selection, run)
    collect("hbonds_extended", hydrogen_bonds, gmx, work, tpr, sampled, selection, sampled_times, atoms, run)
    csv_table(work / "advanced_sample_times.csv", ("time_ps",), ((t,) for t in sampled_times))
    if "rg_sampled" in data:
        collect("representative", representative_frame, gmx, work, tpr, sampled, time,
                work / "ligand_pose_clusters.csv", groups, atoms, run)


def representative_frame(gmx, work, tpr, sampled, trajectory_times, clusters_path, groups, atoms, run):
    """Export the sampled frame closest to the dominant ligand cluster representative."""
    frame = 0
    if clusters_path.is_file():
        with clusters_path.open() as handle:
            cluster = next(csv.DictReader(handle))
        # The existing cluster analysis takes every ceil(total_frames / 200)th frame.
        frame = (int(cluster["sample_model_1based"]) - 1) * max(1, math.ceil(len(trajectory_times) / 200))
    times = numeric_xvg(work / "rg_sampled.xvg")[:, 0]
    time = times[int(np.argmin(np.abs(times - trajectory_times[frame])))]
    heme = [i for i, atom in enumerate(atoms, 1) if atom[1] == "HEM" and not atom[2].startswith("H")]
    solute = sorted(set(groups[2] + groups[3] + heme))
    write_ndx(work / "representative_solute.ndx", {"Complex": solute})
    run([gmx, "trjconv", "-s", str(tpr), "-f", sampled, "-n", "representative_solute.ndx",
         "-dump", f"{time:.9g}", "-o", "representative_complex.pdb"], work, "representative_complex.log", "0\n")
    csv_table(work / "representative_atom_map.csv", ("pdb_atom_order", "topology_atom"),
              enumerate(solute, 1))
    return time, solute
