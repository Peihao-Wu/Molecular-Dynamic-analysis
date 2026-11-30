#!/usr/bin/env python3
"""Export Vina poses and prepare structures for force field assignment."""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem

SCORE_PATTERN = re.compile(r"^REMARK VINA RESULT:\s+(\S+)", re.MULTILINE)
FIELDS = (
    "pair", "target", "ligand", "rank", "selected", "vina_score_kcal_mol",
    "ligand_formal_charge", "minimum_distance_A", "contacts_under_2A",
    "contact_residues_4A", "heme_fe_distance_A", "flags",
)


def read_table(path: Path, key: str) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        table = {}
        for row in csv.DictReader(handle):
            value = row[key]
            if not value or value in table:
                raise ValueError(f"{path}: empty or duplicate {key} {value!r}")
            table[value] = row
        return table


def write_table(path: Path, fields, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def local_file(root: Path, recorded: str, relative: Path) -> Path:
    path = root / relative
    if path.is_file():
        return path
    return Path(recorded).resolve(strict=True)


def read_sdf(path: Path):
    poses = list(Chem.SDMolSupplier(str(path), removeHs=False))
    if not poses or any(m is None or m.GetNumConformers() != 1 for m in poses):
        raise ValueError(f"Could not read molecular coordinates from {path}")
    return poses


def molecular_identity(mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)


def atoms_only(lines: list[str]) -> list[str]:
    return [line for line in lines if line[:6].strip() in {"ATOM", "HETATM"}]


def receptor_heavy_atoms(receptor: list[str]):
    coords, residues, iron = [], [], []
    for line in atoms_only(receptor):
        element = line[76:78].strip().upper()
        atom_name = line[12:16].strip()
        if element in {"H", "D"} or (not element and atom_name.lstrip("0123456789").startswith(("H", "D"))):
            continue
        xyz = [float(line[j:j + 8]) for j in (30, 38, 46)]
        coords.append(xyz)
        residues.append(f"{line[21].strip() or '_'}:{line[22:27].strip()}:{line[17:20].strip()}")
        if line[17:20].strip() == "HEM" and atom_name.upper() == "FE":
            iron.append(len(coords) - 1)
    if not coords:
        raise ValueError("Receptor has no heavy atoms")
    return np.asarray(coords), residues, iron


def write_complex(path: Path, receptor: list[str], ligand) -> None:
    # Use unique serials, including when a retained cofactor reused a protein serial.
    rec_records = []
    serial = 1
    for line in receptor:
        if line.startswith(("ATOM  ", "HETATM")):
            rec_records.append(line[:6] + f"{serial:5d}" + line[11:])
            serial += 1
        elif line.startswith("TER"):
            rec_records.append("TER")
    if not atoms_only(rec_records):
        raise ValueError("Docking receptor has no atoms")
    ligand_block = Chem.MolToPDBBlock(ligand).splitlines()
    if not rec_records[-1].startswith("TER"):
        rec_records.append("TER")
    used_chains = {line[21] for line in atoms_only(rec_records)}
    chain = next((c for c in "ZYXWVUTSRQPONMLKJIHGFEDCBA0123456789" if c not in used_chains), None)
    if chain is None:
        raise ValueError("No available PDB chain ID for the docked ligand")
    ligand_serials = {}
    for line in atoms_only(ligand_block):
        if serial > 99999:
            raise ValueError("Complex exceeds PDB atom serial format")
        ligand_serials[int(line[6:11])] = serial
        rec_records.append(
            f"HETATM{serial:5d}" + line[11:17] + f"LIG {chain}   1 " + line[27:]
        )
        serial += 1
    bonds = []
    for line in ligand_block:
        if line.startswith("CONECT"):
            ids = [int(line[i:i+5]) for i in range(6, len(line), 5) if line[i:i+5].strip()]
            bonds.append("CONECT" + "".join(f"{ligand_serials[i]:5d}" for i in ids))
    path.write_text("\n".join([*rec_records, "TER", *bonds, "END", ""]))


def prepare_pair(row, result, source, rank, vina_dir, out, exporter):
    pair, target, ligand_id = (row[key] for key in ("pair", "target", "ligand"))
    if any(Path(name).name != name or name in {".", ".."} for name in (pair, target, ligand_id)):
        raise ValueError("Invalid name in Vina manifest")
    if result["status"] != "ok":
        raise ValueError(f"Vina status is {result['status']}")
    chain = source["chain"] or "blank"
    receptor_path = vina_dir / "receptors" / f"{target}_chain{chain}_repaired.pdb"
    receptor = receptor_path.read_text().splitlines()
    receptor_xyz, residues, iron = receptor_heavy_atoms(receptor)
    if source["heme_kept"].casefold() == "true" and not iron:
        raise ValueError(f"HEM Fe not found in {receptor_path}")
    reference = read_sdf(vina_dir / "ligands" / f"{ligand_id}_prepared.sdf")
    if len(reference) != 1:
        raise ValueError("Expected exactly one prepared reference ligand")
    reference_identity = molecular_identity(reference[0])
    docked = local_file(vina_dir, result["output_pdbqt"], Path("docking_results") / pair / f"{pair}.pdbqt")
    scores = [float(s) for s in SCORE_PATTERN.findall(docked.read_text())]
    if not 1 <= rank <= len(scores) or not np.isfinite(scores).all():
        raise ValueError(f"Requested rank {rank} with {len(scores)} readable Vina scores")
    pair_out = out / pair
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / pair
        stage.mkdir()
        all_poses = stage / "all_poses.sdf"
        run = subprocess.run([exporter, str(docked), "-s", str(all_poses)], text=True, capture_output=True)
        if run.returncode or not all_poses.is_file():
            raise RuntimeError(f"Meeko export failed (exit {run.returncode}): {run.stderr.strip() or run.stdout.strip()}")
        poses = read_sdf(all_poses)
        if len(poses) != len(scores):
            raise ValueError(f"Meeko wrote {len(poses)} poses for {len(scores)} Vina scores")
        metrics = []
        for i, (mol, score) in enumerate(zip(poses, scores), start=1):
            if molecular_identity(mol) != reference_identity:
                raise ValueError(f"Pose {i}: exported chemistry differs from the prepared ligand")
            xyz = mol.GetConformer().GetPositions()
            heavy = [atom.GetAtomicNum() > 1 for atom in mol.GetAtoms()]
            if not any(heavy) or not np.isfinite(xyz).all():
                raise ValueError(f"Pose {i}: invalid coordinates")
            distance = np.linalg.norm(xyz[heavy, None, :] - receptor_xyz[None, :, :], axis=2)
            min_dist = float(distance.min())
            contact_residues = list(dict.fromkeys(
                res for res, near in zip(residues, (distance <= 4.0).any(axis=0)) if near
            ))
            flags = []
            if min_dist < 2.0:
                flags.append("short_contact")
            if not contact_residues:
                flags.append("no_contact_within_4A")
            if iron:
                flags.append("heme_parameters_required")
            metrics.append(dict(zip(FIELDS, (
                pair, target, ligand_id, i, int(i == rank), f"{score:.3f}",
                Chem.GetFormalCharge(mol), f"{min_dist:.3f}", int((distance < 2.0).sum()),
                " ".join(contact_residues), f"{distance[:, iron].min():.3f}" if iron else "",
                " ".join(flags),
            ))))
        selected = poses[rank - 1]
        selected.SetIntProp("vina_rank", rank)
        selected.SetDoubleProp("vina_score_kcal_mol", scores[rank - 1])
        with Chem.SDWriter(str(stage / "ligand_selected.sdf")) as writer:
            writer.write(selected)
        shutil.copyfile(receptor_path, stage / "receptor.pdb")
        write_complex(stage / "complex_selected.pdb", receptor, selected)
        stage.rename(pair_out)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vina-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank-file", type=Path, help="Optional CSV with pair,rank columns")
    args = parser.parse_args()
    exporter = shutil.which("mk_export.py")
    if not exporter:
        parser.error("Meeko mk_export.py was not found in the active environment")

    vina_dir = args.vina_dir.resolve()
    out = args.out.resolve()
    manifest = read_table(vina_dir / "vina_manifest.csv", "pair")
    results = read_table(vina_dir / "vina_docking_summary.csv", "pair")
    sources = read_table(vina_dir / "receptor_sources.csv", "target")
    if not manifest:
        parser.error("Vina manifest has no pairs")
    ranks = read_table(args.rank_file, "pair") if args.rank_file else {}
    if unknown := ranks.keys() - manifest.keys():
        parser.error(f"Pair names in rank file missing from manifest: {sorted(unknown)}")
    out.mkdir(parents=True, exist_ok=False)
    all_metrics, selected_metrics, failed = [], [], []
    for pair, row in manifest.items():
        try:
            rank = int(ranks[pair]["rank"]) if pair in ranks else 1
            metrics = prepare_pair(row, results[pair], sources[row["target"]],
                                   rank, vina_dir, out, exporter)
            all_metrics.extend(metrics)
            selected_metrics.append(metrics[rank - 1])
            print(f"[ok] {pair} rank={rank} n_poses={len(metrics)}", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            failed.append({"pair": pair, "error": str(exc)})
            print(f"[failed] {pair}: {exc}", flush=True)

    write_table(out / "all_poses_qc.csv", FIELDS, all_metrics)
    write_table(out / "selected_poses.csv", FIELDS, selected_metrics)
    write_table(out / "failed_pairs.csv", ("pair", "error"), failed)
    print(f"Exported {len(selected_metrics)}/{len(manifest)} pairs to {out}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
