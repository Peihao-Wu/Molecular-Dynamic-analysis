#!/usr/bin/env python3
"""Prepare blind-docking PDBQT inputs from the project's ORIGINAL PDB/SDF files.
Run inside the Slurm worker launched by run_md_workflow.sh.
"""
from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from receptor_components import (
    INVENTORY_FIELDS, discover_protein_chain, md_recipe_for, model_receptor, pdb_record,
    read_policy, receptor_policy, residue_id, residue_key, template_catalog,
)

DATA = Path(os.environ["VINA_DATA_DIR"]).resolve()
OUT = Path(os.environ["VINA_OUT_DIR"]).resolve()
PROT = DATA / "protein"
LIGDIR = DATA / ("compouds" if any(
    path.is_file() and path.suffix.lower() == ".sdf" for path in (DATA / "compouds").glob("*")
) else "compounds")
REC_OUT = OUT / "receptors"
LIG_OUT = OUT / "ligands"
CONF_OUT = OUT / "conf"
for directory in (REC_OUT, LIG_OUT, CONF_OUT):
    directory.mkdir(parents=True, exist_ok=True)

# Files are discovered from the input directories. Only docking parameters are fixed.
PADDING_A = float(os.environ.get("VINA_BOX_PADDING_A", "12"))
EXHAUSTIVENESS = int(os.environ.get("VINA_EXHAUSTIVENESS", "1024"))
NUM_MODES = int(os.environ.get("VINA_NUM_MODES", "40"))
ENERGY_RANGE = float(os.environ.get("VINA_ENERGY_RANGE", "8"))
SEED = int(os.environ.get("MD_SEED", "42"))

def correct_rebuilt_terminal_oxygen(
    fixed_lines: list[str], original_lines: list[str], target: str
) -> None:
    """Reposition a clashing modeled OXT in the local carboxylate plane."""
    residue_slice = slice(17, 27)
    original_oxt = {
        line[residue_slice] for line in original_lines if line[12:16].strip() == "OXT"
    }
    residues: dict[str, dict[str, int]] = {}
    for i, line in enumerate(fixed_lines):
        if pdb_record(line) == "ATOM":
            residues.setdefault(line[residue_slice], {})[line[12:16].strip()] = i

    for residue, atoms in residues.items():
        if residue in original_oxt or not {"OXT", "C", "CA", "O"}.issubset(atoms):
            continue
        xyz = {
            name: np.array([float(fixed_lines[i][j:j + 8]) for j in (30, 38, 46)])
            for name, i in atoms.items()
        }
        oxt = xyz["OXT"]
        # OXT is bonded to C. Other heavy atoms this close can be mistaken for
        # bonds by Meeko, which reconstructs residue connectivity from geometry.
        if all(
            np.linalg.norm(oxt - position) >= 1.90
            for name, position in xyz.items()
            if name not in {"C", "OXT"} and fixed_lines[atoms[name]][76:78].strip() not in {"H", "D"}
        ):
            continue
        carbon = xyz["C"]
        axis = xyz["CA"] - carbon
        axis_length = np.linalg.norm(axis)
        if axis_length < 1e-6:
            raise RuntimeError(f"{target}: invalid CA/C coordinates for {residue.strip()}")
        axis /= axis_length
        carbonyl = xyz["O"] - carbon
        perpendicular = carbonyl - np.dot(carbonyl, axis) * axis
        perpendicular_length = np.linalg.norm(perpendicular)
        if perpendicular_length < 1e-6:
            raise RuntimeError(f"{target}: degenerate C-terminal plane for {residue.strip()}")
        perpendicular /= perpendicular_length
        # Put the second oxygen opposite the existing O across the CA-C axis.
        angle = math.radians(117.0)
        position = carbon + 1.25 * (math.cos(angle) * axis - math.sin(angle) * perpendicular)
        i = atoms["OXT"]
        line = fixed_lines[i]
        fixed_lines[i] = line[:30] + "".join(f"{v:8.3f}" for v in position) + line[54:]
        print(f"[repair] {target}: repositioned rebuilt OXT in {residue.strip()}", flush=True)


def repair_protein_atoms(protein_lines: list[str], retained_lines: list[str], dst: Path, target: str, seed: int) -> None:
    """Use PDBFixer to add missing atoms; never build unresolved whole residues."""
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile

    raw_protein = dst.with_name(dst.stem + "_protein_only.pdb")
    fixed_protein = dst.with_name(dst.stem + "_fixed_protein.pdb")
    raw_protein.write_text("\n".join(protein_lines + ["TER", "END"]) + "\n")

    fixer = PDBFixer(filename=str(raw_protein))
    fixer.findMissingResidues()
    # Missing loop residues have no experimental coordinates. Do not invent
    # whole loops automatically; only repair atoms in residues that exist.
    missing_residue_count = sum(len(v) for v in fixer.missingResidues.values())
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    missing_atom_count = sum(len(v) for v in fixer.missingAtoms.values())
    missing_terminal_count = sum(len(v) for v in fixer.missingTerminals.values())
    print(
        f"[repair] {target}: unresolved whole-residue gaps detected={missing_residue_count}; "
        f"missing atoms to rebuild={missing_atom_count + missing_terminal_count}",
        flush=True,
    )
    fixer.addMissingAtoms(seed=seed)
    with fixed_protein.open("w") as handle:
        PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)

    fixed_lines = [
        line for line in fixed_protein.read_text(errors="replace").splitlines()
        if pdb_record(line) in ("ATOM", "TER")
    ]
    correct_rebuilt_terminal_oxygen(fixed_lines, protein_lines, target)
    # Reattach selected nonstandard atoms with their deposited coordinates.
    out_lines = fixed_lines
    if retained_lines:
        if out_lines and out_lines[-1] == "TER":
            out_lines = out_lines[:-1]
        out_lines.extend(retained_lines)
        out_lines.append("TER")
    out_lines.append("END")
    dst.write_text("\n".join(out_lines) + "\n")

    raw_protein.unlink(missing_ok=True)
    fixed_protein.unlink(missing_ok=True)


def prepare_receptor(target: str, pdb: Path, protein_lines: list[str], retained_lines: list[str],
                     catalog: dict, components: list[dict]) -> tuple[Path, int]:
    dst = REC_OUT / f"{target}.pdbqt"
    receptor_opts = ["--write_pdbqt", str(dst)]
    names = {residue_key(line)[0] for line in retained_lines}
    files = sorted({catalog[name] for name in names if name in catalog})
    for path in files:
        receptor_opts.extend(["--add_templates", str(path)])
    axial_sites = [(row["chain"].replace("_", ""), row["residue"]) for row in components
                   if row["action"] == "p450_axial_cys"]
    if axial_sites:
        receptor_opts.extend(["--set_template", ",".join(f"{chain}:{number}=CYX-" for chain, number in axial_sites)])
    heavy_atoms = {(residue_key(line), line[12:16].strip()) for line in retained_lines
                   if line[76:78].strip().upper() not in {"H", "D"}}
    heavy_atoms.update((("CYS", chain, number), "SG") for chain, number in axial_sites)
    receptor_log = REC_OUT / f"{target}.meeko.log"
    repair_protein_atoms(protein_lines, retained_lines, pdb, target, SEED)
    with receptor_log.open("w") as log:
        for parser in ("-i", "--read_pdb"):
            cmd = [sys.executable, str(Path(__file__).with_name("meeko_receptor_offline.py")),
                   parser, str(pdb), *receptor_opts]
            dst.unlink(missing_ok=True)
            output = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace")
            log.write(f"PDBFixer seed: {SEED}; Meeko PDB reader: {parser}; exit: {output.returncode}\n")
            log.write(output.stdout)
            log.flush()
            if output.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
                prepared_atoms = {(residue_key(line), line[12:16].strip())
                                  for line in dst.read_text().splitlines()
                                  if pdb_record(line) in {"ATOM", "HETATM"}}
                if missing := heavy_atoms - prepared_atoms:
                    dst.unlink()
                    detail = ", ".join(f"{residue_id(key)}:{atom}" for key, atom in sorted(missing))
                    raise RuntimeError(f"Meeko PDBQT lost retained heavy atoms: {detail}. See {receptor_log}")
                return dst, SEED
    dst.unlink(missing_ok=True)
    raise RuntimeError(f"Meeko could not prepare receptor {target}. See {receptor_log}")


def ligand_to_sdf(src: Path, dst: Path) -> None:
    mols = [m for m in Chem.SDMolSupplier(str(src), removeHs=False, sanitize=True) if m is not None]
    if len(mols) != 1:
        raise RuntimeError(f"Expected one valid molecule in {src}; found {len(mols)}")
    mol = mols[0]
    fragments = Chem.GetMolFrags(mol)
    if len(fragments) != 1:
        raise RuntimeError(f"{src} contains {len(fragments)} disconnected fragments/salts; inspect before docking")
    has_3d = mol.GetNumConformers() and mol.GetConformer().Is3D()
    mol = Chem.AddHs(mol, addCoords=bool(has_3d))
    if not has_3d:
        mol.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = SEED
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise RuntimeError(f"RDKit could not generate 3D coordinates for {src}")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
    elif AllChem.UFFHasAllMoleculeParams(mol):
        AllChem.UFFOptimizeMolecule(mol, maxIters=1000)
    writer = Chem.SDWriter(str(dst))
    writer.write(mol)
    writer.close()


# Automatically process every top-level PDB and SDF in the user's input folders.
pdb_files = sorted(p for p in PROT.iterdir() if p.is_file() and p.suffix.lower() == ".pdb")
if target_filter := os.environ.get("VINA_TARGET"):
    pdb_files = [p for p in pdb_files if p.stem == target_filter]
sdf_files = sorted(p for p in LIGDIR.iterdir() if p.is_file() and p.suffix.lower() == ".sdf")
if not pdb_files:
    raise FileNotFoundError(f"No .pdb receptor files found in {PROT}")
if not sdf_files:
    raise FileNotFoundError(f"No .sdf ligand files found in {LIGDIR}")
print(f"[inputs] found {len(pdb_files)} PDB receptor(s), {len(sdf_files)} SDF ligand(s)", flush=True)

failures: list[tuple[str, str, str]] = []


def record_failure(kind, key, exc):
    failures.append((kind, key, str(exc)))
    print(f"[failed:{kind}] {key}: {exc}", flush=True)


policy = read_policy(Path(os.environ["MD_COMPONENT_POLICY"]))
catalog = template_catalog(Path(os.environ["MD_VINA_TEMPLATE_DIR"]))
params_dir = Path(os.environ["MD_LOCAL_PARAMS_DIR"])
legacy_dir = Path(os.environ["MD_LEGACY_HEME_DIR"])
inventory = []
receptor_pdbs: dict[str, Path] = {}
receptor_pdbqts: dict[str, Path] = {}
chain_report: list[list[str]] = [["target", "source_file", "chain", "protein_residues",
                                  "selection_method", "heme_kept", "repair_seed"]]
for src in pdb_files:
    target = src.stem
    try:
        chain, residue_count, method = discover_protein_chain(src)
        rules = receptor_policy(src, policy)
        if "chain" in rules:
            chain = rules["chain"].replace("_", "")
            method = "project policy"
        protein_lines, retained_lines, components = model_receptor(src, chain, rules, catalog)
        names = {residue_key(line)[0] for line in retained_lines}
        recipe = md_recipe_for(target, params_dir, legacy_dir, names)
        if recipe:
            for component in components:
                if component["action"] in {"keep", "p450_axial_cys"}:
                    component["md_recipe"] = str(recipe)
        inventory.extend(components)
        unknown = [f"{r['component']}:{r['chain']}:{r['residue']}" for r in components if r["action"] == "review"]
        if unknown:
            raise ValueError(f"Unreviewed receptor components: {', '.join(unknown)}. See receptor_components.csv")
        residue_count = len({residue_key(line) for line in protein_lines})
        rpdb = REC_OUT / f"{target}_chain{chain or 'blank'}_repaired.pdb"
        receptor_pdbqts[target], seed = prepare_receptor(target, rpdb, protein_lines, retained_lines, catalog, components)
        receptor_pdbs[target] = rpdb
        chain_report.append([target, src.name, chain or "blank", str(residue_count),
                             method, str(any(residue_key(line)[0] == "HEM" for line in retained_lines)), str(seed)])
        print(f"[receptor] {src.name} -> chain {chain or 'blank'} ({method})", flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        record_failure('receptor', target, exc)

with (OUT / "receptor_components.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, INVENTORY_FIELDS)
    writer.writeheader()
    writer.writerows(inventory)

with (OUT / "receptor_sources.csv").open("w", newline="") as handle:
    csv.writer(handle).writerows(chain_report)

# RDKit prepares every discovered input SDF with 3D coordinates and explicit hydrogens.
ligand_sdfs: dict[str, Path] = {}
for src in sdf_files:
    name = src.stem
    dst = LIG_OUT / f"{name}_prepared.sdf"
    try:
        ligand_to_sdf(src, dst)
        ligand_sdfs[name] = dst
        print(f"[ligand] {src.name}", flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        record_failure('ligand', name, exc)

ligand_pdbqts: dict[str, Path] = {}
for name, sdf in ligand_sdfs.items():
    dst = LIG_OUT / f"{name}.pdbqt"
    try:
        subprocess.run(["mk_prepare_ligand.py", "-i", str(sdf), "-o", str(dst)], check=True)
        if not dst.is_file() or dst.stat().st_size == 0:
            raise RuntimeError(f"Meeko did not produce ligand PDBQT: {dst}")
        ligand_pdbqts[name] = dst
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        record_failure('ligand', name, exc)

# Use PyMOL get_extent on repaired receptor heavy atoms for whole-protein blind boxes.
import pymol
pymol.finish_launching(["pymol", "-cq"])
from pymol import cmd

boxes: dict[str, tuple[list[float], list[float]]] = {}
for target in list(receptor_pdbqts):
    pdb = receptor_pdbs[target]
    try:
        cmd.reinitialize()
        cmd.load(str(pdb), "receptor")
        extent = cmd.get_extent("receptor and not elem H")
        if not extent or len(extent) != 2:
            raise RuntimeError(f"PyMOL failed to calculate receptor bounds for {target}")
        lo, hi = extent
        mins = [float(x) - PADDING_A for x in lo]
        maxs = [float(x) + PADDING_A for x in hi]
        center = [(a + b) / 2 for a, b in zip(mins, maxs)]
        size = [b - a for a, b in zip(mins, maxs)]
        boxes[target] = (center, size)
        print(f"[box] {target}: center={center}; size={size} A", flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        record_failure('box', target, exc)

manifest = [["pair", "target", "ligand", "receptor_pdbqt", "ligand_pdbqt", "conf", "center_x", "center_y", "center_z", "size_x", "size_y", "size_z"]]
for target, receptor in receptor_pdbqts.items():
    if target not in boxes:
        continue
    center, size = boxes[target]
    for ligand, ligand_pdbqt in ligand_pdbqts.items():
        pair = f"{ligand}__{target}"
        conf = CONF_OUT / f"{pair}.conf"
        result_dir = OUT / "docking_results" / pair
        result_dir.mkdir(parents=True, exist_ok=True)
        result_pdbqt = result_dir / f"{pair}.pdbqt"
        lines = [
            f"receptor = {receptor}", f"ligand = {ligand_pdbqt}",
            f"center_x = {center[0]:.3f}", f"center_y = {center[1]:.3f}", f"center_z = {center[2]:.3f}",
            f"size_x = {size[0]:.3f}", f"size_y = {size[1]:.3f}", f"size_z = {size[2]:.3f}",
            f"exhaustiveness = {EXHAUSTIVENESS}", f"num_modes = {NUM_MODES}", f"energy_range = {ENERGY_RANGE}",
            f"out = {result_pdbqt}",
        ]
        conf.write_text("\n".join(lines) + "\n")
        manifest.append([pair, target, ligand, str(receptor), str(ligand_pdbqt), str(conf), *(f"{x:.3f}" for x in center), *(f"{x:.3f}" for x in size)])

with (OUT / "vina_manifest.csv").open("w", newline="") as handle:
    csv.writer(handle).writerows(manifest)
(OUT / "README.txt").write_text(
    "Inputs were discovered automatically from data/protein/*.pdb and data/compouds/*.sdf (or data/compounds/*.sdf).\n"
    "Original files are unchanged. receptor_sources.csv records the selected protein chain and selection method.\n"
    "PDBFixer adds missing atoms to existing residues only; unresolved whole residues are not inserted.\n"
    "Retained and omitted components are listed in receptor_components.csv.\n"
    "conf/ contains one whole-protein blind-docking config for each discovered receptor-ligand pair.\n"
    "The workflow executes Vina for all generated configs after preparation.\n"
    "See vina_docking_summary.csv and docking_logs/ for per-pair status and results.\n"
    "Some FOXO1 crystal structures contain only a DNA-binding domain, not full-length FOXO1.\n"
)
with (OUT / "preparation_failures.csv").open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["kind", "identifier", "error"])
    writer.writerows(failures)
pair_count = len(manifest) - 1
print(f"\nPrepared {len(receptor_pdbqts)} receptor(s), {len(ligand_pdbqts)} ligand(s), {pair_count} pair configs in {OUT}", flush=True)

raise SystemExit(int(bool(failures)))
