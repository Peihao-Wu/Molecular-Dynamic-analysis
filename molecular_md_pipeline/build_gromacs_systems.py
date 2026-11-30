#!/usr/bin/env python3
"""Build solvated AMBER systems and minimize them with GROMACS inside Slurm."""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import parmed as pmd

from install_cyp2e1_ic6 import MARKER as IC6_MARKER, verify_install
from receptor_components import PROTEIN_NAMES, component_residues, md_recipe_for, residue_id, residue_key

AMINO_ACIDS = PROTEIN_NAMES
SUMMARY_FIELDS = (
    "pair", "target", "status", "preparation_notes", "water", "na", "cl",
    "total_charge_e", "max_force_kJ_mol_nm", "system_dir", "message",
    "amber_charge_e", "exported_top_charge_e", "ligand_charge_before_e", "ligand_charge_adjustment_e",
    "ligand_amber_charge_e", "ion_seed",
)
LEAP_FORCEFIELD = """source leaprc.protein.ff14SB
source leaprc.gaff2
source leaprc.water.tip3p
"""
EM_MDP = """integrator = steep
nsteps = {steps}
emtol = {tolerance}
emstep = 0.01
nstlist = 10
cutoff-scheme = Verlet
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
rvdw = 1.0
pbc = xyz
constraints = none
DispCorr = EnerPres
"""
CHARGE = re.compile(r"^\s*[+-]?\d+\s*$")
# SQM can report Mulliken charges to three decimal places before BCC correction.
LIGAND_MAX_ADJUSTMENT_PER_ATOM = 5e-4
LIGAND_MAX_TOTAL_ADJUSTMENT = 1e-2
PME_CHARGE_TOLERANCE = 1e-4
WATER_NAMES = {"WAT", "HOH", "SOL"}
ION_CLEARANCE_A = 4.0


class NeedsComponentParameters(Exception):
    """A retained component requires a matched force-field recipe."""


def records(path: Path) -> list[str]:
    return path.read_text().splitlines()


def pdb_atom(line: str) -> bool:
    return line[:6].strip() in {"ATOM", "HETATM"}


def xyz(line: str):
    return np.array([float(line[k:k + 8]) for k in (30, 38, 46)])


def run_tool(command, cwd: Path, log_name: str, *, env=None):
    path = cwd / log_name
    with path.open("w") as log:
        proc = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)
    if proc.returncode:
        tool = "gmx " + command[1] if log_name in {"grompp.log", "mdrun.log"} else Path(command[0]).name
        if log_name in {"grompp.log", "mdrun.log"}:
            summary = gmx_excerpt(path)
            raise RuntimeError(f"{tool} exited {proc.returncode}. {summary} Full log: {path}")
        raise RuntimeError(f"{tool} exited {proc.returncode}. See {path}")
    return path


def gmx_excerpt(path: Path):
    """Keep the actionable part of a GROMACS failure in the summaries."""
    lines = path.read_text(errors="replace").splitlines()
    errors = []
    warnings = []
    for i, line in enumerate(lines):
        label = line.strip().lower()
        if label.startswith(("error ", "fatal error", "error:", "inconsistency in user input")):
            errors.append(i)
        elif label.startswith(("warning ", "warning:")):
            warnings.append(i)
    if not errors and not warnings:
        return " ".join(" ".join(lines[-8:]).split())[-500:]
    sections = []
    for start in dict.fromkeys([*(errors[-1:]), *(errors[:1] if len(errors) > 1 else warnings[:1])]):
        block = [lines[start].strip()]
        for line in lines[start + 1:start + 6]:
            if not line.strip() or line.startswith("---"):
                break
            block.append(line.strip())
        sections.append(" ".join(block)[:240])
    charge_note = next((line.strip() for line in lines if "non-zero total charge" in line.lower()), "")
    if charge_note:
        sections.insert(0, charge_note)
    message = " | ".join(sections)
    return message[:500].rstrip() + ("…" if len(message) > 500 else "")


def prepare_standard_receptor(path: Path, dest: Path) -> tuple[str, str]:
    residues: list[dict[str, str]] = []
    previous = None
    for line in records(path):
        if not pdb_atom(line):
            continue
        key = line[17:27]
        residue_name = line[17:20].strip()
        if residue_name not in AMINO_ACIDS:
            raise ValueError(f"Unsupported receptor residue {key.strip()}")
        if key != previous:
            residues.append({})
            previous = key
        atom_name = line[12:16].strip()
        if atom_name in residues[-1]:
            raise ValueError(f"Duplicate atom {atom_name} in {key.strip()}")
        residues[-1][atom_name] = line
    if not residues:
        raise ValueError("No receptor residues")
    segments = {0}
    breaks = []
    for i, curr in enumerate(residues):
        if not {"N", "CA", "C", "O"}.issubset(curr):
            raise ValueError(f"Missing backbone atom(s) in residue {i + 1}")
        if i:
            prev_c, curr_n = residues[i - 1]["C"], curr["N"]
            if prev_c[21:22] != curr_n[21:22] or np.linalg.norm(xyz(prev_c) - xyz(curr_n)) > 2.0:
                segments.add(i)
                breaks.append(f"{prev_c[21:27].strip()}->{curr_n[21:27].strip()}")
    sulfurs = [(i, res["SG"]) for i, res in enumerate(residues) if "SG" in res]
    disulfides = []
    paired = set()
    for k, (i, si) in enumerate(sulfurs):
        for j, sj in sulfurs[k + 1:]:
            if 1.8 <= np.linalg.norm(xyz(si) - xyz(sj)) <= 2.3:
                if i in paired or j in paired:
                    raise ValueError("Ambiguous disulfide partners in receptor")
                paired.update((i, j))
                disulfides.append(f"bond REC.{i + 1}.SG REC.{j + 1}.SG")
    lines = []
    for i, res in enumerate(residues):
        if i in segments and i:
            lines.append("TER")
        for name, line in res.items():
            if line[76:78].strip().upper() in {"H", "D"}:
                continue
            if i in paired:
                line = line[:17] + "CYX" + line[20:]
            if name == "OXT" and i + 1 < len(residues) and i + 1 not in segments:
                raise ValueError(f"OXT in an internal residue {i + 1}")
            lines.append(line)
    dest.write_text("\n".join([*lines, "TER", "END", ""]))
    recipe = "\n".join(["REC = loadPdb receptor_for_leap.pdb", *disulfides])
    notes = f"peptide_breaks={len(breaks)}; disulfides={len(disulfides)}"
    if breaks:
        notes += "; breaks=" + " ".join(breaks)
    return recipe, notes


def mol2_atom_indices(lines):
    start = lines.index("@<TRIPOS>ATOM") + 1
    indices = []
    for i in range(start, len(lines)):
        if lines[i].startswith("@<TRIPOS>"):
            break
        if lines[i].strip():
            indices.append(i)
    if not indices:
        raise ValueError("MOL2 atom section is empty")
    return indices


def write_leap_ligand(lines, atom_indices, formal_charge: int, work: Path, result: dict) -> None:
    spans = [list(re.finditer(r"\S+", lines[i]))[8].span() for i in atom_indices]
    charges = [float(lines[i][start:stop]) for i, (start, stop) in zip(atom_indices, spans)]
    if not all(map(math.isfinite, charges)):
        raise ValueError("Nonfinite charge in ligand_gaff2.mol2")
    total = math.fsum(charges)
    result["ligand_charge_before_e"] = f"{total:.9f}"
    delta = formal_charge - total
    limit = min(LIGAND_MAX_TOTAL_ADJUSTMENT, len(charges) * LIGAND_MAX_ADJUSTMENT_PER_ATOM)
    if abs(delta) > limit + 1e-9:
        raise ValueError(f"AM1-BCC ligand charge is {total:.9f} e, expected {formal_charge:+d} e. "
                         f"Correction exceeds {limit:.6f} e for {len(charges)} atoms. "
                         "See ligand_gaff2.mol2 and antechamber.log")
    adjustment = delta / len(charges)
    for i, (start, stop), q in zip(atom_indices, spans, charges):
        lines[i] = f"{lines[i][:start]}{q + adjustment:.10f}{lines[i][stop:]}"
    (work / "ligand_leap.mol2").write_text("\n".join(lines) + "\n")
    result["ligand_charge_adjustment_e"] = f"{delta:.9f}"


def ligand_parameters(work: Path, charge: int, result: dict) -> None:
    run_tool(["obabel", "-isdf", "ligand_selected.sdf", "-omol2", "-O", "ligand_input.mol2"],
             work, "obabel.log")
    run_tool(["antechamber", "-i", "ligand_input.mol2", "-fi", "mol2",
              "-o", "ligand_gaff2.mol2", "-fo", "mol2", "-at", "gaff2",
              "-c", "bcc", "-nc", str(charge), "-rn", "LIG", "-s", "2"],
             work, "antechamber.log")
    original_lines = records(work / "ligand_input.mol2")
    typed_lines = records(work / "ligand_gaff2.mol2")
    typed_atoms = mol2_atom_indices(typed_lines)
    original = [original_lines[i].split() for i in mol2_atom_indices(original_lines)]
    typed = [typed_lines[i].split() for i in typed_atoms]
    if len(original) != len(typed):
        raise ValueError("Antechamber changed the number of ligand atoms")
    a = np.array([row[2:5] for row in original], dtype=float)
    b = np.array([row[2:5] for row in typed], dtype=float)
    delta = np.linalg.norm(a[:, None] - b[None, :], axis=2)
    mapping = np.argmin(delta, axis=1)
    if len(set(mapping)) != len(a) or np.max(delta.min(axis=1)) > 0.02:
        raise ValueError("Antechamber changed ligand coordinates by more than 0.02 Å or mapping is ambiguous")
    write_leap_ligand(typed_lines, typed_atoms, charge, work, result)
    run_tool(["parmchk2", "-i", "ligand_gaff2.mol2", "-f", "mol2",
              "-s", "gaff2", "-o", "ligand.frcmod"], work, "parmchk2.log")
    if "ATTN" in (work / "ligand.frcmod").read_text().upper():
        raise ValueError("parmchk2 flagged ligand parameters for revision. See ligand.frcmod")


def run_leap(work: Path, name: str, commands: str):
    filename = f"{name}.leap"
    (work / filename).write_text(commands + "\nquit\n")
    log = run_tool(["tleap", "-f", filename], work, f"{name}.log")
    messages = log.read_text(errors="replace")
    counts = re.findall(r"Errors\s*=\s*(\d+)", messages)
    if not counts or any(int(n) for n in counts) or "FATAL" in messages.upper():
        raise RuntimeError(f"LEaP reported errors. See {log.name}")
    return pmd.load_file(str(work / f"{name}.prmtop"), xyz=str(work / f"{name}.rst7"))


def net_charge(system) -> float:
    return math.fsum(atom.charge for atom in system.atoms)


def water_indices(system, solute_count):
    groups = []
    for residue in system.residues:
        if residue.name in WATER_NAMES and residue.atoms[0].idx >= solute_count:
            atoms = sorted(residue.atoms, key=lambda atom: (atom.atomic_number, atom.name))
            if tuple(atom.atomic_number for atom in atoms) != (1, 1, 8):
                raise ValueError("Seeded ion placement requires three-site water")
            groups.append([atom.idx for atom in atoms])
    return np.asarray(groups, dtype=int).reshape(-1, 3)


def seed_ion_coordinates(water, system, solute_count, na, cl, seed):
    """Use LEaP's ion parameters with seeded replacements of whole water molecules."""
    source = np.asarray(water.coordinates)
    coords = np.array(system.coordinates, copy=True)
    box = np.asarray(water.box[:3])
    if system.box is None or not np.allclose(system.box, water.box) or not np.allclose(
        source[:solute_count], coords[:solute_count], atol=1e-4, rtol=0
    ):
        raise ValueError("Solute coordinates or box changed between the two LEaP outputs")
    before, after = (water_indices(s, solute_count) for s in (water, system))
    count = na + cl
    if len(before) - len(after) != count:
        raise ValueError("LEaP solvent counts do not match one water replaced per ion")
    if not (np.isfinite(source).all() and np.isfinite(box).all() and (box > 0).all()):
        raise ValueError("Invalid solvent coordinates or box for seeded ion placement")

    oxygens = source[before[:, 2]]
    occupied = np.empty((solute_count + count, 3))
    occupied[:solute_count] = source[:solute_count]
    selected = []
    for index in np.random.default_rng(seed).permutation(len(before)):
        position = oxygens[index]
        size = solute_count + len(selected)
        delta = occupied[:size] - position
        delta -= box * np.rint(delta / box)
        if (np.sum(delta * delta, axis=1) < ION_CLEARANCE_A**2).any():
            continue
        occupied[size] = position
        selected.append(index)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Could only place {len(selected)}/{count} ions at {ION_CLEARANCE_A:g} Å clearance")

    keep = np.ones(len(before), dtype=bool)
    keep[selected] = False
    coords[after] = source[before[keep]]
    for element, positions in ((11, selected[:na]), (17, selected[na:])):
        indices = [r.atoms[0].idx for r in system.residues
                   if len(r.atoms) == 1 and r.atoms[0].idx >= solute_count
                   and r.atoms[0].atomic_number == element]
        if len(indices) != len(positions):
            raise ValueError("Seeded ion positions and LEaP ion topology do not match")
        coords[indices] = oxygens[positions]
    system.coordinates = coords


def verify_ligand_charge(system, formal_charge: int, result: dict) -> None:
    ligands = [res for res in system.residues if res.name == "LIG"]
    if len(ligands) != 1 or not ligands[0].atoms:
        raise ValueError("Expected exactly one nonempty LIG residue in the AMBER topology")
    actual = math.fsum(atom.charge for atom in ligands[0].atoms)
    result["ligand_amber_charge_e"] = f"{actual:.9f}"
    if not abs(actual - formal_charge) < PME_CHARGE_TOLERANCE:
        raise ValueError(f"LEaP ligand charge is {actual:.9f} e after correction, expected {formal_charge:+d} e. "
                         "See ligand_leap.mol2 and LEaP logs")


def check_fe_s(system) -> None:
    for bond in system.bonds:
        for iron, sulfur in ((bond.atom1, bond.atom2), (bond.atom2, bond.atom1)):
            if (iron.name.upper() == "FE" and iron.atomic_number == 26
                    and sulfur.name.upper() == "SG" and sulfur.atomic_number == 16
                    and iron.residue is not sulfur.residue):
                return
    raise ValueError("No bonded HEM Fe–cysteine SG pair in the AMBER topology")


def prepare_ic6_receptor(work, residues, protein_keys, retained):
    heme_keys = [key for key in retained if key[0] == "HEM" and key[2] == "500"]
    if len(heme_keys) != 1:
        raise ValueError("The 3LC4 IC6 model requires exactly one HEM500")
    heme = heme_keys[0]
    candidates = [key for key in residues if key[0] in {"CYS", "CYP"} and key[1:] == (heme[1], "437")]
    if len(candidates) != 1 or set(retained) - {heme, *candidates}:
        raise ValueError("IC6 requires Cys437 and only HEM500 as a cofactor")
    axial = candidates[0]
    heme_atoms = {line[12:16].strip(): line for line in residues[heme]
                  if line[76:78].strip().upper() not in {"H", "D"}}
    template_rows = (work / "component_params" / "HEM.mol2").read_text().split("@<TRIPOS>ATOM")[1]
    template_names = {line.split()[1] for line in template_rows.split("@<TRIPOS>BOND")[0].splitlines()
                      if line.strip() and not line.split()[1].startswith("H")}
    if heme_atoms.keys() != template_names or heme_atoms["FE"][76:78].strip().upper() != "FE":
        raise ValueError("HEM500 heavy atoms do not match the IC6 template")
    cys_atoms = {line[12:16].strip(): line for line in residues[axial]
                 if line[76:78].strip().upper() not in {"H", "D"}}
    if cys_atoms.keys() != {"N", "CA", "C", "O", "CB", "SG"} or cys_atoms["SG"][76:78].strip().upper() != "S":
        raise ValueError("Cys437 heavy atoms do not match the IC6 template")
    distance = math.dist(xyz(cys_atoms["SG"]), xyz(heme_atoms["FE"]))
    if not 2.0 <= distance <= 3.0:
        raise ValueError(f"Cys437 SG–HEM500 FE distance is {distance:.2f} Å")
    protein = work / "receptor_protein.pdb"
    protein.write_text("\n".join(line for key, group in residues.items()
                                 if key in protein_keys or key == axial for line in group) + "\n")
    pdb = work / "receptor_for_leap.pdb"
    standard_recipe, notes = prepare_standard_receptor(protein, pdb)
    bonds = standard_recipe.splitlines()[1:]
    lines = []
    indices = {}
    for line in [*pdb.read_text().splitlines()[:-1], *heme_atoms.values(), "TER", "END"]:
        if pdb_atom(line):
            key = residue_key(line)
            number = indices.setdefault(key, len(indices) + 1)
            line = line[:22] + f"{number:4d} " + line[27:]
            if key == axial:
                line = line[:17] + "CYP" + line[20:]
        lines.append(line)
    axial_index, heme_index = indices[axial], indices[heme]
    if any(word == f"REC.{axial_index}.SG" for bond in bonds for word in bond.split()):
        raise ValueError("The IC6 axial cysteine cannot also be disulfide-bonded")
    pdb.write_text("\n".join(lines) + "\n")
    return (
        "\n".join(["source component_params/receptor.leap", *bonds,
                   f"bond REC.{axial_index}.SG REC.{heme_index}.FE"]),
        f"3LC4 IC6 (Fe(III), five-coordinate); initial Fe–SG={distance:.3f} Å; {notes}",
    )


def check_ic6_coordination(system):
    irons = [atom for atom in system.atoms if atom.name == "FE" and atom.residue.name == "HEM"]
    if len(irons) != 1:
        raise ValueError("Expected one IC6 HEM Fe in the topology")
    iron = irons[0]
    partners = {(atom.residue.name, atom.name, atom.atomic_number) for atom in iron.bond_partners}
    expected = {("HEM", name, 7) for name in ("NA", "NB", "NC", "ND")} | {("CYP", "SG", 16)}
    if iron.atomic_number != 26 or partners != expected or len(iron.bond_partners) != 5:
        raise ValueError(f"Unexpected IC6 Fe coordination in topology: {sorted(partners)}")
    sulfur, = [atom for atom in iron.bond_partners if atom.name == "SG"]
    if {atom.name for atom in sulfur.bond_partners} != {"FE", "CB"}:
        raise ValueError("IC6 axial sulfur must have bonds to Fe and CB")


def verify_retained_components(system, retained):
    """Check that a custom LEaP recipe kept each deposited nonstandard heavy atom."""
    atoms = [atom for atom in system.atoms if atom.residue.name != "LIG" and atom.atomic_number > 1]
    coords = np.array([[atom.xx, atom.xy, atom.xz] for atom in atoms]).reshape(-1, 3)
    elements = np.array([atom.atomic_number for atom in atoms])
    used = set()
    for key, lines in retained.items():
        for line in lines:
            symbol = line[76:78].strip().upper()
            if symbol in {"H", "D"}:
                continue
            if symbol.capitalize() not in pmd.periodic_table.AtomicNum:
                raise ValueError(f"Missing or invalid PDB element for {residue_id(key)}:{line[12:16].strip()}")
            atomic_number = pmd.periodic_table.AtomicNum[symbol.capitalize()]
            matches = np.flatnonzero((elements == atomic_number) & (np.linalg.norm(coords - xyz(line), axis=1) <= 0.03))
            if len(matches) != 1 or int(matches[0]) in used:
                raise ValueError(f"LEaP did not preserve the element/position of {residue_id(key)}:{line[12:16].strip()} uniquely")
            used.add(int(matches[0]))


def build_pair(row, args):
    pair, target = row["pair"], row["target"]
    result = {field: "" for field in SUMMARY_FIELDS}
    result.update(pair=pair, target=target)
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in {".", ".."} for name in (pair, target)):
        return dict(result, status="failed", message="Invalid pair or target name")
    work = args.out / pair
    result["system_dir"] = str(work)
    try:
        source = args.poses / pair
        receptor = source / "receptor.pdb"
        residues, _, protein_keys = component_residues(receptor)
        retained = {key: lines for key, lines in residues.items() if key not in protein_keys}
        components = {key[0] for key in retained}
        has_heme = "HEM" in components
        recipe = md_recipe_for(target, args.component_params_dir, args.heme_dir, components)
        if components and not recipe:
            expected = args.component_params_dir / target / "receptor.leap"
            raise NeedsComponentParameters(f"Retained {', '.join(sorted(components))}. Expected {expected}")
        work.mkdir()
        shutil.copyfile(receptor, work / "receptor_input.pdb")
        shutil.copyfile(source / "ligand_selected.sdf", work / "ligand_selected.sdf")
        ic6 = recipe is not None and (recipe.parent / IC6_MARKER).is_file()
        if recipe:
            subdir = "hem_params" if recipe.parent.parent == args.heme_dir else "component_params"
            shutil.copytree(recipe.parent, work / subdir)
            if ic6:
                if subdir != "component_params" or target not in {"CYP2E1", "CYP2E1_3LC4"}:
                    raise ValueError("Install the 3LC4 IC6 model with the CYP2E1 IC6 installer")
                verify_install(work / subdir)
                receptor_recipe, result["preparation_notes"] = prepare_ic6_receptor(work, residues, protein_keys, retained)
            else:
                receptor_recipe = f"source {subdir}/receptor.leap"
                result["preparation_notes"] = f"Local receptor recipe: {recipe}"
        else:
            receptor_recipe, result["preparation_notes"] = prepare_standard_receptor(
                receptor, work / "receptor_for_leap.pdb"
            )
        charge = row["ligand_formal_charge"]
        if not CHARGE.fullmatch(charge):
            raise ValueError("Missing integer ligand formal charge in selected_poses.csv")
        ligand_parameters(work, int(charge), result)
        setup = LEAP_FORCEFIELD + receptor_recipe + "\n" + """loadAmberParams ligand.frcmod
LIG = loadMol2 ligand_leap.mol2
SYS = combine { REC LIG }
check SYS
"""
        dry = run_leap(work, "dry", setup + "saveAmberParm SYS dry.prmtop dry.rst7")
        verify_ligand_charge(dry, int(charge), result)
        if retained:
            verify_retained_components(dry, retained)
        if has_heme:
            check_fe_s(dry)
        if ic6:
            check_ic6_coordination(dry)
        solvation = setup + f"solvateBox SYS TIP3PBOX {args.padding:g}\n"
        solv = run_leap(work, "water", solvation + "saveAmberParm SYS water.prmtop water.rst7")
        if solv.box is None or not np.allclose(solv.box[3:], 90.0):
            raise ValueError("Expected an orthogonal water box")
        volume_a3 = math.prod(solv.box[:3])
        salt_pairs = round(0.000602214076 * args.salt * volume_a3)
        charge_float = net_charge(dry)
        charge_int = round(charge_float)
        if abs(charge_float - charge_int) > 0.02:
            raise ValueError(f"Noninteger dry system charge {charge_float:.4f} e")
        na = salt_pairs + max(0, -charge_int)
        cl = salt_pairs + max(0, charge_int)
        ions = " ".join(entry for entry in (f"Na+ {na}" if na else "", f"Cl- {cl}" if cl else "") if entry)
        if ions:
            solvation += f"addIonsRand SYS {ions}\n"
        system = run_leap(work, "solvated", solvation + "saveAmberParm SYS solvated.prmtop solvated.rst7")
        if has_heme:
            check_fe_s(system)
        if ic6:
            check_ic6_coordination(system)
        result["amber_charge_e"] = f"{net_charge(system):.9f}"
        verify_ligand_charge(system, int(charge), result)
        n_na = sum(1 for res in system.residues if len(res.atoms) == 1 and res.atoms[0].atomic_number == 11)
        n_cl = sum(1 for res in system.residues if len(res.atoms) == 1 and res.atoms[0].atomic_number == 17)
        if (n_na, n_cl) != (na, cl):
            raise ValueError(f"Expected {na}/{cl} Na/Cl ions, found {n_na}/{n_cl}")
        if ions:
            seed_ion_coordinates(solv, system, len(dry.atoms), na, cl, args.seed)
            system.save(str(work / "solvated.rst7"), overwrite=True)
            result["ion_seed"] = args.seed
        result.update(na=n_na, cl=n_cl, water=sum(r.name in WATER_NAMES for r in system.residues),
                      total_charge_e=f"{net_charge(system):.9f}")
        top = work / "topol.top"
        system.save(str(top), combine=None)
        system.save(str(work / "solvated.gro"), precision=5, combine=None)
        exported = pmd.gromacs.GromacsTopologyFile(str(top), parametrize=False)
        exported_charge = net_charge(exported)
        result["exported_top_charge_e"] = f"{exported_charge:.9f}"
        if len(exported.atoms) != len(system.atoms):
            raise ValueError("Exported GROMACS topology and AMBER topology have different atom counts")
        if ic6:
            check_ic6_coordination(exported)
        if not (abs(net_charge(system)) < PME_CHARGE_TOLERANCE and abs(exported_charge) < PME_CHARGE_TOLERANCE):
            raise ValueError(f"PME system is not neutral after charge verification. "
                             f"AMBER topology: {result['amber_charge_e']} e. "
                             f"GROMACS topology: {exported_charge:.9f} e. See {top}")
        (work / "em.mdp").write_text(EM_MDP.format(steps=args.em_steps, tolerance=args.em_tolerance))
        run_tool([args.gmx, "grompp", "-f", "em.mdp", "-c", "solvated.gro",
                  "-p", "topol.top", "-o", "em.tpr"], work, "grompp.log")
        run_tool([args.gmx, "mdrun", "-deffnm", "em", "-ntmpi", "1", "-ntomp",
                  str(args.threads), "-nb", "cpu", "-pme", "cpu"], work, "mdrun.log",
                 env=os.environ | {"OMP_NUM_THREADS": str(args.threads)})
        em_log = (work / "em.log").read_text(errors="replace")
        forces = re.findall(r"Maximum force\s*=\s*([+\-\d.eE]+)", em_log)
        force = float(forces[-1]) if forces else math.inf
        result["max_force_kJ_mol_nm"] = f"{force:.5g}" if math.isfinite(force) else ""
        if not (work / "em.gro").is_file() or not force < args.em_tolerance:
            result.update(status="em_review", message=f"EM did not reach Fmax < {args.em_tolerance:g}. See em.log")
            return result
        result["status"] = "em_converged"
    except NeedsComponentParameters as exc:
        result.update(status="awaiting_component_parameters", message=str(exc))
    except Exception as exc:
        result.update(status="failed", message=str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heme-dir", type=Path, required=True)
    parser.add_argument("--component-params-dir", type=Path, default=Path("md_components"))
    parser.add_argument("--gmx", required=True)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--padding", type=float, required=True)
    parser.add_argument("--salt", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Seed for solvent replacement by ions")
    parser.add_argument("--em-steps", type=int, default=50000)
    parser.add_argument("--em-tolerance", type=float, default=1000)
    parser.add_argument("--target", default="", help="Build only this target from the pose table")
    args = parser.parse_args()
    if not (math.isfinite(args.padding) and args.padding >= 10 and math.isfinite(args.salt) and args.salt >= 0):
        parser.error("Use padding >= 10 Å and salt >= 0 M")
    if args.em_steps < 1 or not (math.isfinite(args.em_tolerance) and args.em_tolerance > 0):
        parser.error("EM steps and tolerance must be positive")
    if not 1 <= args.seed <= 2147483647:
        parser.error("--seed must be a positive signed 32-bit integer")
    with (args.poses / "selected_poses.csv").open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"pair", "target", "ligand_formal_charge"}.issubset(reader.fieldnames):
            parser.error("Unexpected selected_poses.csv columns")
        rows = list(reader)
    if args.target:
        rows = [row for row in rows if row["target"] == args.target]
    if not rows or len({r["pair"] for r in rows}) != len(rows):
        parser.error("selected_poses.csv must list distinct pairs")
    args.out.mkdir(parents=True, exist_ok=False)
    summary = args.out / "system_summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        handle.flush()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(build_pair, row, args) for row in rows]
            completed = []
            for future in as_completed(futures):
                result = future.result()
                writer.writerow(result)
                handle.flush()
                completed.append(result)
                print(f"[{result['status']}] {result['pair']} {result['message']}", flush=True)
    n_ok = sum(r["status"] == "em_converged" for r in completed)
    print(f"EM converged: {n_ok}/{len(rows)}. Summary: {summary}", flush=True)
    return int(n_ok != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
