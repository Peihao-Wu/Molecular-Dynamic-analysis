"""Inspect deposited PDB records and apply explicit receptor-component decisions."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

PROTEIN_NAMES = set(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
    "HID HIE HIP CYX ASH GLH LYN".split()
)
WATERS = {"HOH", "WAT", "DOD"}
SELECTOR = re.compile(r"[A-Z0-9]{1,3}(?::(?:[A-Za-z0-9]|_):-?\d+[A-Za-z]?)?")
ACTIONS = ("keep", "remove", "replace_cso_with_cys", "p450_axial_cys")
INVENTORY_FIELDS = ("target", "chain", "residue", "component", "atoms", "linked_atoms",
                    "action", "reason", "docking_template", "md_recipe")


def read_policy(path: Path):
    if not path.is_file():
        raise ValueError(f"Missing receptor component policy: {path}")
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or set(doc) != {"receptors"} or not isinstance(doc["receptors"], dict):
        raise ValueError(f"{path}: expected a receptors object")
    receptors = doc["receptors"]
    used_pdb_ids = set()
    used_names = set(receptors)
    for target, entry in receptors.items():
        if not isinstance(entry, dict) or set(entry) - {*ACTIONS, "chain", "pdb_id", "aliases"}:
            raise ValueError(f"{path}: invalid policy for {target}")
        if "pdb_id" in entry:
            pdb_id = entry["pdb_id"]
            if not isinstance(pdb_id, str) or not re.fullmatch(r"[0-9][A-Z0-9]{3}", pdb_id) or pdb_id in used_pdb_ids:
                raise ValueError(f"{path}: invalid or repeated PDB ID for {target}")
            used_pdb_ids.add(pdb_id)
        aliases = entry.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError(f"{path}: aliases must be a list for {target}")
        for alias in aliases:
            if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", alias) or alias in used_names:
                raise ValueError(f"{path}: invalid or repeated alias for {target}")
            used_names.add(alias)
        if "chain" in entry and (not isinstance(entry["chain"], str)
                                 or not re.fullmatch(r"[A-Za-z0-9_]", entry["chain"])):
            raise ValueError(f"{path}: chain must be a PDB chain ID or _ for blank")
        for action in ACTIONS:
            rules = entry.get(action, {})
            if not isinstance(rules, dict) or any(
                not SELECTOR.fullmatch(key) or not isinstance(reason, str) or not reason.strip()
                or (action == "replace_cso_with_cys" and not key.startswith("CSO:"))
                or (action == "p450_axial_cys" and not key.startswith(("CYS:", "CYP:")))
                for key, reason in rules.items()
            ):
                raise ValueError(f"{path}: invalid {target} {action} rule")
    return receptors


def pdb_identity(src: Path):
    with src.open(errors="replace") as handle:
        first = handle.readline()
    pdb_id = first[62:66].strip().upper() if first.startswith("HEADER") else ""
    return pdb_id if re.fullmatch(r"[0-9][A-Z0-9]{3}", pdb_id) else ""


def receptor_policy(src: Path, policies):
    """Use explicit names or a known PDB HEADER ID, then aliases for headerless inputs."""
    pdb_id = pdb_identity(src)
    if src.stem in policies:
        entry = policies[src.stem]
        if pdb_id and entry.get("pdb_id", pdb_id) != pdb_id:
            raise ValueError(f"{src.name}: HEADER ID {pdb_id} disagrees with the configured PDB ID")
        return entry
    if pdb_id:
        return next((entry for entry in policies.values() if entry.get("pdb_id") == pdb_id), {})
    return next((entry for entry in policies.values() if src.stem in entry.get("aliases", [])), {})


def residue_key(line, offset=0):
    return line[17 + offset:20 + offset].strip(), line[21 + offset:22 + offset].strip(), line[22 + offset:27 + offset].strip()


def residue_id(key):
    name, chain, number = key
    return f"{name}:{chain or '_'}:{number}"


def component_residues(src: Path):
    """Read the first PDB model plus LINK records and choose blank/A alternate atoms."""
    atoms = {}
    protein_keys = set()
    links = defaultdict(list)
    for line in src.read_text(errors="replace").splitlines():
        record = line[:6].strip()
        if record == "ENDMDL":
            break
        if record == "LINK":
            first, second = residue_key(line), residue_key(line, 30)
            first_atom, second_atom = line[12:16].strip(), line[42:46].strip()
            links[first].append(f"{first_atom}–{residue_id(second)}:{second_atom}")
            links[second].append(f"{second_atom}–{residue_id(first)}:{first_atom}")
        if record in {"ATOM", "HETATM"}:
            key = residue_key(line)
            if record == "ATOM" and key[0] in PROTEIN_NAMES:
                protein_keys.add(key)
            by_name = atoms.setdefault(key, {})
            if line[16:17] not in (" ", "A"):
                continue
            atom_name = line[12:16]
            if atom_name not in by_name or line[16:17] == " ":
                by_name[atom_name] = line
    return {key: [line[:16] + " " + line[17:] for line in group.values()]
            for key, group in atoms.items()}, links, protein_keys


def decision(key, policy, selected_chain, links):
    specific = residue_id(key)
    for selector in (specific, key[0]):
        if selector == key[0] and key[1] != selected_chain:
            break
        matches = [(action, policy[action][selector]) for action in ACTIONS
                   if selector in policy.get(action, {})]
        if len(matches) > 1:
            raise ValueError(f"Conflicting rules for {specific}")
        if matches:
            return matches[0]
    if key[0] in WATERS:
        return "remove", "Crystal water omitted by default. Add bulk solvent during MD preparation."
    if key[1] != selected_chain:
        if any(f":{selected_chain or '_'}:" in info for info in links.get(key, ())):
            return "review", "Linked to the selected chain. Specify a residue-level keep or remove rule."
        return "outside_chain", "Outside the selected chain. Use a residue-level rule to include it."
    return "review", "Specify keep or remove in receptor_components.json."


def axial_cys_heavy_atoms(key, atoms, policy, chain, links):
    expected = {"N": "N", "CA": "C", "C": "C", "O": "O", "CB": "C", "SG": "S"}
    heavy = {line[12:16].strip(): line for line in atoms[key]
             if line[76:78].strip().upper() not in {"H", "D"}}
    if {name: line[76:78].strip().upper() for name, line in heavy.items()} != expected:
        raise ValueError(f"{residue_id(key)} does not have the expected axial cysteine heavy atoms")
    fe_lines = [line for other, lines in atoms.items() if other[:2] == ("HEM", chain)
                and decision(other, policy, chain, links)[0] == "keep"
                for line in lines if line[12:16].strip().upper() == "FE" and line[76:78].strip().upper() == "FE"]
    sg = [float(heavy["SG"][i:i+8]) for i in (30, 38, 46)]
    if len(fe_lines) != 1:
        raise ValueError(f"{residue_id(key)} requires one retained HEM Fe on chain {chain or '_'}")
    fe = [float(fe_lines[0][i:i+8]) for i in (30, 38, 46)]
    distance = math.dist(sg, fe)
    if not 2.0 <= distance <= 3.0:
        raise ValueError(f"{residue_id(key)} SG–Fe distance {distance:.2f} Å is outside the expected coordination range")
    return heavy.values(), distance


def model_receptor(src, chain, policy, template_names):
    atoms, links, protein_keys = component_residues(src)
    protein, retained, inventory = [], [], []
    nonstandard = atoms.keys() - protein_keys
    # Removed groups may already be absent in a cleaned input. A selected CSO
    # position may likewise already have been converted to standard CYS.
    expected = set(policy.get("keep", ()))
    cys_sites = {residue_id(key)[3:] for key in protein_keys if key[0] == "CYS"}
    expected.update(key for key in policy.get("replace_cso_with_cys", ()) if key[3:] not in cys_sites)
    absent = expected - {key[0] for key in nonstandard} - {residue_id(key) for key in nonstandard}
    if absent:
        raise ValueError(f"{src.stem}: rules refer to missing nonstandard components: {', '.join(sorted(absent))}")
    for key, lines in atoms.items():
        name, atom_chain, number = key
        axial = atom_chain == chain and residue_id(key) in policy.get("p450_axial_cys", {})
        if key in protein_keys and not axial:
            if atom_chain == chain:
                if not lines:
                    raise ValueError(f"{src.stem}: {residue_id(key)} has no blank/A coordinates")
                protein.extend(lines)
            continue
        action, reason = decision(key, policy, chain, links)
        if action == "p450_axial_cys" and not axial:
            action, reason = "outside_chain", "Axial cysteine belongs to another chain."
        if action == "keep":
            if not lines:
                raise ValueError(f"{src.stem}: retained {residue_id(key)} has no blank/A coordinates")
            retained.extend(lines)
        elif action == "replace_cso_with_cys":
            if atom_chain != chain:
                raise ValueError(f"{src.stem}: CSO replacement must be on the selected protein chain")
            names = {"N", "CA", "C", "O", "OXT", "CB", "SG"}
            if not {"N", "CA", "C", "O", "CB", "SG"} <= {line[12:16].strip() for line in lines}:
                raise ValueError(f"{src.stem}: incomplete CSO backbone or side chain at {number}")
            protein.extend("ATOM  " + line[6:17] + "CYS" + line[20:]
                           for line in lines if line[12:16].strip() in names)
        elif action == "p450_axial_cys":
            heavy, distance = axial_cys_heavy_atoms(key, atoms, policy, chain, links)
            protein.extend("ATOM  " + line[6:17] + "CYS" + line[20:] for line in heavy)
            reason = f"{reason} SG–Fe distance {distance:.2f} Å."
        if name not in WATERS or action == "keep":
            template = template_names.get(name, "check Meeko built-in") if action == "keep" else ""
            if action == "p450_axial_cys":
                template = "Meeko built-in CYX-"
            inventory.append(dict(target=src.stem, chain=atom_chain or "_", residue=number,
                                  component=name, atoms=len(lines), linked_atoms="; ".join(links[key]),
                                  action=action, reason=reason,
                                  docking_template=template,
                                  md_recipe="missing" if action in {"keep", "p450_axial_cys"} else ""))
    if not protein:
        raise ValueError(f"{src.stem}: no supported protein residues on chain {chain or '_'}")
    return protein, retained, inventory


def template_catalog(directory: Path):
    """Index Meeko JSON files by residue and alias names."""
    catalog = {}
    for path in sorted(directory.glob("*.json")):
        doc = json.loads(path.read_text())
        names = set(doc.get("residue_templates", {})) | set(doc.get("ambiguous", {}))
        for name in names:
            if name in catalog:
                raise ValueError(f"Docking template {name} occurs in {catalog[name]} and {path}")
            catalog[name] = path
    return catalog


def md_recipe_for(target: str, params_dir: Path, legacy_dir: Path, component_names: set[str]):
    recipe = params_dir / target / "receptor.leap"
    if recipe.is_file():
        return recipe
    legacy = legacy_dir / target / "receptor.leap"
    return legacy if "HEM" in component_names and legacy.is_file() else None


TARGET_ALIASES = {
    "CAR": ("NR1I3", "CONSTITUTIVE ANDROSTANE RECEPTOR"),
    "PPAR": ("PPARG", "NR1C3", "PEROXISOME PROLIFERATOR-ACTIVATED RECEPTOR GAMMA", "PPAR GAMMA"),
    "CYP2E1": ("CYP2E1", "CYP2E", "CYTOCHROME P450 2E1"),
    "FOXO1": ("FOXO1", "FKHR", "FORKHEAD BOX PROTEIN O1"),
}


def pdb_record(line: str) -> str:
    return line[:6].strip()


def discover_protein_chain(src: Path) -> tuple[str, int, str]:
    """Match filename target to PDB COMPND records, then select its best chain."""
    chain_residues: dict[str, set[tuple[str, str, str]]] = {}
    chain_atoms: dict[str, int] = {}
    chain_hetero: dict[str, int] = {}
    lines = src.read_text(errors="replace").splitlines()
    for line in lines:
        rec = pdb_record(line)
        chain = line[21:22].strip()
        if rec == "ATOM" and line[17:20].strip() in PROTEIN_NAMES:
            chain_residues.setdefault(chain, set()).add((line[22:26], line[26:27], line[17:20]))
            chain_atoms[chain] = chain_atoms.get(chain, 0) + 1
        elif rec == "HETATM" and line[17:20].strip() not in {"HOH", "WAT", "DOD"}:
            # If equivalent target copies exist, favor the copy with a bound
            # crystallographic ligand/cofactor, while excluding solvent.
            chain_hetero[chain] = chain_hetero.get(chain, 0) + 1
    if not chain_residues:
        raise RuntimeError(f"No protein ATOM chains found in {src}")

    compnd = " ".join(line[10:].strip() for line in lines if line.startswith("COMPND")).upper()
    target = src.stem.split("_")[0].upper()
    aliases = TARGET_ALIASES.get(target, (target,))
    matched_ids: set[str] = set()
    # COMPND records associate a molecule description with its chain list.
    for block in re.split(r"\bMOL_ID\s*:", compnd, flags=re.IGNORECASE)[1:]:
        molecule = re.search(r"MOLECULE\s*:\s*(.*?);", block, flags=re.IGNORECASE)
        chains = re.search(r"CHAIN\s*:\s*(.*?);", block, flags=re.IGNORECASE)
        if molecule and chains and any(alias in molecule.group(1).upper() for alias in aliases):
            matched_ids.update(x.strip() for x in chains.group(1).split(",") if x.strip())
    candidates = [chain for chain in chain_residues if chain in matched_ids]
    method = "PDB COMPND target match" if candidates else "largest protein chain fallback"
    if not candidates:
        candidates = list(chain_residues)
    # For duplicate copies of the same protein, choose the most complete one;
    # ties follow the order chains appear in the PDB file.
    chain = max(candidates, key=lambda c: (len(chain_residues[c]), chain_atoms.get(c, 0), chain_hetero.get(c, 0)))
    return chain, len(chain_residues[chain]), method
