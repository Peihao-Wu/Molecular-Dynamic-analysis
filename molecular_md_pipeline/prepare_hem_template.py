#!/usr/bin/env python3
"""Build an offline Meeko template for the HEM cofactor.

The current RCSB HEM CCD CIF includes oxygen-bound hydrogens alongside
negative carboxylate charges. RDKit rejects that inconsistent representation.
This script removes only H atoms explicitly bonded to O (and their bond rows)
from a local copy of the CIF before asking Meeko to build the template.
Build from a local CIF; Slurm workers consume the resulting JSON.
"""
from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

from meeko.chemtempgen import ChemicalComponent, export_chem_templates_to_json


def cif_loops(lines: list[str]):
    """Yield (header, row line indexes, row token arrays) for simple CCD loops.

    RCSB CCD atom/bond loops use one row per physical line. Fail loudly if this
    format changes instead of silently producing a malformed template.
    """
    i = 0
    while i < len(lines):
        if lines[i].strip().lower() != "loop_":
            i += 1
            continue
        i += 1
        headers: list[str] = []
        while i < len(lines) and lines[i].lstrip().startswith("_"):
            headers.append(lines[i].strip().split()[0])
            i += 1
        if not headers:
            continue
        row_indexes: list[int] = []
        rows: list[list[str]] = []
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped or stripped.startswith("#"):
                i += 1
                continue
            lower = stripped.lower()
            if lower == "loop_" or lower.startswith(("data_", "save_", "stop_")) or stripped.startswith("_"):
                break
            tokens = shlex.split(lines[i], comments=True, posix=True)
            if tokens:
                if len(tokens) != len(headers):
                    raise ValueError(
                        f"Unsupported multi-line/non-tabular CIF loop row at line {i + 1}: "
                        f"expected {len(headers)} fields, got {len(tokens)}"
                    )
                row_indexes.append(i)
                rows.append(tokens)
            i += 1
        yield headers, row_indexes, rows


def sanitize_hem_cif(source: Path, destination: Path) -> tuple[set[str], int]:
    lines = source.read_text(errors="replace").splitlines(keepends=True)
    atom_loop = None
    bond_loop = None
    for headers, indexes, rows in cif_loops(lines):
        if "_chem_comp_atom.atom_id" in headers and "_chem_comp_atom.type_symbol" in headers:
            atom_loop = (headers, indexes, rows)
        if "_chem_comp_bond.atom_id_1" in headers and "_chem_comp_bond.atom_id_2" in headers:
            bond_loop = (headers, indexes, rows)
    if atom_loop is None or bond_loop is None:
        raise ValueError("HEM CIF does not contain the expected _chem_comp_atom and _chem_comp_bond loops")

    atom_headers, atom_indexes, atom_rows = atom_loop
    bond_headers, bond_indexes, bond_rows = bond_loop
    atom_id_col = atom_headers.index("_chem_comp_atom.atom_id")
    element_col = atom_headers.index("_chem_comp_atom.type_symbol")
    atoms = {row[atom_id_col]: row[element_col].upper() for row in atom_rows}

    bond_a = bond_headers.index("_chem_comp_bond.atom_id_1")
    bond_b = bond_headers.index("_chem_comp_bond.atom_id_2")
    oxygen_bound_h = set()
    for row in bond_rows:
        a, b = row[bond_a], row[bond_b]
        if atoms.get(a) == "H" and atoms.get(b) == "O":
            oxygen_bound_h.add(a)
        elif atoms.get(b) == "H" and atoms.get(a) == "O":
            oxygen_bound_h.add(b)
    if not oxygen_bound_h:
        raise ValueError("No H–O bonds found in HEM CIF; refusing to apply an unverified edit")

    remove_indexes = {
        atom_indexes[i] for i, row in enumerate(atom_rows) if row[atom_id_col] in oxygen_bound_h
    }
    remove_indexes.update(
        bond_indexes[i]
        for i, row in enumerate(bond_rows)
        if row[bond_a] in oxygen_bound_h or row[bond_b] in oxygen_bound_h
    )
    sanitized = [line for i, line in enumerate(lines) if i not in remove_indexes]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(sanitized))
    return oxygen_bound_h, len(remove_indexes)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: prepare_hem_template.py OUTPUT_JSON")
    out = Path(sys.argv[1]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sanitized_cif = out.parent / "HEM_CCD_oxygen_deprotonated.cif"
    if sanitized_cif.is_file() and sanitized_cif.stat().st_size > 0:
        print(f"Using cached sanitized HEM CIF: {sanitized_cif}")
    else:
        configured_cif = os.environ.get("HEM_CIF_PATH", "").strip()
        if configured_cif:
            cif_local = Path(configured_cif).expanduser().resolve()
            if not cif_local.is_file() or cif_local.stat().st_size == 0:
                raise FileNotFoundError(f"HEM_CIF_PATH does not point to a non-empty CIF file: {cif_local}")
            print(f"Using user-provided HEM CIF: {cif_local}")
        else:
            raise FileNotFoundError("Set HEM_CIF_PATH to a local HEM CIF")
        h_atoms, removed_rows = sanitize_hem_cif(cif_local, sanitized_cif)
        print(f"Removed {len(h_atoms)} oxygen-bound H atom(s) and {removed_rows - len(h_atoms)} linked bond row(s) from the local HEM CCD copy.")
    component = ChemicalComponent.from_cif(str(sanitized_cif), "HEM")
    export_chem_templates_to_json([component], json_fname=str(out))
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"Meeko did not write a non-empty template JSON: {out}")
    print(f"Sanitized CIF: {sanitized_cif}")
    print(f"Created offline HEM template: {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Could not build the HEM template. The script sanitizes the RCSB HEM CCD "
            "by removing oxygen-bound hydrogen atoms before RDKit parsing. The script "
            "reuses an existing sanitized CIF; if none exists, set HEM_CIF_PATH "
            "to a local HEM CIF. Original error: " + repr(exc)
        )
