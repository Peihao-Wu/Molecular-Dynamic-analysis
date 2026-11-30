#!/usr/bin/env python3
"""Stage candidate MD inputs and review receptor components on a login node."""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import urlopen

from receptor_components import (
    INVENTORY_FIELDS, discover_protein_chain, md_recipe_for, model_receptor,
    read_policy, receptor_policy, template_catalog,
)

RCSB = "https://files.rcsb.org"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid"
COMPONENT_FIELDS = INVENTORY_FIELDS + ("selected_chain", "chain_source", "ccd_status", "ccd_path")
FILE_FIELDS = ("kind", "name", "status", "path", "source", "detail")


def fetch(url):
    with urlopen(url, timeout=15) as response:
        return response.read()


def install_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            try:
                os.link(temp_path, path)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise ValueError(f"Different content already exists at {path}; choose a new --out")
        finally:
            temp_path.unlink(missing_ok=True)


def pdb_data(data):
    return any(line.startswith(b"ATOM  ") for line in data.splitlines())


def sdf_data(data):
    lines = data.splitlines()
    return (len(lines) >= 5 and lines[3].strip().endswith((b"V2000", b"V3000"))
            and sum(line.strip() == b"$$$$" for line in lines) == 1)


def get_file(out, relative, kind, name, sources, validator, offline, local=None):
    dst = out / relative
    result = dict(kind=kind, name=name, path=str(relative), source="", detail="")
    try:
        if local is not None:
            data = local.read_bytes()
            result.update(status="local", source=str(local))
        elif dst.is_file():
            data = dst.read_bytes()
            result.update(status="cached", source=sources[0][1] if len(sources) == 1 else "")
        elif offline:
            raise ValueError("Offline mode and file is absent from the output cache")
        else:
            status, url = sources[0]
            result["source"] = url
            try:
                data = fetch(url)
            except HTTPError as exc:
                if exc.code != 404 or len(sources) == 1:
                    raise
                status, url = sources[1]
                result["source"] = url
                data = fetch(url)
                result["detail"] = "3D record unavailable; docking preparation can generate a 3D conformer"
            result["status"] = status
        if not validator(data):
            raise ValueError(f"Expected valid {kind} content")
        if result["status"] != "cached":
            install_bytes(dst, data)
    except (OSError, ValueError) as exc:
        result.update(path="", status="failed", detail=str(exc))
    return result


def write_table(path, fields, rows):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            handle.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(prog="prepare_md_inputs.sh", description=__doc__)
    parser.add_argument("--pdb", nargs="+", action="extend", default=[], metavar="ID", help="RCSB PDB IDs")
    parser.add_argument("--local-pdb", nargs="+", action="extend", default=[], type=Path, metavar="FILE",
                        help="Use local PDB files without downloading the structure")
    parser.add_argument("--cid", nargs="+", action="extend", default=[], metavar="CID",
                        help="PubChem IDs of test compounds; try 3D first, then 2D if unavailable")
    parser.add_argument("--chain", help="Inspect one target chain for a single receptor; use _ for blank")
    parser.add_argument("--out", type=Path, default=Path("prepared_md_inputs"), help="Staging and download cache")
    parser.add_argument("--offline", action="store_true", help="Use local or cached files and skip missing CCDs")
    args = parser.parse_args()
    pdb_ids = list(dict.fromkeys(pdb.upper() for pdb in args.pdb))
    if any(not re.fullmatch(r"[0-9][A-Z0-9]{3}", pdb) for pdb in pdb_ids):
        parser.error("--pdb requires four-character PDB IDs available in legacy PDB format")
    if any(not re.fullmatch(r"[1-9][0-9]*", cid) for cid in args.cid):
        parser.error("--cid requires positive PubChem IDs")
    inputs = [(pdb, None) for pdb in pdb_ids]
    for path in args.local_pdb:
        if path.suffix.lower() != ".pdb" or not re.fullmatch(r"[A-Za-z0-9_.-]+", path.stem):
            parser.error("Local inputs must be .pdb files with workflow-compatible names")
        inputs.append((path.stem, path.resolve()))
    if len({name for name, _ in inputs}) != len(inputs):
        parser.error("Receptor filenames must be unique within one run")
    if not inputs and not args.cid:
        parser.error("Specify --pdb, --local-pdb or --cid")
    if args.chain is not None and (len(inputs) != 1 or not re.fullmatch(r"[A-Za-z0-9_]", args.chain)):
        parser.error("--chain requires exactly one receptor and a one-character chain ID or _")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent.parent
    if inputs:
        policies = read_policy(root / "receptor_components.json")
        templates = template_catalog(root / "vina_templates")
    files, inventory = [], []
    for name, local in inputs:
        relative = Path("protein") / f"{name}.pdb"
        source = [("downloaded", f"{RCSB}/download/{name}.pdb")]
        structure = get_file(out, relative, "pdb", name, source, pdb_data, args.offline, local)
        files.append(structure)
        if structure["status"] == "failed":
            continue
        src = out / relative
        try:
            policy = receptor_policy(src, policies)
            selected_chain = args.chain or policy.get("chain")
            if selected_chain is None:
                chain, _, chain_source = discover_protein_chain(src)
            else:
                chain = "" if selected_chain == "_" else selected_chain
                chain_source = "command line" if args.chain else "component policy"
            _, retained, components = model_receptor(src, chain, policy, templates)
            names = {line[17:20].strip() for line in retained}
            recipe = md_recipe_for(name, root / "md_components", root / "md_heme", names)
            for row in components:
                row.update(selected_chain=chain or "_", chain_source=chain_source)
                if recipe and row["action"] in {"keep", "p450_axial_cys"}:
                    row["md_recipe"] = str(recipe)
            inventory.extend(components)
            print(f"[receptor] {name}, chain {chain or '_'} ({chain_source})", flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            files.append(dict(kind="inventory", name=name, status="failed", path=str(relative), source="", detail=str(exc)))

    definitions = {}
    for component in sorted({row["component"] for row in inventory}):
        relative = Path("ccd") / f"{component}.cif"
        source = [("downloaded", f"{RCSB}/ligands/download/{component}.cif")]
        if not re.fullmatch(r"[A-Z0-9]{1,3}", component):
            definitions[component] = dict(status="no_ccd_code", path="")
            continue
        if args.offline and not (out / relative).is_file():
            definitions[component] = dict(status="skipped_offline", path="")
            continue
        header = f"data_{component}".encode().upper()
        definition = get_file(out, relative, "ccd", component, source,
                              lambda data: header in data.upper().splitlines(), args.offline)
        files.append(definition)
        definitions[component] = definition
    for row in inventory:
        definition = definitions[row["component"]]
        row.update(ccd_status=definition["status"], ccd_path=definition["path"])

    for cid in dict.fromkeys(args.cid):
        base = f"{PUBCHEM}/{cid}/SDF"
        sources = [(f"downloaded_{dimension}", f"{base}?record_type={dimension}") for dimension in ("3d", "2d")]
        files.append(get_file(out, Path("compouds") / f"CID_{cid}.sdf", "sdf", cid, sources, sdf_data, args.offline))

    write_table(out / "receptor_components.csv", COMPONENT_FIELDS, inventory)
    write_table(out / "input_files.csv", FILE_FIELDS, files)
    for item in files:
        if item["status"] == "failed":
            print(f"[failed] {item['kind']} {item['name']}: {item['detail']}", file=sys.stderr)
    review = sum(row["action"] == "review" for row in inventory)
    print(f"Output: {out}\nComponents marked review: {review}")
    return int(any(item["status"] == "failed" for item in files))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(f"Input preparation failed: {exc}")
