#!/usr/bin/env python3
"""Install the optional, fixed five-coordinate IC6 model for CYP2E1 (3LC4)."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

from receptor_components import pdb_identity

COMMIT = "21f73d3b6068a61971c35ecca3ce3d5892d875ad"
SOURCE = (
    f"https://raw.githubusercontent.com/ZiyanZhuang/CYPForge/{COMMIT}"
    "/src/cypforge/data/heme_params/IC6"
)
HASHES = {
    "CYP.mol2": "866d0cfab2c652a9306acce700774ebe1943bd521141063ed8fc047b76df2565",
    "HEM.mol2": "b6631e6afc4171a44cb643dac15346796a27984177ea6cf36a53a4c412292495",
    "IC6.frcmod": "d58bd55de99ee88dbd967a2c070c85e276eb80f45de8df293853f4d1c5e3f9d9",
}
RECIPE = """addAtomTypes { { "fe" "Fe" "sp3" } }
loadAmberParams component_params/IC6.frcmod
CYP = loadMol2 component_params/CYP.mol2
set CYP head CYP.1.N
set CYP tail CYP.1.C
set CYP.1 connect0 CYP.1.N
set CYP.1 connect1 CYP.1.C
HEM = loadMol2 component_params/HEM.mol2
REC = loadPdb receptor_for_leap.pdb
"""
MODEL = {
    "model": "3LC4-IC6",
    "iron_state": "Ferric, high-spin, five-coordinate",
    "distal_ligand": None,
    "paper": "https://doi.org/10.1002/jcc.21922",
    "parameter_source": SOURCE,
    "sha256": HASHES,
}
MARKER = "ic6_model.json"


def verify_parameter(name, data):
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"{name}: SHA-256 differs from the recorded IC6 file")


def verify_install(directory):
    if json.loads((directory / MARKER).read_text()) != MODEL:
        raise ValueError(f"Unexpected IC6 model record in {directory}")
    if (directory / "receptor.leap").read_text() != RECIPE:
        raise ValueError(f"Unexpected IC6 receptor.leap in {directory}")
    for name in HASHES:
        verify_parameter(name, (directory / name).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--download", action="store_true", help="Fetch the three pinned files on a network-enabled login node")
    modes.add_argument("--from-dir", type=Path, help="Use the same three files from a local directory")
    parser.add_argument("--target", choices=("CYP2E1", "CYP2E1_3LC4"), default="CYP2E1")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = root / "md_components" / args.target
    receptor = root / "data" / "protein" / f"{args.target}.pdb"
    if not receptor.is_file():
        parser.error(f"Missing {receptor}")
    try:
        pdb_id = pdb_identity(receptor)
        if pdb_id and pdb_id != "3LC4":
            raise ValueError(f"{receptor.name} has PDB ID {pdb_id}. This installation expects 3LC4.")
        if destination.exists():
            verify_install(destination)
            print(f"IC6 already installed and verified: {destination}")
            return
        destination.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".ic6-", dir=destination.parent) as temp:
            stage = Path(temp) / args.target
            stage.mkdir()
            for name in HASHES:
                if args.download:
                    with urlopen(f"{SOURCE}/{name}", timeout=30) as response:
                        data = response.read(65536)
                else:
                    data = (args.from_dir / name).read_bytes()
                verify_parameter(name, data)
                (stage / name).write_bytes(data)
            (stage / "receptor.leap").write_text(RECIPE)
            (stage / MARKER).write_text(json.dumps(MODEL, indent=2) + "\n")
            stage.rename(destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"IC6 installation stopped: {exc}\n")
    print(f"Installed IC6 in {destination}")


if __name__ == "__main__":
    main()
