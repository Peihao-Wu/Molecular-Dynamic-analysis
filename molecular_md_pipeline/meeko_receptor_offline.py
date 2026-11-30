#!/usr/bin/env python3
"""Run the installed Meeko receptor CLI with CCD network lookup disabled."""
import sys

from meeko import chemtempgen
from meeko.cli.mk_prepare_receptor import main


def require_local_template(resname, *args, **kwargs):
    raise RuntimeError(f"No local Meeko template for {resname}; supply a residue JSON in vina_templates/")


if __name__ == "__main__":
    chemtempgen.fetch_from_pdb = require_local_template
    sys.exit(main())
